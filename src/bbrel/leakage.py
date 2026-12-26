"""How much of the 7-day failure model is the technicians' rule?

A Backblaze failure is the day a drive was removed, and drives pulled on a SMART warning count as failures. A model
that predicts "failure within 7 days" from SMART readings could be learning when technicians act rather than when
drives break. This module measures that, on the yearly test sets of the full history (predict.yearly_eval's recipe,
fitted with service_model):

* skill by days before the failure: the failure-day row carries the reading a technician acted on;
* skill by warning state of the row: a fresh warning (a SMART 5/187/197/198 count grew in the last 7 days), an older
  one (a count above zero, not growing), or none ("silent");
* the holiday shutdown (Dec 19 - Jan 4), when technicians are away but drives are not: if the label depends on
  people, precision falls while the ranking holds;
* flagged drives that were not removed within 7 days: if the signal is physical, their risk stays high for months;
* refits without failure-day positives, and without the 7-day change features;
* first warnings during the shutdown against first warnings in the weeks around it: do the drives warned while
  nobody acted fail later, or not at all?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import service_model as sm
from .cm_efficacy import km_cdf

CRIT = ["reallocated_sectors", "pending_sectors", "offline_uncorrectable", "reported_uncorrectable"]
HOLIDAY = ("12-19", "01-04")
WINTER = ("11-20", "02-03")          # the comparison weeks around the shutdown
FOLLOW = ((7, 30), (31, 90))         # days after a row, for flagged drives not removed within the label window
KM_GRID = (7, 14, 30, 90, 180, 365)


def is_holiday(dates) -> np.ndarray:
    md = pd.to_datetime(pd.Series(dates)).dt.strftime("%m-%d")
    return ((md >= HOLIDAY[0]) | (md <= HOLIDAY[1])).to_numpy()


def is_winter(dates) -> np.ndarray:
    md = pd.to_datetime(pd.Series(dates)).dt.strftime("%m-%d")
    return ((md >= WINTER[0]) | (md <= WINTER[1])).to_numpy()


def warning_class(df: pd.DataFrame) -> np.ndarray:
    fresh = (df[[f"d7_{c}" for c in CRIT]].fillna(0) > 0).any(axis=1).to_numpy()
    warn = (df[CRIT].fillna(0) > 0).any(axis=1).to_numpy()
    return np.where(fresh, "fresh", np.where(warn, "older", "silent"))


def lead_days(df: pd.DataFrame) -> np.ndarray:
    """Days from the row to the drive's failure (NaN if it never failed in the data)."""
    return (pd.to_datetime(df.fail_date) - pd.to_datetime(df.date)).dt.days.to_numpy(float)


def _ap(y, s, w):
    return float(average_precision_score(y, s, sample_weight=w)) if y.any() and (~y).any() else np.nan


def _auc(y, s, w):
    return float(roc_auc_score(y, s, sample_weight=w)) if y.any() and (~y).any() else np.nan


def year_tables(tr: pd.DataFrame, te: pd.DataFrame, follow_until: str) -> dict:
    """Every measure for one test year. tr, te: rows of features_all.parquet; follow_until: the last row date with
    90 days of follow-up in the data."""
    m = sm.fit(tr)
    thr = m["alarm"]["threshold"]
    s = sm.score(m, te)
    y, w = te.label.to_numpy(bool), te.weight.to_numpy(float)
    lead = lead_days(te)
    cls = warning_class(te)
    hol = is_holiday(te.date)
    flag = s >= thr
    day0 = y & (lead == 0)
    out = {"rows": int(len(te)), "positives": int(y.sum()), "threshold": thr,
           "pr_auc": _ap(y, s, w), "pr_auc_without_failure_day": _ap(y[~day0], s[~day0], w[~day0]),
           "failure_day_share_of_positives": float(day0.sum() / y.sum())}

    # refits: strictly future labels; no 7-day change features
    tl = lead_days(tr)
    keep = ~(tr.label.to_numpy(bool) & (tl == 0))
    s_fut = sm.score(sm.fit(tr[keep]), te[~day0])
    out["pr_auc_future_refit"] = _ap(y[~day0], s_fut, w[~day0])
    d7 = [c for c in sm.BASE if c.startswith("d7_")]
    s_nod = sm.score(sm.fit(tr.assign(**{c: 0.0 for c in d7})), te.assign(**{c: 0.0 for c in d7}))
    out["pr_auc_without_changes"] = _ap(y, s_nod, w)

    by_lead = [{"lead_d": int(k), "positives": int(((lead == k) & y).sum()),
                "recall": float(flag[(lead == k) & y].mean())} for k in range(sm.HORIZON)]

    by_class = []
    healthy_w = w[~y].sum()
    for c in ("fresh", "older", "silent"):
        i = cls == c
        by_class.append({"class": c, "positives": int((y & i).sum()), "share_of_positives": float((y & i).sum() / y.sum()),
                         "share_of_healthy_days": float(w[~y & i].sum() / healthy_w),
                         "recall": float(flag[y & i].mean()) if (y & i).any() else np.nan,
                         "share_of_flags": float(w[flag & i].sum() / w[flag].sum()),
                         "roc_auc_within": _auc(y[i], s[i], w[i])})

    holiday = []
    for name, i in (("normal", ~hol), ("holiday", hol)):
        f, yy, ww = flag[i], y[i], w[i]
        base = yy.sum() / ww.sum()
        prec = (yy & f).sum() / ww[f].sum() if f.any() else np.nan
        holiday.append({"period": name, "rows": int(i.sum()), "positives": int(yy.sum()), "base_rate": float(base),
                        "flag_rate": float(ww[f].sum() / ww.sum()), "precision": float(prec), "lift": float(prec / base),
                        "roc_auc": _auc(yy, s[i], ww)})

    # flagged drives not removed within the label window: failures later on
    ok = (pd.to_datetime(te.date) <= pd.Timestamp(follow_until)).to_numpy() & ~y
    later = []
    for lo, hi in FOLLOW:
        ev = (lead >= lo) & (lead <= hi)
        for fl in (True, False):
            i = ok & (flag == fl)
            later.append({"days": f"{lo}-{hi}", "flagged": fl, "rows": int(i.sum()),
                          "failure_share": float((ev[i] * w[i]).sum() / w[i].sum()) if i.any() else np.nan})
    return {"summary": out, "by_lead": by_lead, "by_class": by_class, "holiday": holiday, "later": later}


def onset_comparison(inc: pd.DataFrame) -> pd.DataFrame:
    """Share failed by days after a drive's first warning, for first warnings during the shutdown and in the weeks
    around it, by warning kind. inc: cm_efficacy.incident_alarms (first_alarm as a day number, t, event, kind)."""
    dates = pd.to_datetime(inc.first_alarm, unit="D")
    hol, win = is_holiday(dates), is_winter(dates)
    rows = []
    for kind, g in inc.assign(hol=hol, win=win)[win].groupby("kind"):
        for name, h in (("holiday", g[g.hol]), ("around", g[~g.hol])):
            F, b1, b2 = km_cdf(h.t.to_numpy(float), h.event.to_numpy(bool), np.array(KM_GRID, float), ci=True)
            rows += [{"kind": kind, "onset": name, "drives": int(len(h)), "days": d, "failed": float(a),
                      "lo": float(min(b, c)), "hi": float(max(b, c))} for d, a, b, c in zip(KM_GRID, F, b1, b2)]
    return pd.DataFrame(rows)
