"""Two questions borrowed from fraud detection: how good is a short daily list, and which alarmed drives should go first?

    BBREL_DATA=<full history> PYTHONPATH=src python scripts/alarm_triage.py --budget 2022     # one test year, run in parallel
    BBREL_DATA=<full history> PYTHONPATH=src python scripts/alarm_triage.py --second-stage    # then writes everything

1. The daily alert budget. Each test year (from October) uses models trained on the three years before it, as in the yearly
   contest (predict.yearly_eval). Every drive is scored every day. Two lists: the day's n riskiest drives, which can repeat,
   and n drives a day not listed before in that year. A hit is a failure within 30 days. The failure day itself is left out,
   because a drive that has failed needs no alert. The comparison is an alarm rule with no ranking: alarmed drives in random order.
2. The second stage. Drives whose counters meet the alarm rule on 30 September, and whether they failed within a year. Models
   are fitted on earlier years' drives only, with outcomes known by the test day. Test years 2021 to 2025.
   Settled before the first run: the hierarchical Bayesian model stays only if its log loss beats the plain logistic
   regression's in at least 4 of the 5 years, and the share of failures in the first quarter of its list is no lower on average.
   It won 3 of 5, so it was dropped. Today's drives are ranked by the model with the lowest log loss over the five years, a choice
   made after seeing them: boosting, which was lowest in each.

Writes reports/alarm_triage.json and reports/tables/alarm_triage_*.csv.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from bbrel import DUCKDB_MEMORY, DUCKDB_THREADS, triage
from bbrel import policy_sim as ps
from bbrel import predict as P
from bbrel.alarms import RULE_IN_USE as ALARM
from bbrel.paths import DATA as PROC

TABLES, OUT = Path("reports/tables"), Path("reports/alarm_triage.json")
PARTS = Path(os.environ.get("BBREL_PARTS", "reports/tables/_alarm_triage"))
BUDGET_YEARS, BUDGETS, FOLLOW = range(2019, 2026), (5, 10, 20, 50, 100), 30
SNAP_YEARS, TEST_YEARS, RATIOS, NEW_AFR, BOOT = range(2017, 2027), range(2021, 2026), (3, 5, 10, 20), 0.010, 1000
MODELS = ("logistic (published)", "logistic, no weights", "boosting, no weights", "alarm rule, random order")


def connect():
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS}")
    return con


# ---- 1. The daily alert budget ----

def fit_models(y: int) -> dict:
    td = lambda n: np.timedelta64(n, "D")  # noqa: E731
    f = pd.read_parquet(PROC / "features_all.parquet")
    day, tr_end = np.asarray(f.date, dtype="datetime64[D]"), np.datetime64(f"{y}-10-01") - td(P.GAP_DAYS)
    tr = f[(day >= np.datetime64(f"{y - P.TRAIN_YEARS}-10-01")) & (day <= tr_end)]
    X, Y, w = P._matrix(tr), tr.label.to_numpy(bool), tr.weight.to_numpy(float)
    d, val0 = np.asarray(tr.date, dtype="datetime64[D]"), tr_end - td(P.SEL_DAYS - 1)
    fit, val = d <= val0 - td(P.GAP_DAYS), d >= val0
    make = lambda n: HistGradientBoostingClassifier(  # noqa: E731
        max_iter=n, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
        categorical_features=[X.columns.get_loc("manufacturer")], early_stopping=False, random_state=0)
    sel = make(P.MAX_ITER).fit(X[fit], Y[fit])
    n = int(np.argmax([average_precision_score(Y[val], p[:, 1], sample_weight=w[val]) for p in sel.staged_predict_proba(X[val])])) + 1
    gbm = make(n).fit(X, Y)
    A = P._linear_matrix(X)
    sc, scw = StandardScaler().fit(P._signed_log1p(A)), StandardScaler().fit(P._signed_log1p(A))
    lw = LogisticRegression(max_iter=2000).fit(scw.transform(P._signed_log1p(A)), Y, sample_weight=w)
    lu = LogisticRegression(max_iter=2000).fit(sc.transform(P._signed_log1p(A)), Y)

    def score(x: pd.DataFrame) -> np.ndarray:
        Z = P._matrix(x)
        B = sc.transform(P._signed_log1p(P._linear_matrix(Z).reindex(columns=A.columns, fill_value=0.0)))
        return np.column_stack([B @ lw.coef_[0], B @ lu.coef_[0], gbm.decision_function(Z)]).astype(np.float32)
    return {"score": score, "trees": n}


def month_rows(con, a: str, b: str) -> pd.DataFrame:
    """Every drive in service on the days a to b, with the 7-day changes, in the same form as features_all."""
    deltas = ", ".join(f"({c} - first_value({c}) OVER w)::FLOAT AS d7_{c}" for c in P.DELTA)
    return con.execute(f"""
        WITH x AS (SELECT d.date, d.serial_number, v.code, v.manufacturer, v.capacity_tb::FLOAT AS capacity_tb, {", ".join(f"d.{c}::FLOAT AS {c}" for c in P.SMART)}, {deltas},
                          {ALARM} AS alarm, CASE WHEN v.event THEN (v.last_date - d.date)::INT ELSE 99999 END AS ttf
                   FROM '{PROC / 'drive_days.parquet'}' d JOIN v USING (serial_number)
                   WHERE d.date BETWEEN DATE '{a}' - 8 AND DATE '{b}' AND d.date <= v.last_date
                   WINDOW w AS (PARTITION BY d.serial_number ORDER BY d.date RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND CURRENT ROW))
        SELECT * FROM x WHERE date >= DATE '{a}' AND ttf > 0 ORDER BY date, code""").df()


def budget_year(y: int) -> None:
    con, m = connect(), fit_models(y)
    con.execute(f"CREATE TABLE v AS SELECT *, (row_number() OVER (ORDER BY serial_number) - 1)::INT AS code FROM '{PROC / 'drives.parquet'}'")
    known = pd.read_parquet(PROC / "features_all.parquet", filters=[("date", ">=", pd.Timestamp(f"{y}-10-01").date()), ("date", "<=", pd.Timestamp(f"{y}-10-31").date())])
    days, code, ttf, score, alarm = [], [], [], [], []
    for a in pd.date_range(f"{y}-10-01", f"{y + 1}-09-01", freq="MS"):
        b = a + pd.offsets.MonthEnd(0)
        x = month_rows(con, str(a.date()), str(b.date()))
        if not days:                                                             # the same features as the contest's
            known["date"], x["date"] = (pd.to_datetime(v.date).astype("datetime64[s]") for v in (known, x))
            k = known.merge(x, on=["date", "serial_number"], suffixes=("", "_x"))
            assert len(k) > 1000 and all(np.allclose(k[c].astype(np.float32), k[f"{c}_x"], equal_nan=True) for c in P.SMART + [f"d7_{c}" for c in P.DELTA] + ["capacity_tb"])
            assert (k.manufacturer == k.manufacturer_x).all()
        score.append(m["score"](x))
        days.append(x.date.to_numpy().astype("datetime64[D]")), code.append(x.code.to_numpy(np.int32)), ttf.append(x.ttf.to_numpy(np.int32)), alarm.append(x.alarm.to_numpy(bool))
        del x
    day, code, ttf, alarm, score = (np.concatenate(v) for v in (days, code, ttf, alarm, score))
    start = np.r_[0, np.flatnonzero(np.diff(day).astype(int)) + 1, len(day)]
    rnd = np.random.default_rng(y).random(int(code.max()) + 1).astype(np.float32)
    S = [*score.T, alarm * 1.0 + 0.5 * rnd[code]]
    end = np.datetime64(f"{y + 1}-09-30")
    early = day <= end - np.timedelta64(FOLLOW, "D")
    fails = np.unique(code[(ttf < 99999) & (day + ttf.astype("timedelta64[D]") <= end)])
    rows = []
    for name, s in zip(MODELS, S):
        for n in BUDGETS:
            a = triage.daily_list(start, s, n)
            o = a[early[a]]
            c = triage.new_drive_list(start, code, s, n)
            p = c[early[c]]
            rows.append({"study_year": y, "model": name, "per_day": n, "days": len(start) - 1, "drives_in_service": float(np.diff(start).mean()), "failures": len(fails),
                         "list_hit_7d": float((ttf[o] <= 7).mean()), "list_hit_30d": float((ttf[o] <= FOLLOW).mean()), "list_distinct_drives": int(len(np.unique(code[a]))),
                         "new_alerts": len(c), "new_hit_7d": float((ttf[p] <= 7).mean()), "new_hit_30d": float((ttf[p] <= FOLLOW).mean()),
                         "new_failures_caught": float(np.isin(fails, code[c]).mean()),
                         "base_30d": float((ttf[early] <= FOLLOW).mean()), "trees": m["trees"]})
    snap = pd.DataFrame({"code": code[start[0]:start[1]], "seven_day_model": S[2][start[0]:start[1]]}).merge(con.execute("SELECT code, serial_number FROM v").df(), on="code")
    PARTS.mkdir(parents=True, exist_ok=True)
    snap[["serial_number", "seven_day_model"]].to_parquet(PARTS / f"snap_{y}.parquet")
    pd.DataFrame(rows).to_csv(PARTS / f"budget_{y}.csv", index=False)
    print(y, "done", len(day))


# ---- 2. The second stage ----

COUNTS = ["pending_sectors", "offline_uncorrectable", "reported_uncorrectable", "reallocated_sectors", "command_timeout", "udma_crc_errors"]
GROW = ["pending_sectors", "reported_uncorrectable", "reallocated_sectors"]


def standing(con) -> pd.DataFrame:
    """Drives with the alarm standing each 30 September: counters, their growth, the alarm's age, and the year after."""
    g = ", ".join(f"greatest(last(d.{c} ORDER BY d.date) - first(d.{c} ORDER BY d.date) FILTER (WHERE d.date >= s.day - {k}), 0) AS g{k}_{c}" for c in GROW for k in (30, 90))
    t = con.execute(f"""
        WITH s0 AS (SELECT unnest([{", ".join(f"DATE '{y}-09-30'" for y in SNAP_YEARS)}]) AS day),
        s AS (SELECT d.serial_number, d.date AS day FROM '{PROC / 'drive_days.parquet'}' d JOIN s0 ON d.date = s0.day WHERE {ALARM}),
        h AS (SELECT s.day, s.serial_number, {", ".join(f"last(d.{c} ORDER BY d.date) AS {c}" for c in COUNTS + ["power_on_hours"])}, {g}
              FROM s JOIN '{PROC / 'drive_days.parquet'}' d ON d.serial_number = s.serial_number AND d.date BETWEEN s.day - 90 AND s.day GROUP BY ALL)
        SELECT h.*, year(h.day) AS y, v.model, v.manufacturer, v.capacity_tb, (v.event AND v.last_date > h.day AND v.last_date <= h.day + 365) AS failed
        FROM h JOIN '{PROC / 'drives.parquet'}' v USING (serial_number) WHERE NOT (v.event AND v.last_date <= h.day)
        ORDER BY h.day, h.serial_number""").df()
    first = ps.first_alarms(PROC / "drive_days.parquet", PROC / "drives.parquet", growth=False)[["serial_number", "first_alarm"]]
    t = t.merge(first, on="serial_number")
    t["alarm_days"] = (t.day.to_numpy().astype("datetime64[D]").astype(int) - t.first_alarm.astype(float)).clip(lower=0)
    return t


def design(t: pd.DataFrame) -> pd.DataFrame:
    x = np.log1p(t[COUNTS + [f"g{k}_{c}" for c in GROW for k in (30, 90)] + ["alarm_days"]].astype(float).fillna(0).clip(lower=0))
    age = (t.power_on_hours.astype(float) / 8766).clip(0, 15)
    x["age"] = age.fillna(age.median())
    x["age2"], x["capacity_tb"] = x.age**2, t.capacity_tb.astype(float)
    for m in ("Toshiba", "WDC", "HGST"):
        x[m] = (t.manufacturer == m).astype(float)
    return x


def rank_year(t: pd.DataFrame, y: int) -> dict[str, np.ndarray]:
    tr, te = t[t.y < y], t[t.y == y]
    X, Xt, f = design(tr), design(te), tr.failed.to_numpy(bool)
    base = f.mean()
    g = tr.groupby("model").failed.agg(["sum", "count"])
    own = ((g["sum"] + 20 * base) / (g["count"] + 20)).reindex(te.model).fillna(base).to_numpy()
    sc = StandardScaler().fit(X)
    logit = LogisticRegression(C=6.25, max_iter=5000).fit(sc.transform(X), f).predict_proba(sc.transform(Xt))[:, 1]
    cats = sorted(tr.model.unique())
    Xm, Xtm = (a.assign(model=pd.Index(cats).get_indexer(b.model).astype(float)).replace({"model": {-1.0: np.nan}}) for a, b in ((X, tr), (Xt, te)))
    gbm = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                                         categorical_features=[Xm.columns.get_loc("model")], early_stopping=False, random_state=0).fit(Xm, f).predict_proba(Xtm)[:, 1]
    bayes = triage.BayesLogit().fit(X.to_numpy(), tr.model.to_numpy(), f)
    d = bayes.draws(Xt.to_numpy(), te.model.to_numpy())
    return {"no ranking": np.full(len(te), base), "the drive model's past rate": own, "logistic": logit, "boosting": gbm, "Bayesian, by drive model": d.mean(1),
            "_draws": d, "_tau": bayes.tau_}


def capture(s: np.ndarray, f: np.ndarray, q: float) -> float:
    k = int(round(q * len(s)))
    return float(f[np.argsort(-s, kind="stable")[:k]].sum() / f.sum())


def second_stage() -> None:
    con = connect()
    t = standing(con)
    rows, money, curve, boot = [], [], [], []
    for y in TEST_YEARS:
        te = t[t.y == y].reset_index(drop=True)
        f, P_ = te.failed.to_numpy(bool), rank_year(t, y)
        draws, tau = P_.pop("_draws"), P_.pop("_tau")
        part = PARTS / f"snap_{y}.parquet"
        seven = te.merge(pd.read_parquet(part), on="serial_number", how="left").seven_day_model
        ranks = P_ | {"largest pending count first": te.pending_sectors.fillna(0).to_numpy(float), "newest alarm first": -te.alarm_days.to_numpy(float),
                      "the 7-day model's score": seven.fillna(seven.min()).to_numpy(float)}
        for n, s in ranks.items():
            if n != "no ranking":
                r = {"y": y, "ranking": n, "drives": len(f), "failed": int(f.sum()), "roc_auc": roc_auc_score(f, s), **{f"first_{int(100 * q)}pct": capture(s, f, q) for q in (.1, .25, .5)}}
                if n in P_:
                    r |= {"log_loss": log_loss(f, s), "expected_over_observed": s.sum() / f.sum()}
                rows.append(r)
                curve += [{"y": y, "ranking": n, "share_swapped": q, "share_of_failures": capture(s, f, q)} for q in np.linspace(0, 1, 41)]
            if n in P_:
                for c in RATIOS:
                    k, v = triage.swap_saving(s, f, c, NEW_AFR)
                    money.append({"y": y, "ranking": n, "ratio": c, "swapped": k, "saving": v, "saving_swap_all": float((c * (f - NEW_AFR) - 1).sum()), "drives": len(f)})
        rng = np.random.default_rng(y)
        a, b, g = (P_[k] for k in ("logistic", "Bayesian, by drive model", "boosting"))
        ll = lambda p: -np.where(f, np.log(p), np.log1p(-p))  # noqa: E731
        i = rng.integers(0, len(f), (BOOT, len(f)))
        q = lambda d: np.quantile(d[i].mean(1), [.05, .95]).tolist()  # noqa: E731
        lo, hi = np.quantile(draws, [.05, .95], axis=1)
        by = pd.DataFrame({"m": te.model, "f": f, "p": b}).groupby("m").agg(n=("f", "size"), f=("f", "sum"), p=("p", "sum"))
        boot.append({"y": y, "tau": tau, "logistic_minus_bayes": float((ll(a) - ll(b)).mean()), "lb": q(ll(a) - ll(b)), "logistic_minus_boosting": float((ll(a) - ll(g)).mean()), "lg": q(ll(a) - ll(g)),
                     "median_interval_width": float(np.median(hi - lo)), "models": len(by)})
    res_t, mon, bt = pd.DataFrame(rows), pd.DataFrame(money), pd.DataFrame(boot)
    budget = pd.concat([pd.read_csv(PARTS / f"budget_{y}.csv") for y in BUDGET_YEARS], ignore_index=True)
    # the drives standing now, ranked by the model kept
    wide = res_t.pivot(index="y", columns="ranking", values="log_loss")
    q25 = res_t.pivot(index="y", columns="ranking", values="first_25pct").mean()
    B, L = "Bayesian, by drive model", "logistic"
    wins = int((wide[B] < wide[L]).sum())
    kept = wins >= 4 and q25[B] >= q25[L]
    now = t[t.y == 2026].reset_index(drop=True)
    final = rank_year(t, 2026)
    use = wide.mean().idxmin()
    now["chance"] = final[use]
    now = now.sort_values("chance", ascending=False, kind="stable")
    now[["serial_number", "model", "chance", "pending_sectors", "offline_uncorrectable", "reported_uncorrectable", "alarm_days"]].round(4).to_csv(TABLES / "alarm_triage_ranked_drives.csv", index=False)
    budget.to_csv(TABLES / "alarm_triage_budget.csv", index=False)
    res_t.to_csv(TABLES / "alarm_triage_ranking.csv", index=False)
    mon.to_csv(TABLES / "alarm_triage_money.csv", index=False)
    pd.DataFrame(curve).to_csv(TABLES / "alarm_triage_curve.csv", index=False)
    tot = mon.groupby(["ranking", "ratio"])[["swapped", "saving", "saving_swap_all", "drives"]].sum().reset_index()
    OUT.write_text(json.dumps({
        "bayes_rule": {"log_loss_wins": wins, "years": len(wide), "first_quarter_bayes": q25[B], "first_quarter_logistic": q25[L], "kept": bool(kept)},
        "boosting_beats_logistic_years": int((wide["boosting"] < wide[L]).sum()),
        "by_year": bt.to_dict(orient="records"), "ranking_mean": res_t.groupby("ranking").mean(numeric_only=True).drop(columns="y").to_dict(orient="index"),
        "money_total": tot.to_dict(orient="records"),
        "now": {"drives": len(now), "ranked_by": use, "expected_failures": float(now.chance.sum()),
                "worth_swapping": {c: int(((now.chance - NEW_AFR) * c > 1).sum()) for c in RATIOS},
                "first_quarter_share_expected": float(now.chance.head(len(now) // 4).sum() / now.chance.sum())},
        "budget_median": budget.groupby(["model", "per_day"]).median(numeric_only=True).reset_index().drop(columns="study_year").to_dict(orient="records")}, indent=1, default=float) + "\n")
    print(res_t.round(4).to_string()), print(bt.to_string()), print(tot.round(0).to_string())
    print(json.dumps(json.loads(OUT.read_text())["bayes_rule"]), json.dumps(json.loads(OUT.read_text())["now"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int)
    ap.add_argument("--second-stage", action="store_true")
    a = ap.parse_args()
    if a.budget:
        budget_year(a.budget)
    if a.second_stage:
        second_stage()
