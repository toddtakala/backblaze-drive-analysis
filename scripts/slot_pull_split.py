"""Does a drive pulled on a SMART warning leave its slot as risky as one that died? The slot excess split by how the
previous drive left.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/slot_pull_split.py      # after location_study.py
    PYTHONPATH=src python scripts/slot_pull_split.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/slot_pull_split.py --figure

A new drive put in a failed drive's slot fails 3.7 times as often as one in a new pod (location_study.py). Drive
Stats records a drive pulled on a SMART warning as a failure, so the repricing (slot_repricing.py) left open whether
the excess follows every removal or only drives that died. The previous drive's own history tells the two apart,
roughly:

    pulled         a SMART warning (reallocated, pending, offline-uncorrectable or reported-uncorrectable sectors
                   above zero) in its last 60 days, and reporting every day to its failure day: the profile of a
                   drive taken out on a warning while it still worked
    died           no warning in its last 60 days: a sudden failure (or a removal for a reason SMART doesn't show)
    warned, silent a warning, then two or more days without a report before the failure day: a warned drive that
                   stopped working before it was taken out

The replacements after each are compared with new-pod installs in location_study.slot_design's Poisson model (model,
datacenter, half-year, days since arrival, the rest of the pod's record; standard errors clustered by vault), and
against each other. The same split is made with the warning a week before the failure only, a stricter "pulled".

If the replacements after a pull fail as often as those after a death, the excess goes with the slot, and the
repricing's "every removal" scenario is the one to use; if only deaths carry it, "failures only".

Writes reports/slot_pull_split.json and reports/tables/slot_pull_split.csv; figure 70.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import location_study as ls  # noqa: E402

TABLES = ls.TABLES
LOOKBACK_D = 60
SILENT_D = 2
KINDS = ["pulled", "died", "warned, silent"]


def previous_drive_history(s: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """For each arrival after a failure: whether the previous drive had a SMART warning in its last LOOKBACK_D days
    (and in the days up to a week before), and how many days before its failure day it last reported."""
    s = s.sort_values(["vault_id", "pod_id", "slot", "first_day"])
    prev = s.groupby(["vault_id", "pod_id", "slot"]).serial_number.shift()
    prev_fail = s.groupby(["vault_id", "pod_id", "slot"]).fail_day.shift()
    x = a[a.type == "after a failure"].assign(prev_serial=prev.reindex(a.index)[a.type == "after a failure"],
                                              prev_fail=prev_fail.reindex(a.index)[a.type == "after a failure"])
    f = x[["prev_serial", "prev_fail"]].dropna().drop_duplicates("prev_serial")
    c = ls.con()
    c.register("f", f.assign(prev_fail=f.prev_fail.dt.date))
    lst = "[" + ", ".join(f"'{p}'" for p in ls.HISTORY) + "]"
    warn = ("(coalesce(h.reallocated_sectors, 0) > 0 OR coalesce(h.pending_sectors, 0) > 0 "
            "OR coalesce(h.offline_uncorrectable, 0) > 0 OR coalesce(h.reported_uncorrectable, 0) > 0)")
    h = c.sql(f"""SELECT f.prev_serial, bool_or({warn}) AS warned_60d,
                         bool_or({warn}) FILTER (WHERE h.date <= f.prev_fail - 7) AS warned_week_before,
                         max(h.date) FILTER (WHERE h.date < f.prev_fail) AS last_before
                  FROM f JOIN read_parquet({lst}, union_by_name=true) h
                    ON h.serial_number = f.prev_serial AND h.date BETWEEN f.prev_fail - {LOOKBACK_D} AND f.prev_fail
                  GROUP BY 1""").df()
    f = f.merge(h, on="prev_serial", how="left")
    f["silent_days"] = (f.prev_fail - pd.to_datetime(f.last_before)).dt.days.sub(1).fillna(LOOKBACK_D)
    out = x.reset_index().merge(f.drop(columns="prev_fail"), on="prev_serial", how="left").set_index("index")
    out["warned_60d"] = out.warned_60d.astype("boolean").fillna(False).astype(bool)
    out["warned_week_before"] = out.warned_week_before.astype("boolean").fillna(False).astype(bool)
    return out


def classify(h: pd.DataFrame, col: str) -> pd.Series:
    return pd.Series(np.select([h[col] & (h.silent_days < SILENT_D), h[col], ~h[col]], KINDS, "died"), index=h.index)


def fit(a: pd.DataFrame, s: pd.DataFrame, kind: pd.Series, kinds: list[str] = KINDS) -> tuple[dict, pd.DataFrame]:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    a = a.copy()
    a["type"] = np.where(a.index.isin(kind.index), "after a failure: " + kind.reindex(a.index).fillna(""), a.type)
    a.loc[a.type == "after a failure: ", "type"] = f"after a failure: {kinds[1]}"
    _, d = ls.slot_design(a, s)
    d["early"] = np.where(d.piece.isin(ls.PIECE_LABELS[:2]), "0-89 d", "90+ d")
    types = [f"after a failure: {k}" for k in kinds] + ["after a drive left"]
    out, rows = {}, []
    for scope, dd in (("all follow-up", d), ("first 90 days", d[d.early == "0-89 d"])):
        cols = []
        for t in types:
            c = "t_" + t.replace("after a failure: ", "").replace(", ", "_").replace(" ", "_")
            dd = dd.assign(**{c: (dd.type == t).astype(int)})
            cols.append(c)
        m = smf.glm("y ~ " + " + ".join(cols) + " + lpod + C(piece) + C(model) + C(dc) + C(half)", data=dd,
                    family=sm.families.Poisson(), offset=dd.logx).fit(cov_type="cluster",
                                                                     cov_kwds={"groups": dd.vault_id.to_numpy()})
        res = {}
        for t, c in zip(types, cols):
            g = dd[dd[c] == 1]
            b, se = m.params[c], m.bse[c]
            res[t] = {"rr": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)), "hi": float(np.exp(b + 1.96 * se)),
                      "arrivals": int(g.serial_number.nunique()), "failures": int(g.y.sum()),
                      "drive_years": float(g.exposure.sum() / 365.25)}
            rows.append({"scope": scope, "type": t, **res[t]})
        names = list(m.params.index)
        L = np.zeros(len(names))
        L[names.index(cols[0])], L[names.index(cols[1])] = 1, -1
        tt = m.t_test(L)
        b, se = float(np.asarray(tt.effect).ravel()[0]), float(np.asarray(tt.sd).ravel()[0])
        res[f"{kinds[0]}_vs_{kinds[1]}".replace(" ", "_")] = {"rr": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)),
                                 "hi": float(np.exp(b + 1.96 * se)), "p": float(np.asarray(tt.pvalue).ravel()[0])}
        out[scope] = res
    return out, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    s = ls.expected(ls.stints())
    a = ls.arrivals(s)
    new = a[a.age_known & (a.age0 < ls.NEW_DRIVE_Y)]
    h = previous_drive_history(s, new)
    res = {"lookback_days": LOOKBACK_D, "silent_days": SILENT_D,
           "replacements_after_a_failure": int(len(h)),
           "previous_drive_in_history": int(h.last_before.notna().sum())}
    tabs = []
    for name, col in (("warning in the last 60 days", "warned_60d"), ("warning a week before", "warned_week_before")):
        kind = classify(h, col)
        res[name] = {"counts": kind.value_counts().to_dict()}
        r, t = fit(a, s, kind)
        res[name] |= r
        tabs.append(t.assign(definition=name))
        print(name, json.dumps(res[name], indent=1), flush=True)
    # two ways, for the repricing: pulled against every other failure (died, or warned then silent)
    kind2 = classify(h, "warned_60d").replace({"died": "not pulled", "warned, silent": "not pulled"})
    res["two_way"] = {"counts": kind2.value_counts().to_dict()} | fit(a, s, kind2, ["pulled", "not pulled"])[0]
    print("two way", json.dumps(res["two_way"]["all follow-up"], indent=1), flush=True)
    # how much of each kind sits in the slots with 3+ failures
    bad = pd.read_csv(TABLES / "location_bad_slots.csv")[["vault_id", "pod_id", "slot"]].assign(bad=True)
    hb = h.assign(kind=classify(h, "warned_60d")).merge(bad, how="left", on=["vault_id", "pod_id", "slot"])
    res["share_in_bad_slots"] = hb.groupby("kind").bad.apply(lambda v: float(v.notna().mean())).to_dict()
    print("in bad slots", res["share_in_bad_slots"], flush=True)
    TABLES.mkdir(exist_ok=True)
    pd.concat(tabs).to_csv(TABLES / "slot_pull_split.csv", index=False)
    Path("reports/slot_pull_split.json").write_text(json.dumps(res, indent=1) + "\n")
    figure()


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    t = pd.read_csv(TABLES / "slot_pull_split.csv")
    res = json.loads(Path("reports/slot_pull_split.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(13.6, 5.2), sharey=True)
    col = {"after a failure: pulled": SERIES[1], "after a failure: died": SERIES[0],
           "after a failure: warned, silent": SERIES[3], "after a drive left": NEUTRAL}
    for a, name in zip(ax, ("warning in the last 60 days", "warning a week before")):
        x = t[t.definition == name]
        types = list(col)
        for k, scope in enumerate(("all follow-up", "first 90 days")):
            g = x[x.scope == scope].set_index("type").reindex(types)
            y = np.arange(len(types))[::-1] + (0.18 if k == 0 else -0.18)
            a.errorbar(g.rr, y, xerr=[g.rr - g.lo, g.hi - g.rr], fmt="none", ecolor=TEXT_2, lw=1, capsize=3, zorder=3)
            a.scatter([], [], color=TEXT_2, marker="o" if k == 0 else "s", s=40, label=scope)
            for yi, (tt, r) in zip(y, g.iterrows()):
                a.scatter([r.rr], [yi], color=col[tt], s=40, zorder=4, marker="o" if k == 0 else "s")
                a.text(r.hi * 1.08, yi, f"{r.rr:.1f}x ({int(r.failures)} of {int(r.arrivals):,})", va="center",
                       fontsize=8.3)
        a.axvline(1, color=TEXT_2, lw=0.8)
        a.set_xscale("log")
        a.set_xlim(0.3, 120)
        a.set_yticks(np.arange(len(types))[::-1], [s.replace("after a failure: ", "after a failure,\n") for s in types])
        pv = res[name]["all follow-up"]["pulled_vs_died"]
        title = f"Previous drive warned: {name.replace('warning ', '')}\npulled / died {pv['rr']:.2f} ({pv['lo']:.2f}-{pv['hi']:.2f})"
        if name == "warning in the last 60 days":
            tw = res["two_way"]["all follow-up"]["pulled_vs_not_pulled"]
            title += f"; pulled / all others {tw['rr']:.2f} ({tw['lo']:.2f}-{tw['hi']:.2f})"
        a.set(xlabel="failure rate against a new-pod install (log)", title=title)
        plain_log_ticks(a, [0.5, 1, 2, 5, 10, 20, 50])
        a.title.set_fontsize(10.5)
        a.legend(fontsize=8.3, loc="lower right")
    fig.tight_layout()
    save(fig, "70_slot_pull_split")


if __name__ == "__main__":
    main()
