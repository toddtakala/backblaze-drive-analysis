"""An A/B test of two SMART alarm rules: rehearsed on past quarters, then frozen for quarters not yet published.

    PYTHONPATH=src python scripts/ab_test.py rehearse     # A/A tests, effect and power on past years; figure 88
    PYTHONPATH=src python scripts/ab_test.py freeze       # assign the drives in service on the freeze date, write the design
    PYTHONPATH=src python scripts/ab_test.py score --through 2026-12-31 [--drive-days <parquet>]
    PYTHONPATH=src python scripts/ab_test.py tables       # the write-up's tables, as Markdown, from reports/ab_test.json
    PYTHONPATH=src python scripts/ab_test.py figure       # redraw figure 88 from the tables (BBREL_THEME=dark BBREL_FIG_DIR=portfolio/figures for the page)

The design, and why it is a shadow test, are in docs/ab-test.md and src/bbrel/abtest.py. `rehearse` needs the
processed drive-days of the years before the freeze, and reports/alarm_doe.json for arm B's rule. `freeze` refuses to overwrite: the design is only worth something
if it is not edited once the data exist. `score` refuses a design or a drive list whose checksum has changed.

Writes reports/ab_test.json, reports/tables/ab_test_*.csv and reports/figures/88_ab_test.png; caches each window's
per-drive outcomes in data/abtest/.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from bbrel import abtest  # noqa: E402
from bbrel.paths import DATA, FIGURES, REPORTS, TABLES  # noqa: E402

FREEZE = "2026-09-30"
SALT = "bbrel-ab-2026-09-30"
OUT = Path("predictions")
CACHE = Path("data/abtest")
YEARS = tuple((f"{y}-09-30", f"{y + 1}-09-30") for y in range(2017, 2026))     # the study's nine test years, each a past run of the test
RECENT = 3                                                                    # the years the expectations are drawn from
REPS, SEED = 2000, 20260930


def look_dates(freeze: str, n: int = 4) -> list[str]:
    """The n quarter-ends after the freeze date: the test's looks."""
    q = pd.Timestamp(freeze).to_period("Q")
    return [str((q + k).end_time.date()) for k in range(1, n + 1)]


def look_days(freeze: str) -> list[int]:
    return [(pd.Timestamp(d) - pd.Timestamp(freeze)).days for d in look_dates(freeze)]


def outcomes(freeze: str, end: str, drive_days: Path, drives: Path, only: pd.Series | None = None) -> pd.DataFrame:
    """One row per drive in the test: the first day of each signal, its failure day, and its days observed.

    Without `only`, the drives are those in service on the freeze date with no signal at all on any of the last
    CLEAN_DAYS days, so that every rule starts from drives a technician has nothing against. With `only` (the frozen
    list), exactly those serial numbers. Days count from the freeze date; a missing day is NaN. A column
    first_<signal>_2 is the first day the signal held on that day and the day before.
    """
    g, lookback = abtest.GROWTH_DAYS, abtest.CLEAN_DAYS + abtest.GROWTH_DAYS
    grew = lambda col: f"{col} > min({col}) OVER (PARTITION BY serial_number ORDER BY day RANGE BETWEEN {g} PRECEDING AND CURRENT ROW)"  # noqa: E731
    names = list(abtest.SIGNALS)
    con = duckdb.connect()
    con.execute(f"""
        CREATE TEMP TABLE g AS
        WITH d AS (
          SELECT serial_number, (date - DATE '{freeze}')::INT AS day, failure,
                 coalesce(pending_sectors, 0) + coalesce(offline_uncorrectable, 0) AS pending,
                 coalesce(reported_uncorrectable, 0) AS unc, coalesce(reallocated_sectors, 0) AS r5,
                 coalesce(command_timeout, 0) AS r188, coalesce(udma_crc_errors, 0) AS r199
          FROM '{drive_days}'
          WHERE date BETWEEN DATE '{freeze}' - {lookback} AND DATE '{end}'),
        s AS (
          SELECT serial_number, day, failure, pending > 0 AS pending1, pending >= 8 AS pending8, unc > 0 AS uncorrectable,
                 {grew('r5')} AS realloc, {grew('r188')} AS timeout, {grew('r199')} AS crc
          FROM d),
        w AS (
          SELECT *, {', '.join(f"{n} AND coalesce(lag({n}) OVER (PARTITION BY serial_number ORDER BY day), false) AS {n}_held" for n in names)}
          FROM s)
        SELECT serial_number,
               coalesce(bool_or(day = 0 AND failure = 0), false) AS in_service,
               coalesce(bool_or(failure = 1) FILTER (WHERE day <= 0), false) AS failed_before,
               coalesce(bool_or({' OR '.join(names)}) FILTER (WHERE day BETWEEN {1 - abtest.CLEAN_DAYS} AND 0), false) AS alarmed_before,
               min(day) FILTER (WHERE day > 0 AND failure = 1) AS fail,
               {', '.join(f"min(day) FILTER (WHERE day > 0 AND {n}) AS first_{n}_1, min(day) FILTER (WHERE day > 0 AND {n}_held) AS first_{n}_2" for n in names)},
               count(*) FILTER (WHERE day > 0) AS days,
               count(*) FILTER (WHERE day > 0 AND (pending1 OR uncorrectable)) AS flagged_a
        FROM w GROUP BY 1""")
    if only is None:
        where = "g.in_service AND NOT g.failed_before AND NOT g.alarmed_before"
    else:
        con.register("listed", pd.DataFrame({"serial_number": only}))
        where = "g.serial_number IN (SELECT serial_number FROM listed)"
    return con.execute(f"""
        SELECT g.serial_number, m.model, m.manufacturer, m.capacity_tb,
               CASE WHEN m.age_ok THEN m.entry_age_d + (DATE '{freeze}' - m.first_date) END AS age_d,
               g.* EXCLUDE (serial_number, in_service, failed_before, alarmed_before)
        FROM g JOIN '{drives}' m USING (serial_number)
        WHERE {where} ORDER BY 1""").df()


def rule_b() -> dict:
    """The challenger: the rule the designed experiment picked (scripts/alarm_doe.py)."""
    return json.loads((REPORTS / "alarm_doe.json").read_text())["winner"]["rule"]


def window(freeze: str, end: str) -> pd.DataFrame:
    """A past year's outcomes, for the drive models still in service on the last day of the data; cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"outcomes_{freeze}_{end}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    drives = DATA / "drives.parquet"
    current = duckdb.sql(f"SELECT DISTINCT model FROM '{drives}' WHERE NOT event AND last_date = (SELECT max(last_date) FROM '{drives}')").df().model
    out = outcomes(freeze, end, DATA / "drive_days.parquet", drives)
    out = out[out.model.isin(current)].reset_index(drop=True)
    out.to_parquet(path, index=False)
    return out


def day(col: pd.Series) -> np.ndarray:
    return col.astype(float).fillna(np.inf).to_numpy()


def describe(o: pd.DataFrame, rule_a: dict, rule_b: dict, through: float = np.inf) -> dict:
    """What each rule would have done on every drive: the full-fleet benchmark a split test estimates."""
    fail = day(o.fail)
    failed = abtest.by(fail, through)
    out = {"drives": len(o), "failures": int(failed.sum())}
    alarms = {"a": abtest.alarm_day(o, rule_a), "b": abtest.alarm_day(o, rule_b)}
    for name, alarm in alarms.items():
        c = abtest.cost(alarm, fail, through)
        swapped = (alarm < fail) & abtest.by(alarm, through)
        out[name] = {"cost_per_1000": 1000 * c.mean(), "sd": float(c.std(ddof=1)), "swaps_per_1000": 1000 * swapped.mean(),
                     "unplanned_per_1000": 1000 * float((failed & ~(alarm < fail)).mean()),
                     "caught": float(((alarm < fail) & failed).sum() / max(1, failed.sum()))}
    p = abtest.paired(abtest.cost(alarms["a"], fail, through), abtest.cost(alarms["b"], fail, through))
    out["paired"] = {"diff_per_1000": 1000 * p["diff"], "se_per_1000": 1000 * p["se"], "z": p["z"]}
    out["run_to_failure_per_1000"] = 1000 * float(abtest.COST_RATIO * failed.mean())
    return out


def aa(o: pd.DataFrame, rule: dict, looks: list[int], bounds, seed: int) -> dict:
    """A/A tests on one past year: both halves scored by the same rule."""
    checkpoints = sorted(set(range(7, looks[-1], 7)) | set(looks))
    fail, alarm = day(o.fail), abtest.alarm_day(o, rule)
    costs = np.column_stack([abtest.cost(alarm, fail, t) for t in checkpoints])
    rates = abtest.rejection_rates(costs, o.flagged_a.to_numpy(float), o.days.to_numpy(float), [checkpoints.index(t) for t in looks], bounds, REPS, seed)
    return {"checkpoints": len(checkpoints), "splits": REPS, **rates}


def split_test(o: pd.DataFrame, arms: np.ndarray, rule_a: dict, rule_b: dict, through: float = np.inf) -> dict:
    """The test itself: arm A's drives scored by rule A, arm B's by rule B, by day `through`."""
    fail = day(o.fail)
    is_a = arms == "A"
    x_a = abtest.cost(abtest.alarm_day(o[is_a], rule_a), fail[is_a], through)
    x_b = abtest.cost(abtest.alarm_day(o[~is_a], rule_b), fail[~is_a], through)
    r = abtest.compare(x_a, x_b)
    return {"n_a": int(is_a.sum()), "n_b": int((~is_a).sum()), "srm_p": abtest.srm(int(is_a.sum()), int((~is_a).sum())),
            "cost_a_per_1000": 1000 * r["mean_a"], "cost_b_per_1000": 1000 * r["mean_b"], "diff_per_1000": 1000 * r["diff"],
            "se_per_1000": 1000 * r["se"], "z": r["z"], "p": r["p"],
            "failures_a": int(abtest.by(fail[is_a], through).sum()), "failures_b": int(abtest.by(fail[~is_a], through).sum())}


def challenger() -> dict:
    """Arm B's rule, as scripts/alarm_doe.py recorded it."""
    return json.loads((REPORTS / "alarm_doe.json").read_text())["challenger"]["rule"]


def rehearse() -> None:
    bounds = abtest.obrien_fleming(4)
    a, b = abtest.RULE_A, challenger()
    rows, aa_rows = [], []
    for freeze, end in YEARS:
        o = window(freeze, end)
        days = look_days(freeze)
        arms = np.array([abtest.arm(s, f"rehearsal-{freeze}") for s in o.serial_number])
        decided = None
        for k, t in enumerate(days, start=1):
            d, split = describe(o, a, b, t), split_test(o, arms, a, b, t)
            if decided is None and abs(split["z"]) > bounds[k - 1]:
                decided = k
            rows.append({"year": f"{freeze} to {end}", "look": k, "day": t, "drives": d["drives"], "failures": d["failures"],
                         "run_to_failure_per_1000": d["run_to_failure_per_1000"],
                         **{f"{key}_{arm}": v for arm in "ab" for key, v in d[arm].items()}, **{f"paired_{key}": v for key, v in d["paired"].items()},
                         **{f"split_{key}": split[key] for key in ("n_a", "n_b", "diff_per_1000", "se_per_1000", "z", "p")}, "boundary": bounds[k - 1]})
        aa_rows.append({"year": f"{freeze} to {end}", "drives": len(o), "drive_years": float(o.days.sum() / 365.25), "failures": int(o.fail.notna().sum()),
                        "split_test_stopped_at_look": decided, **aa(o, a, days, bounds, SEED + len(aa_rows))})
        print(aa_rows[-1]["year"], f"{len(o):,} drives", flush=True)
    win, aat = pd.DataFrame(rows), pd.DataFrame(aa_rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    win.to_csv(TABLES / "ab_test_years.csv", index=False)
    aat.to_csv(TABLES / "ab_test_aa.csv", index=False)

    methods = [c for c in aat.columns if c not in ("year", "drives", "drive_years", "failures", "split_test_stopped_at_look", "checkpoints", "splits")]
    recent = win[win.year.isin([f"{f} to {e}" for f, e in YEARS[-RECENT:]])]
    rate = float(aat.failures.sum() / aat.drive_years.sum())                 # failures per drive-year among the tested drives
    summary = {
        "rules": {"a": a, "b": b}, "boundaries": bounds, "years": len(YEARS), "recent_years": RECENT,
        "aa": {"splits_per_year": REPS, "mean": {m: float(aat[m].mean()) for m in methods}, "min": {m: float(aat[m].min()) for m in methods},
               "max": {m: float(aat[m].max()) for m in methods}},
        "by_look": {str(k): {"paired_diff_per_1000": float(g.paired_diff_per_1000.mean()), "sd_a": float(g.sd_a.mean()), "sd_b": float(g.sd_b.mean()),
                             "cost_a_per_1000": float(g.cost_per_1000_a.mean()), "cost_b_per_1000": float(g.cost_per_1000_b.mean()),
                             "run_to_failure_per_1000": float(g.run_to_failure_per_1000.mean()),
                             "caught_a": float(g.caught_a.mean()), "caught_b": float(g.caught_b.mean()),
                             "years_b_cheaper_all": int((win[win.look == k].paired_diff_per_1000 < 0).sum())}
                    for k, g in recent.groupby("look")},
        "split_tests": {"stopped_by_look": {str(k): int((aat.split_test_stopped_at_look == k).sum()) for k in range(1, 5)},
                        "never_stopped": int(aat.split_test_stopped_at_look.isna().sum()),
                        "sign_matches_every_drive_at_the_end": int((np.sign(win[win.look == 4].split_diff_per_1000) == np.sign(win[win.look == 4].paired_diff_per_1000)).sum())},
        "failure_rate_per_drive_year": rate,
        "drive_years_per_arm": {f"{int(100 * cut)}": abtest.drive_years_per_arm(rate, cut) for cut in (0.5, 0.3, 0.2, 0.1)},
    }
    (REPORTS / "ab_test.json").write_text(json.dumps(summary, indent=1) + "\n")
    figure(win, aat)
    print(json.dumps({"aa": summary["aa"]["mean"], "by_look": summary["by_look"], "split_tests": summary["split_tests"]}, indent=1))


def planned_power(summary: dict, n_a: int, n_b: int) -> list[dict]:
    """What the frozen test can see at each look, from the recent years' spread and their every-drive difference."""
    out = []
    for k, z in enumerate(summary["boundaries"], start=1):
        e = summary["by_look"][str(k)]
        se = float(np.sqrt(e["sd_a"] ** 2 / n_a + e["sd_b"] ** 2 / n_b))
        out.append({"look": k, "boundary": z, "se_per_1000": 1000 * se, "expected_diff_per_1000": e["paired_diff_per_1000"],
                    "detectable_per_1000": 1000 * abtest.detectable(se, z), "power_at_expected": abtest.power(e["paired_diff_per_1000"] / 1000, se, z)})
    return out


def freeze() -> None:
    design_path, list_path = OUT / f"ab_test_{FREEZE}.json", OUT / f"ab_test_{FREEZE}_drives.csv.gz"
    if design_path.exists() or list_path.exists():
        sys.exit(f"{design_path} exists: a frozen design is not rewritten")
    summary = json.loads((REPORTS / "ab_test.json").read_text())
    doe_summary = json.loads((REPORTS / "alarm_doe.json").read_text())
    o = outcomes(FREEZE, FREEZE, DATA / "drive_days.parquet", DATA / "drives.parquet")
    in_service = duckdb.sql(f"SELECT count(*) FROM '{DATA / 'drives.parquet'}' WHERE NOT event AND last_date = DATE '{FREEZE}'").fetchall()[0][0]
    o["arm"] = [abtest.arm(s, SALT) for s in o.serial_number]
    n_a, n_b = int((o.arm == "A").sum()), int((o.arm == "B").sum())
    balance = o.groupby("arm").agg(drives=("arm", "size"), mean_age_years=("age_d", lambda s: s.mean() / 365.25), mean_capacity_tb=("capacity_tb", "mean"),
                                   models=("model", "nunique")).round(3)
    by_maker = (o.groupby(["arm", "manufacturer"]).size() / o.groupby("arm").size()).unstack().round(4)
    OUT.mkdir(exist_ok=True)
    with gzip.GzipFile(list_path, "wb", mtime=0) as f:
        f.write(("serial_number,arm\n" + "".join(f"{s},{a}\n" for s, a in zip(o.serial_number, o.arm))).encode())
    dates = look_dates(FREEZE)
    design = {
        "written": str(date.today()), "freeze": FREEZE,
        "question": "Over a year, does the challenger rule cost less per drive than the rule in use, at 10 planned swaps per unplanned failure?",
        "shadow_test": "Nobody outside Backblaze can act on a drive. Each arm is scored by its own rule on what Backblaze recorded; a rule's swap is counted, not carried out.",
        "population": {"rule": f"data drives in service on {FREEZE}, with none of the six signals on any of the last {abtest.CLEAN_DAYS} days",
                       "in_service": int(in_service), "eligible": len(o)},
        "assignment": {"method": "arm = first byte of sha256(salt + ':' + serial_number), odd is B", "salt": SALT, "arm_a": n_a, "arm_b": n_b,
                       "sample_ratio_p": abtest.srm(n_a, n_b), "list": list_path.name, "list_sha256": hashlib.sha256(list_path.read_bytes()).hexdigest(),
                       "assignment_sha256": abtest.assignment_hash(o.serial_number, o.arm)},
        "balance": {"by_arm": balance.to_dict("index"), "share_by_manufacturer": by_maker.to_dict("index")},
        "arms": {"A": {"rule": summary["rules"]["a"], "in_words": abtest.describe_rule(summary["rules"]["a"]), "role": "the rule in use"},
                 "B": {"rule": summary["rules"]["b"], "in_words": abtest.describe_rule(summary["rules"]["b"]), "role": doe_summary["challenger"]["why"]}},
        "metric": {"primary": "mean cost per drive from the day after the freeze to the look: 1 for a swap on the first alarm of the arm's rule, cost_ratio for a failure with no alarm on an earlier day",
                   "cost_ratio": abtest.COST_RATIO, "reported_per": "1,000 drives",
                   "guardrails": ["share of failures with an alarm on an earlier day", "swaps per 1,000 drives", "unplanned failures per 1,000 drives"],
                   "sensitivity": "the primary metric at cost ratios 5 and 20, reported and not tested"},
        "analysis": {"test": "difference in mean cost, B minus A, divided by its standard error with unequal variances; two-sided",
                     "alpha": abtest.ALPHA, "looks": [{"through": d, "reject_if_abs_z_above": z} for d, z in zip(dates, summary["boundaries"])],
                     "stopping": "The test stops at the first look whose boundary is crossed, and otherwise at the last look. No other look is tested.",
                     "validity_checks": ["sample ratio: the arm sizes among the listed drives, p above 0.001",
                                         "every listed drive is scored: a drive that leaves without failing counts as it stands on its last day"],
                     "also_reported": "both rules scored on every listed drive (a paired comparison), as the benchmark the split estimates"},
        "expected": {"by_look": planned_power(summary, n_a, n_b), "direction": doe_summary["challenger"]["expected"],
                     "note": f"From the {RECENT} most recent past years. A negative difference means rule B costs less."},
    }
    design_path.write_text(json.dumps(design, indent=1) + "\n")
    (OUT / f"{design_path.name}.sha256").write_text(hashlib.sha256(design_path.read_bytes()).hexdigest() + f"  {design_path.name}\n")
    print(f"wrote {design_path}, {list_path}: {len(o):,} drives, A {n_a:,}, B {n_b:,}")


def load_design() -> tuple[dict, pd.DataFrame]:
    """The frozen design and drive list, refused if either has changed since it was written."""
    design_path = OUT / f"ab_test_{FREEZE}.json"
    want = (OUT / f"{design_path.name}.sha256").read_text().split()[0]
    if hashlib.sha256(design_path.read_bytes()).hexdigest() != want:
        sys.exit(f"{design_path} does not match its checksum")
    design = json.loads(design_path.read_text())
    list_path = OUT / design["assignment"]["list"]
    if hashlib.sha256(list_path.read_bytes()).hexdigest() != design["assignment"]["list_sha256"]:
        sys.exit(f"{list_path} does not match the design's checksum")
    drives = pd.read_csv(list_path)
    if abtest.assignment_hash(drives.serial_number, drives.arm) != design["assignment"]["assignment_sha256"]:
        sys.exit("the drive list does not match the design's assignment hash")
    return design, drives


def score(through: str, drive_days: Path, drives_file: Path) -> dict:
    design, listed = load_design()
    look = next((k for k in design["analysis"]["looks"] if k["through"] == through), None)
    if look is None:
        sys.exit(f"{through} is not a planned look: {[k['through'] for k in design['analysis']['looks']]}")
    last = duckdb.sql(f"SELECT max(date) FROM '{drive_days}'").fetchall()[0][0]
    if str(last) < through:
        sys.exit(f"the data end on {last}, before the look on {through}")
    o = outcomes(design["freeze"], through, drive_days, drives_file, only=listed.serial_number)
    o = listed.merge(o, on="serial_number", how="left")          # a listed drive with no row in the new data still counts, at no cost
    rule_a, rule_b = design["arms"]["A"]["rule"], design["arms"]["B"]["rule"]
    result = split_test(o, o.arm.to_numpy(), rule_a, rule_b)
    result["decision"] = "difference" if abs(result["z"]) > look["reject_if_abs_z_above"] else "no difference shown"
    result["boundary"], result["listed"], result["found_in_data"] = look["reject_if_abs_z_above"], len(listed), int(o.days.notna().sum())
    result["both_rules_on_every_drive"] = describe(o, rule_a, rule_b)
    out = REPORTS / f"ab_test_score_{through}.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("n_a", "n_b", "srm_p", "cost_a_per_1000", "cost_b_per_1000", "diff_per_1000", "z", "boundary", "decision")}, indent=1))
    return result


def figure(win: pd.DataFrame, aat: pd.DataFrame) -> None:
    from bbrel import plots
    plt = plots.plt
    plots.setup()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [1.15, 1]})
    order = ["one look at the end", "the planned looks at their boundaries", "the planned looks at 1.96", "a look at every checkpoint", "drive-days treated as independent"]
    labels = ["One look,\nat the end", "Four planned\nlooks, at their\nboundaries", "Four looks,\neach at 1.96", "A look\nevery week", "Drive-days\ncounted as\nseparate drives"]
    means = [100 * aat[m].mean() for m in order]
    colors = [plots.SERIES[0] if v <= 6.5 else plots.SERIES[1] for v in means]
    left.bar(range(len(order)), means, color=colors, width=0.62)
    for i, m in enumerate(order):
        left.scatter([i] * len(aat), 100 * aat[m], color=plots.TEXT, s=10, zorder=3)
        left.text(i, max(100 * aat[m].max(), means[i]) + 2, f"{means[i]:.0f} %" if means[i] >= 10 else f"{means[i]:.1f} %", ha="center", color=plots.TEXT)
    left.axhline(5, color=plots.NEUTRAL, linestyle="--", linewidth=1.2)
    left.text(len(order) - 0.55, 6.5, "5 % allowed", color=plots.TEXT_2, ha="right", fontsize=9)
    left.set_xticks(range(len(order)), labels, fontsize=8.5)
    left.set_ylabel("random splits that found a difference (%)")
    left.set_title("A/A tests: both halves got the same rule")
    left.grid(axis="x", visible=False)

    end = win[win.look == 4].reset_index(drop=True)
    y = np.arange(len(end))[::-1]
    right.errorbar(end.paired_diff_per_1000, y + 0.14, xerr=1.96 * end.split_se_per_1000, fmt="none", ecolor=plots.SERIES[1], elinewidth=5, alpha=0.55,
                   label="what a split test can tell apart (±1.96 SE)")
    right.errorbar(end.paired_diff_per_1000, y - 0.14, xerr=1.96 * end.paired_se_per_1000, fmt="o", color=plots.SERIES[0], ecolor=plots.SERIES[0], elinewidth=2.2,
                   markersize=5, label="both rules on every drive (±1.96 SE)")
    right.axvline(0, color=plots.NEUTRAL, linewidth=1.2)
    right.set_yticks(y, [f"{w[:4]}–{w[16:18]}" for w in end.year], fontsize=9)
    right.set_xlabel("cost per 1,000 drives over the year, rule B minus rule A (planned swaps)")
    right.set_title("The difference each year, and what a split can see")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.5)
    right.grid(axis="y", visible=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "88_ab_test.png")
    plt.close(fig)


def tables() -> None:
    win, aat = pd.read_csv(TABLES / "ab_test_years.csv"), pd.read_csv(TABLES / "ab_test_aa.csv")
    s = json.loads((REPORTS / "ab_test.json").read_text())
    print("| Way of testing | Splits that found a difference | Range over the nine years |\n|---|---|---|")
    for m in s["aa"]["mean"]:
        print(f"| {m[0].upper() + m[1:]} | {100 * s['aa']['mean'][m]:.1f} % | {100 * s['aa']['min'][m]:.1f}–{100 * s['aa']['max'][m]:.1f} % |")
    print("\n| Year | Drives | Failures | Run to failure | Rule A | Rule B | B − A, every drive | B − A, split test | Split stopped at look |\n|---|---|---|---|---|---|---|---|---|")
    for r, stop in zip(win[win.look == 4].itertuples(), aat.split_test_stopped_at_look):
        print(f"| {r.year} | {r.drives:,} | {r.failures:,} | {r.run_to_failure_per_1000:.1f} | {r.cost_per_1000_a:.1f} | {r.cost_per_1000_b:.1f} | "
              f"{r.paired_diff_per_1000:+.2f} (z {r.paired_z:+.1f}) | {r.split_diff_per_1000:+.2f} (z {r.split_z:+.1f}) | {'' if pd.isna(stop) else int(stop)} |")
    print("\n| Look | Cost per 1,000: run to failure | Rule A | Rule B | Caught, A | Caught, B |\n|---|---|---|---|---|---|")
    for k, e in s["by_look"].items():
        print(f"| {k} | {e['run_to_failure_per_1000']:.1f} | {e['cost_a_per_1000']:.1f} | {e['cost_b_per_1000']:.1f} | {100 * e['caught_a']:.0f} % | {100 * e['caught_b']:.0f} % |")
    print("\n| Cut in failure rate | Drive-years in each arm |\n|---|---|")
    for cut, need in s["drive_years_per_arm"].items():
        print(f"| {cut} % | {need:,.0f} |")
    design_path = OUT / f"ab_test_{FREEZE}.json"
    if design_path.exists():
        d = json.loads(design_path.read_text())
        print("\n| Look | Through | Boundary on z | Standard error per 1,000 | Expected B − A | Smallest difference seen 80 % of the time | Chance of seeing the expected one |\n|---|---|---|---|---|---|---|")
        for e, look in zip(d["expected"]["by_look"], d["analysis"]["looks"]):
            print(f"| {e['look']} | {look['through']} | {e['boundary']} | {e['se_per_1000']:.2f} | {e['expected_diff_per_1000']:+.2f} | {e['detectable_per_1000']:.2f} | {100 * e['power_at_expected']:.0f} % |")
        print(json.dumps({k: d[k] for k in ("population", "assignment", "balance")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["rehearse", "freeze", "score", "tables", "figure"])
    ap.add_argument("--through")
    ap.add_argument("--drive-days", type=Path, default=DATA / "drive_days.parquet")
    ap.add_argument("--drives", type=Path, default=DATA / "drives.parquet")
    a = ap.parse_args()
    if a.command == "score":
        if not a.through:
            sys.exit("score needs --through, a planned look")
        score(a.through, a.drive_days, a.drives)
    else:
        redraw = lambda: figure(pd.read_csv(TABLES / "ab_test_years.csv"), pd.read_csv(TABLES / "ab_test_aa.csv"))  # noqa: E731
        {"rehearse": rehearse, "freeze": freeze, "tables": tables, "figure": redraw}[a.command]()


if __name__ == "__main__":
    main()
