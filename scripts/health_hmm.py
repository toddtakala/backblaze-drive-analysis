"""A hidden Markov model of drive health, fitted on daily SMART signals, judged by what follows its states and as an alarm.

    PYTHONPATH=src python scripts/health_hmm.py            # needs hmmlearn and the processed drive-days; figure 92
    PYTHONPATH=src python scripts/health_hmm.py --figure   # redraw figure 92 from the results

The model (bbrel.health): three hidden states, left to right, and twelve daily symbols built from the alarm rule's own
signals. It is fitted without failure labels on a random twelfth of the drives, October 2023 to September 2025.

    states      what each state emits, how long a drive stays in it, and how often failure follows within 30 days, on
                a second twelfth of the drives the fit did not see
    selection   two, three and four states, and a three-state model free to move back, compared on those unseen drives
    alarm       "the model believes the drive is failing" as an alarm rule, on the A/B test's drives and cost metric
                (scripts/ab_test.py). The threshold is set on the year to September 2025 and judged on the year after.

Writes reports/health_hmm.json, reports/tables/health_hmm_*.csv and reports/figures/92_health_hmm.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import ab_test  # noqa: E402
from bbrel import abtest, health  # noqa: E402
from bbrel.paths import DATA, FIGURES, REPORTS, TABLES  # noqa: E402

FIT = ("2023-09-30", "2025-09-30")                        # the fit sees days after the first date, through the second
TUNE, TEST = ("2024-09-30", "2025-09-30"), ("2025-09-30", "2026-09-30")
PARTS = 12                                                # drives are split into twelfths by a hash of the serial number
THRESHOLDS = (0.5, 0.8, 0.95, 0.99, 0.999)
SYMBOLS = 12
OUT = REPORTS / "health_hmm.json"


def symbols(start: str, end: str, where: str, serials: pd.Series | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """The drives chosen (with the day each failed, if it did) and their drives x days matrix of daily symbols."""
    g = abtest.GROWTH_DAYS
    con = duckdb.connect()
    drives = DATA / "drives.parquet"
    if serials is not None:
        con.register("chosen", pd.DataFrame({"serial_number": serials}))
        where = "serial_number IN (SELECT serial_number FROM chosen)"
    con.execute(f"""CREATE TEMP TABLE pick AS
        SELECT serial_number, row_number() OVER (ORDER BY serial_number) - 1 AS row,
               CASE WHEN event THEN (last_date - DATE '{start}')::INT END AS fail
        FROM '{drives}' WHERE {where}""")
    got = con.execute(f"""
        WITH d AS (
          SELECT p.row, (d.date - DATE '{start}')::INT AS day,
                 coalesce(d.pending_sectors, 0) + coalesce(d.offline_uncorrectable, 0) AS pending,
                 coalesce(d.reported_uncorrectable, 0) AS unc, coalesce(d.reallocated_sectors, 0) AS r5
          FROM '{DATA / "drive_days.parquet"}' d JOIN pick p USING (serial_number)
          WHERE d.date BETWEEN DATE '{start}' - {g} AND DATE '{end}'),
        s AS (
          SELECT row, day, pending, unc,
                 r5 > min(r5) OVER (PARTITION BY row ORDER BY day RANGE BETWEEN {g} PRECEDING AND CURRENT ROW) AS grew
          FROM d)
        SELECT row, day, ((pending > 0)::INT + (pending >= 8)::INT) * 4 + (unc > 0)::INT * 2 + grew::INT AS code
        FROM s WHERE day > 0""").fetchnumpy()
    who = con.execute("SELECT serial_number, row, fail FROM pick ORDER BY row").df()
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    m = np.full((len(who), days), health.MISSING, dtype=np.uint8)
    m[got["row"], got["day"] - 1] = got["code"]
    fail = who.fail.astype(float).to_numpy()
    for i in np.flatnonzero(np.isfinite(fail) & (fail > 0) & (fail <= days)):    # nothing is read after the failure day
        m[i, int(fail[i]):] = health.MISSING
    return who, m


def sequences(m: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """A matrix as hmmlearn wants it: the seen symbols of each drive in turn, and each drive's count."""
    seen = m != health.MISSING
    lengths = seen.sum(axis=1)
    return m[seen].reshape(-1, 1).astype(int), [int(n) for n in lengths if n > 0]


def fit(X, lengths, states: int, forward_only: bool = True, seed: int = 0):
    from hmmlearn.hmm import CategoricalHMM

    model = CategoricalHMM(n_components=states, n_features=SYMBOLS, n_iter=40, tol=1e-2, init_params="", params="ste", random_state=seed)
    model.startprob_ = np.array([0.9] + [0.1 / (states - 1)] * (states - 1))
    model.transmat_ = health.left_to_right(states, 0.995) if forward_only else np.full((states, states), 0.005 / (states - 1)) + np.eye(states) * (0.995 - 0.005 / (states - 1))
    quiet = np.linspace(0.995, 0.2, states)                 # the first state mostly shows no signal; later states show more
    model.emissionprob_ = np.column_stack([quiet] + [(1 - quiet) / (SYMBOLS - 1)] * (SYMBOLS - 1))
    model.fit(X, lengths)
    return model


def bic(model, X, lengths, states: int, forward_only: bool) -> tuple[float, float]:
    ll = model.score(X, lengths)
    free = (states - 1) + ((states - 1) if forward_only else states * (states - 1)) + states * (SYMBOLS - 1)
    return float(ll / len(X)), float(-2 * ll + free * np.log(len(X)))


_SHARED: dict = {}                                        # the fit and unseen sequences, inherited by the worker processes


def fit_one(config: tuple[int, bool]) -> dict:
    states, forward_only = config
    mdl = fit(_SHARED["X"], _SHARED["L"], states, forward_only)
    per_day, b = bic(mdl, _SHARED["Xn"], _SHARED["Ln"], states, forward_only)
    return {"states": states, "moves": "forward only" if forward_only else "any", "log_likelihood_per_day_unseen": per_day, "bic_unseen": b,
            "converged": bool(mdl.monitor_.converged), "iterations": int(mdl.monitor_.iter),
            "params": (mdl.startprob_, mdl.transmat_, mdl.emissionprob_)}


def what_follows(who: pd.DataFrame, m: np.ndarray, belief: np.ndarray) -> pd.DataFrame:
    """For each state (the likeliest given the past): its share of drive-days and how often failure follows within 30 days."""
    seen = m != health.MISSING
    state = belief.argmax(axis=2)
    fail = who.fail.astype(float).to_numpy()
    day = np.arange(1, m.shape[1] + 1)[None, :]
    soon = np.isfinite(fail)[:, None] & (fail[:, None] - day >= 0) & (fail[:, None] - day < 30)
    rows = []
    for k, name in enumerate(health.STATES):
        here = seen & (state == k)
        rows.append({"state": name, "drive_days": int(here.sum()), "share_of_drive_days": float(here.sum() / seen.sum()),
                     "fail_within_30d_per_1000": float(1000 * (here & soon).sum() / max(1, here.sum()))})
    out = pd.DataFrame(rows)
    out["times_healthy"] = out.fail_within_30d_per_1000 / out.fail_within_30d_per_1000[0]
    return out


def alarm_costs(window: tuple[str, str], start_p, trans, emit) -> tuple[pd.DataFrame, dict]:
    """Cost per 1,000 drives over a year of the A/B test's drives, for the model's alarm at each threshold and for the two rules."""
    o = ab_test.window(*window)
    who, m = symbols(window[0], window[1], "", serials=o.serial_number)
    assert (who.serial_number.to_numpy() == o.serial_number.to_numpy()).all()
    fail = ab_test.day(o.fail)
    belief = health.filtered(m, start_p, trans, emit)
    cost = lambda alarm: 1000 * float(abtest.cost(alarm, fail).mean())  # noqa: E731
    caught = lambda alarm: float(((alarm < fail) & np.isfinite(fail)).sum() / np.isfinite(fail).sum())  # noqa: E731
    swaps = lambda alarm: 1000 * float(((alarm < fail) & np.isfinite(alarm)).mean())  # noqa: E731
    rows = []
    for label, prob in (("failing", belief[:, :, 2]), ("degrading or failing", belief[:, :, 1:].sum(axis=2))):
        for t in THRESHOLDS:
            a = health.first_day_above(prob, t)
            rows.append({"alarm_on": label, "threshold": t, "cost_per_1000": cost(a), "caught": caught(a), "swaps_per_1000": swaps(a)})
    a_use, a_b = abtest.alarm_day(o, abtest.RULE_A), abtest.alarm_day(o, ab_test.challenger())
    base = {"drives": len(o), "failures": int(np.isfinite(fail).sum()), "run_to_failure": cost(np.full(len(o), np.inf)),
            "rule_in_use": {"cost_per_1000": cost(a_use), "caught": caught(a_use), "swaps_per_1000": swaps(a_use)},
            "rule_b": {"cost_per_1000": cost(a_b), "caught": caught(a_b), "swaps_per_1000": swaps(a_b)}}
    return pd.DataFrame(rows), base


def run() -> None:
    cut = lambda k: f"NOT had_reset IS NULL AND hash(serial_number) % {PARTS} = {k} AND last_date > DATE '{FIT[0]}' AND first_date <= DATE '{FIT[1]}'"  # noqa: E731
    who_fit, m_fit = symbols(*FIT, cut(0))
    who_new, m_new = symbols(*FIT, cut(1))
    X, L = sequences(m_fit)
    Xn, Ln = sequences(m_new)
    print(f"fit on {len(L):,} drives, {len(X):,} drive-days; unseen: {len(Ln):,} drives", flush=True)

    _SHARED.update(X=X, L=L, Xn=Xn, Ln=Ln)
    configs = ((2, True), (3, True), (4, True), (3, False))
    with ProcessPoolExecutor(len(configs)) as pool:        # the four fits side by side
        fitted = list(pool.map(fit_one, configs))
    start_p, trans, emit = fitted[1].pop("params")
    choices = pd.DataFrame([{k: v for k, v in f.items() if k != "params"} for f in fitted])
    print(choices.to_string(), flush=True)
    assert emit[0, 0] > emit[1, 0] > emit[2, 0], "states are named by how quiet they are"

    belief = health.filtered(m_new, start_p, trans, emit)
    follows = what_follows(who_new, m_new, belief)
    emis = pd.DataFrame({"symbol": [health.describe_symbol(c) for c in range(SYMBOLS)], **{s: emit[k] for k, s in enumerate(health.STATES)}})
    # for the unseen drives that failed in the period: days from the first day the model believed "failing" to the failure
    fail = who_new.fail.astype(float).to_numpy()
    failed = np.isfinite(fail) & (fail > 0) & (fail <= m_new.shape[1])
    first = health.first_day_above(belief[:, :, 2], 0.5)
    lead = (fail - first)[failed & np.isfinite(first) & (first < fail)]
    ever_worse = health.first_day_above(belief[:, :, 1:].sum(axis=2), 0.5)

    tune, tune_base = alarm_costs(TUNE, start_p, trans, emit)
    best = tune.sort_values("cost_per_1000").iloc[0]
    test, test_base = alarm_costs(TEST, start_p, trans, emit)
    picked = test[(test.alarm_on == best.alarm_on) & (test.threshold == best.threshold)].iloc[0]

    TABLES.mkdir(parents=True, exist_ok=True)
    choices.to_csv(TABLES / "health_hmm_selection.csv", index=False)
    follows.to_csv(TABLES / "health_hmm_states.csv", index=False)
    emis.to_csv(TABLES / "health_hmm_emissions.csv", index=False)
    pd.concat([tune.assign(year="tune"), test.assign(year="test")]).to_csv(TABLES / "health_hmm_alarm.csv", index=False)
    signal = lambda k, bit: float(emit[k, [c for c in range(SYMBOLS) if bit(c)]].sum())  # noqa: E731
    summary = {
        "fit": {"drives": len(L), "drive_days": int(len(X)), "from": FIT[0], "through": FIT[1], "unseen_drives": len(Ln), "unseen_failures": int(failed.sum())},
        "start": start_p.tolist(), "transitions": trans.tolist(), "sojourn_days": [None if not np.isfinite(d) else float(d) for d in health.sojourn_days(trans)],
        "emits": {s: {"no_signal": float(emit[k, 0]), "pending": signal(k, lambda c: c >= 4), "pending_8_or_more": signal(k, lambda c: c >= 8),
                      "uncorrectable": signal(k, lambda c: c & 2), "reallocated_grew": signal(k, lambda c: c & 1)} for k, s in enumerate(health.STATES)},
        "what_follows": follows.to_dict("records"),
        "selection": choices.to_dict("records"),
        "before_failure": {"failures": int(failed.sum()), "believed_failing_first": int(len(lead)), "median_days_before": float(np.median(lead)) if len(lead) else None,
                           "quartiles_days_before": [float(v) for v in np.percentile(lead, [25, 75])] if len(lead) else None,
                           "never_left_healthy": int((failed & ~(ever_worse < fail)).sum())},
        "alarm": {"picked": {"alarm_on": best.alarm_on, "threshold": float(best.threshold)},
                  "tune": {**tune_base, "model": {k: float(best[k]) for k in ("cost_per_1000", "caught", "swaps_per_1000")}},
                  "test": {**test_base, "model": {k: float(picked[k]) for k in ("cost_per_1000", "caught", "swaps_per_1000")},
                           "best_threshold_in_hindsight": float(test.cost_per_1000.min())}},
    }
    OUT.write_text(json.dumps(summary, indent=1) + "\n")
    figure(summary)
    print(json.dumps({k: summary[k] for k in ("sojourn_days", "emits", "what_follows", "before_failure", "alarm")}, indent=1))


def figure(s: dict) -> None:
    from matplotlib.patches import Circle, FancyArrowPatch

    from bbrel import plots
    plt = plots.plt
    plots.setup()
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.0, 0.95, 0.95]})
    colors = [plots.SERIES[2], plots.SERIES[3], plots.SERIES[1]]
    left.set_xlim(0, 9)
    left.set_ylim(0, 4.6)
    left.set_aspect("equal")
    left.axis("off")
    left.set_title("Three hidden states, one way only")
    xs = (1.4, 4.5, 7.6)
    follow = {r["state"]: r for r in s["what_follows"]}
    for k, (x, name) in enumerate(zip(xs, health.STATES)):
        left.add_patch(Circle((x, 2.9), 0.95, facecolor=plots.SURFACE, edgecolor=colors[k], linewidth=2.2, zorder=3))
        left.text(x, 2.9, name, ha="center", va="center", fontsize=9, zorder=4)
        stay = s["sojourn_days"][k]
        left.text(x, 1.45, ("stays " + (f"{stay / 365.25:.0f} years" if stay > 730 else f"{stay:.0f} days") if stay else "does not leave"), ha="center", fontsize=9, color=plots.TEXT_2)
        left.text(x, 0.95, f"{follow[name]['fail_within_30d_per_1000']:.2g} in 1,000 fail\nwithin 30 days", ha="center", va="top", fontsize=9, color=plots.TEXT_2)
    for a, b in zip(xs, xs[1:]):
        left.add_patch(FancyArrowPatch((a + 0.95, 2.9), (b - 0.95, 2.9), arrowstyle="-|>", mutation_scale=14, color=plots.TEXT_2, linewidth=1.4))

    signals = [("no signal", "no_signal"), ("a pending\nsector", "pending"), ("uncorrectable\nerrors", "uncorrectable"), ("reallocated\nsectors grew", "reallocated_grew")]
    x = np.arange(len(signals))
    for k, name in enumerate(health.STATES):
        mid.bar(x + (k - 1) * 0.26, [100 * s["emits"][name][key] for _, key in signals], width=0.26, color=colors[k], label=name)
    mid.set_xticks(x, [n for n, _ in signals], fontsize=7.5)
    mid.set_ylabel("days showing it (%)")
    mid.set_title("What each state shows")
    mid.legend(fontsize=8.5)
    mid.grid(axis="x", visible=False)

    t = s["alarm"]["test"]
    grid = pd.read_csv(TABLES / "health_hmm_alarm.csv")
    wide = grid[(grid.year == "test") & (grid.alarm_on == "degrading or failing") & (grid.threshold == s["alarm"]["picked"]["threshold"])].cost_per_1000.iloc[0]
    bars = [("no\nalarms", t["run_to_failure"], plots.NEUTRAL), ("rule\nin use", t["rule_in_use"]["cost_per_1000"], plots.SERIES[0]), ("model:\nfailing", t["model"]["cost_per_1000"], plots.SERIES[1]),
            ("rule B", t["rule_b"]["cost_per_1000"], plots.SERIES[0]), ("model:\ndegrading\nor failing", wide, plots.SERIES[3])]
    right.bar(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars], width=0.66)
    for i, b in enumerate(bars):
        right.text(i, b[1] + 1.2, f"{b[1]:.1f}", ha="center", fontsize=9)
    right.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
    right.set_ylabel("cost per 1,000 drives (planned swaps)")
    right.set_title("As an alarm, on a later year")
    right.grid(axis="x", visible=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "92_health_hmm.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    figure(json.loads(OUT.read_text())) if ap.parse_args().figure else run()
