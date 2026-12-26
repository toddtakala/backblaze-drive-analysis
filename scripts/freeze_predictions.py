"""Freeze the predictions this analysis makes about data that does not exist yet.

Run once, after `run_all.py`, on data through the freeze date. Writes predictions/frozen_<date>.json with each
prediction and the rule it will be scored by, and refuses to overwrite it: a frozen file is only worth something
if it is not edited after the fact. Its date is only as good as the first place its hash was published.

On the full-history run (metrics.json starts before the freeze date's study year) the file is
predictions/frozen_<date>_full_history.json, a second set next to the one-year study's, and the failure forecast
carries, for the 6- and 12-month horizons, the interval calibrated on the rolling backtest's errors.

    .venv/bin/python scripts/freeze_predictions.py
    BBREL_DATA=data/processed_2026-12-31 BBREL_REPORTS=reports_2026-12-31 \
        python scripts/freeze_predictions.py --freeze 2026-12-31     # a later freeze, from its own run_all
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from bbrel import forecast, oos, spares  # noqa: E402
from bbrel.paths import DATA as PROC, METRICS, TABLES  # noqa: E402  (BBREL_DATA, BBREL_REPORTS)

OUT = Path("predictions")
FREEZE = "2026-09-30"                                   # last day of data the predictions use (--freeze)
HORIZONS = ("2026-12-31", "2027-03-31", "2027-06-30", "2027-09-30")   # the next four quarter-ends (horizons())
STOCK_LEADS = (1, 2, 4, 8)
STOCK_SERVICE = 0.95
WEEKS_PER_YEAR = 365.25 / 7


def horizons(freeze: str, n: int = 4) -> tuple[str, ...]:
    """The n quarter-ends after the freeze date."""
    q = pd.Timestamp(freeze).to_period("Q")
    return tuple(str((q + k).end_time.date()) for k in range(1, n + 1))


def main() -> None:
    global FREEZE, HORIZONS
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", default=FREEZE, help="last day of data (default %(default)s)")
    ap.add_argument("--force", action="store_true", help="overwrite, only before any later data is seen")
    a = ap.parse_args()
    FREEZE, HORIZONS = a.freeze, horizons(a.freeze)
    M = json.load(open(METRICS))
    full = M["fleet"]["dates"][0] < "2025-10-01"
    out = OUT / (f"frozen_{FREEZE}_full_history.json" if full else f"frozen_{FREEZE}.json")
    if out.exists() and not a.force:
        sys.exit(f"{out} exists. Frozen predictions are not regenerated; pass --force only before any later "
                 f"data has been looked at.")
    assert M["fleet"]["dates"][1] == FREEZE, "metrics.json is not from data through the freeze date"

    # ---- 1. failures by quarter-end, fleet frozen at the freeze date (the same call as the next-year forecast)
    fd = forecast.load_drives(PROC / "drives.parquet")
    phi = M["forecast"]["next_year"]["dispersion"]
    life = forecast.fit_life_models(forecast.as_of(fd, forecast.day(FREEZE)))
    fc = []
    for h in HORIZONS:
        tab, tot = forecast.forecast(fd, FREEZE, h, False, models=life, phi=phi)
        fc.append({"through": h, "fleet": {k: tot[k] for k in ("expected", "pi_lo", "pi_hi", "pi_disp_lo", "pi_disp_hi")},
                   "models": tab[["model", "drives", "expected", "pi_disp_lo", "pi_disp_hi"]].to_dict("records")})
    if full:
        # the interval widened by the rolling backtest's errors (forecast.calibrated_intervals), 6 and 12 months
        rbt = pd.read_csv(TABLES / "forecast_rolling_backtest.csv")
        for h in fc:
            months = round((pd.Timestamp(h["through"]) - pd.Timestamp(FREEZE)).days / 30.44)
            if months in (6, 12):
                h["fleet"]["calibrated"] = forecast.calibrate_forward(rbt, h["fleet"]["expected"],
                                                                      h["fleet"]["pi_disp_hi"], months, FREEZE)
    year = M["forecast"]["next_year"]
    assert abs(fc[-1]["fleet"]["expected"] - year["expected"]) < 1e-6 * year["expected"], \
        "the 12-month horizon does not reproduce the published next-year forecast"

    # ---- 2. early-warning watch list: models flagged in the last month screened
    scr = pd.read_csv(TABLES / "early_warning_screen.csv")
    last = scr[scr.month == scr.month.max()]
    watch = last[last.flag_eb].sort_values("eb_q050", ascending=False)
    eb = next(s for s in M["early_warning"]["scores"] if s["rule"] == "flag_eb")
    emerging = {e["model"] for e in M["early_warning"]["emerging"]}

    # ---- 3. alarm catch rates
    cm = M["cm_efficacy"]
    ft = cm["catch_ftti"]

    # ---- 4. pending-sector prevalence
    ls = M["lse"]

    # ---- 5. spares: per-model stock, mean from the next-year forecast, spread from this year at the lead time
    ny = pd.read_csv(TABLES / "forecast_next_year.csv").set_index("model").expected / WEEKS_PER_YEAR
    disp = M["spares"]["dispersion"]["model"]
    stock = {str(L): dict(zip(ny.index, map(int, spares.stock_level(ny * L, disp[str(L)], STOCK_SERVICE))))
             for L in STOCK_LEADS}
    bt = pd.DataFrame(M["spares"]["backtest"]["rows"])
    bt = bt[(bt.pooling == "model") & (bt.method == "nb")].set_index("lead_weeks")

    frozen = {
        "what": "Predictions about Backblaze Drive Stats after the freeze date, made from data up to it.",
        "data_through": FREEZE, "data_from": M["fleet"]["dates"][0], "written": date.today().isoformat(),
        "inputs": {"metrics_json_sha256": oos.sha256_of(str(METRICS)),
                   "drives": M["fleet"]["drives"], "failures": M["fleet"]["failures"]},
        "scoring": "scripts/score_predictions.py applies each scoring_rule to data after the freeze date. "
                   "No prediction here is to be edited once later data is ingested.",
        "predictions": {
            "failure_forecast": {
                "claim": "Failures among the drives in service on the freeze date, cumulative to each quarter-end.",
                "scoring_rule": "Count failures in (freeze, through] among drives in service on the freeze date, "
                                "for the models forecast. Hit: the fleet count is inside the dispersion-calibrated "
                                "90 % interval. Also report actual / expected and the share of models inside their "
                                "own interval (the backtest covered 81 %)."
                                + (" Where a horizon has a 'calibrated' interval (6 and 12 months), score it too: "
                                   "the rolling backtest's own intervals covered about half the 6-month and few of "
                                   "the 12-month outcomes; the calibrated one covered about 90 % of both." if full else ""),
                "known_bias": "The fleet is frozen: drives retired after the freeze date cannot fail in the data, "
                              "so the count should come in somewhat under the forecast.",
                "backtest": {"expected": M["forecast"]["backtest"]["ex_ante"]["expected"],
                             "actual": M["forecast"]["backtest"]["actual"],
                             "model_coverage": M["forecast"]["backtest"]["ex_ante"]["coverage_pi_disp"]},
                "horizons": fc},
            "early_warning_watch_list": {
                "claim": f"Models flagged in {scr.month.max()} (3-month window) still fail out of proportion to "
                         f"same-age drives in the next 3 months.",
                "scoring_rule": "Run the same screen on the updated data and read the row for the third month "
                                "after the freeze. A flag is confirmed if the exact 95 % lower bound of "
                                "observed / expected is above 1 (the backtest's definition).",
                "backtest_precision": eb["precision"], "flagged": int(len(watch)),
                "expected_confirmed": round(eb["precision"] * len(watch), 1),
                "models": [{"model": r.model, "observed": int(r.observed), "expected": round(r.expected, 2),
                            "ratio": round(r.ratio, 2), "eb_q050": round(r.eb_q050, 2),
                            "emerging_this_year": r.model in emerging} for r in watch.itertuples()]},
            "alarm_catch_rate": {
                "claim": "The share of failures preceded by a SMART alarm stays where it was measured.",
                "scoring_rule": "Among failures after the freeze date: the share with an alarm before the failure "
                                "day, and the share with one at least 7 days before. Consistent if the new 95 % "
                                "Wilson interval contains the frozen value.",
                "alarm_rule": cm["alarm_rule"],
                "fleet": {"any_lead": cm["catch"], "lead_7d": ft["fleet"]["catch"], "failures": cm["failures_scored"]},
                "by_model": {m: {"any_lead": next(x["catch"] for x in cm["by_model"] if x["model"] == m),
                                 "lead_7d": v["catch"], "failures": v["failures"]}
                             for m, v in ft["by_model"].items()}},
            "pending_sector_prevalence": {
                "claim": "The share of drive-days with a pending sector (SMART 197 > 0) stays where it was measured.",
                "scoring_rule": "The same share over drive-days after the freeze date, with a drive-clustered "
                                "95 % interval. Consistent if that interval contains the frozen value. The fleet "
                                "is a year older on average, and prevalence rises with age, so a rise is the "
                                "expected direction.",
                "fleet": ls["prevalence"], "fleet_ci": [ls["prevalence_lo"], ls["prevalence_hi"]],
                "by_model": {r["model"]: r["prevalence"] for r in ls["by_model"]}},
            "spares_stock": {
                "claim": f"One stock per drive model, sized for {100 * STOCK_SERVICE:.0f} % service, runs short in "
                         f"about 5 % of lead-time windows, barring a fleet-wide cluster.",
                "scoring_rule": "For each lead time, the share of (model, window) pairs after the freeze date "
                                "whose failures exceed the frozen stock, over every window of whole weeks. "
                                "Target 5 %; the backtest gave 5-9 % with the April cluster and 3-5 % without.",
                "service": STOCK_SERVICE,
                "backtest_short_share": {str(L): float(bt.loc[L, "stockout_share"]) for L in STOCK_LEADS},
                "dispersion": {str(L): disp[str(L)] for L in STOCK_LEADS},
                "total_stock": {L: int(sum(v.values())) for L, v in stock.items()},
                "stock_by_lead_weeks": stock},
        },
    }
    OUT.mkdir(exist_ok=True)
    out.write_text(json.dumps(frozen, indent=1, default=float) + "\n")
    Path(str(out) + ".sha256").write_text(f"{oos.sha256_of(out)}  {out.name}\n")
    p = frozen["predictions"]
    print(f"wrote {out}")
    for h in fc:
        f = h["fleet"]
        print(f"  failures to {h['through']}: {f['expected']:.0f} ({f['pi_disp_lo']}-{f['pi_disp_hi']})")
    print(f"  watch list: {[m['model'] for m in p['early_warning_watch_list']['models']]}")
    print(f"  catch {cm['catch']:.3f} (7-day {ft['fleet']['catch']:.3f}); pending prevalence {ls['prevalence']:.4f}; "
          f"stock {p['spares_stock']['total_stock']}")


if __name__ == "__main__":
    main()
