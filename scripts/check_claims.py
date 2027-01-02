"""Does every headline number in reports/FULL_HISTORY.md, and in the README's full-history table, still match the results files it came from?

    python scripts/check_claims.py [--reports reports] [--json out.json]

Each claim below is a piece of the report's own text plus, for each number in it, where that number comes from. The check
fails if the text is no longer in the report, if a listed number isn't in the text, or if the source, rounded as printed,
gives something else. It reads numbers only: whether the words around them are fair is for a reader to judge.
`--reports` points it at another run's results, which shows the sentences a rerun would change. `--json` writes the report's claims.
"""
from __future__ import annotations

import argparse
import json
import re
from functools import cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# (id, text in the report, [(number as printed, source)])   m = metrics.json, t(name) = a table, see `sources`
CLAIMS = [
    ("scope", "Their history covers 432,708 drives, 596.0 million drive-days and 22,953 failures",
     [("432,708", "m.fleet.drives"), ("596.0", "m.fleet.drive_days / 1e6"), ("22,953", "m.fleet.failures")]),
    ("afr", "1.41 % (1.39–1.42); by year from 0.96 % (2020–21) to 1.95 % (2018–19)",
     [("1.41", "m.fleet.afr_pct"), ("1.39", "m.fleet.afr_lo"), ("1.42", "m.fleet.afr_hi"), ("0.96", "years.afr_pct['2020–21']"), ("1.95", "years.afr_pct['2018–19']")]),
    ("wdc", "WDC fails at 0.57× Toshiba's rate (0.43–0.76), and that holds with errors clustered by drive model (0.37–0.88)",
     [("0.57", "m.glm_manufacturer_irr.WDC.irr"), ("0.43", "m.glm_manufacturer_irr.WDC.irr_lo"), ("0.76", "m.glm_manufacturer_irr.WDC.irr_hi"),
      ("0.37", "m.model_level.clustered_by_model.WDC.irr_lo"), ("0.88", "m.model_level.clustered_by_model.WDC.irr_hi")]),
    ("regimes", "19 wear-out, 4 constant, 5 infant mortality",
     [("19", "regimes['wear-out (increasing hazard)']"), ("4", "regimes['random / constant hazard']"), ("5", "regimes['infant mortality (decreasing hazard)']")]),
    ("batches", "0.49: 22 of 23 models show significant cohort effects",
     [("0.49", "cohort.tau2_pooled"), ("22", "cohort.significant"), ("23", "cohort.models")]),
    ("temperature", "−0.06 eV (−0.16 to 0.04): still no acceleration in the fleet's range; curvature is significant (p = 0.0006)",
     [("−0.06", "m.temperature_arrhenius.ea_ev"), ("−0.16", "m.temperature_arrhenius.ea_lo"), ("0.04", "m.temperature_arrhenius.ea_hi"), ("0.0006", "m.temperature_arrhenius.quad_p")]),
    ("brand_table_wdc", "| WDC | 0.57 (0.45–0.73) | 0.57 (0.37–0.88) | 0.60 (0.29–1.21) | 0.53 (0.27–1.06) |",
     [("0.45", "m.model_level.quasi_poisson.WDC.irr_lo"), ("0.73", "m.model_level.quasi_poisson.WDC.irr_hi"), ("0.60", "meta(False, 'WDC').ratio"), ("0.29", "meta(False, 'WDC').lo"),
      ("1.21", "meta(False, 'WDC').hi"), ("0.53", "meta(True, 'WDC').ratio"), ("0.27", "meta(True, 'WDC').lo"), ("1.06", "meta(True, 'WDC').hi")]),
    ("vintage", "A model that entered the fleet a year later fails 1.10× as often (1.00–1.22, p = 0.057)",
     [("1.10", "meta(True, 'vintage_per_year').ratio"), ("1.00", "meta(True, 'vintage_per_year').lo"), ("1.22", "meta(True, 'vintage_per_year').hi"), ("0.057", "meta(True, 'vintage_per_year').p_value")]),
    ("mix", "from 0.46 % in 2016–17 to 1.34 % in 2025–26", [("0.46", "mix.afr_from_age_and_model_mix_pct['2016–17']"), ("1.34", "mix.afr_from_age_and_model_mix_pct['2025–26']")]),
    ("year_2018", "2018–19 runs at 1.8× its mix prediction (1.21–2.72)",
     [("1.8", "mix.year_effect['2018–19']"), ("1.21", "mix.year_effect_lo['2018–19']"), ("2.72", "mix.year_effect_hi['2018–19']")]),
    ("trend_years", "5 of 9 years shift by four or more weeks. Five years have a significant within-year trend.",
     [("5", "m.spc.phase2.years_with_4plus_shifted_weeks"), ("9", "len(m.spc.years)"), ("5", "m.spc.years_with_trend")]),
    ("holiday", "the window is below 1 in 8 of 9 years, and significantly below in 5. The pooled ratio is 0.55× (0.48–0.62)",
     [("8", "(holiday.rate_ratio < 1).sum()"), ("9", "len(holiday)"), ("5", "(holiday.rr_hi < 1).sum()"), ("0.55", "m.special_causes.holiday.pooled.rate_ratio"),
      ("0.48", "m.special_causes.holiday.pooled.rr_lo"), ("0.62", "m.special_causes.holiday.pooled.rr_hi")]),
    ("clusters", "Pooled, clusters run at 2.10× (1.97–2.25) their year's rate, for 2.6 weeks a year on average",
     [("2.10", "m.redundancy.cluster_rr"), ("2.6", "m.redundancy.cluster_weeks")]),
    ("cluster_2023", "| Mar – May 2023 | 7 | 777 | 2.15 (1.91–2.42) |",
     [("777", "cluster.failures['2023-03-20']"), ("2.15", "cluster.rate_ratio['2023-03-20']"), ("1.91", "cluster.rr_lo['2023-03-20']"), ("2.42", "cluster.rr_hi['2023-03-20']")]),
    ("cusum", "It also raises 11 alarm episodes away from any cluster, 1.2 a year", [("11", "m.prospective.false_alarm_episodes"), ("1.2", "m.prospective.false_alarms_per_year")]),
    ("cusum_h6", "at h = 6, 7 of 8 clusters are caught and 0.7 false episodes a year remain",
     [("7", "grid[(grid.rr == 2) & (grid.h == 6)].caught.iloc[0]"), ("8", "grid.clusters.iloc[0]"), ("0.7", "grid[(grid.rr == 2) & (grid.h == 6)].false_alarms_per_year.iloc[0]")]),
    ("forecast_6", "| 6 months | 17 | 1.02 | 7 of 17 | 25 % |",
     [("17", "six.origins"), ("1.02", "six.median_actual_over_expected"), ("7", "six.coverage_pi_disp * six.origins"), ("25", "six.mean_abs_pct_error")]),
    ("baseline_6", "| 6 months | 5 of 17 | 4 of 17 | 17 of 17 |",
     [("5", "base(6, 'last_quarter').wins"), ("4", "base(6, 'last_year').wins"), ("17", "base(6, 'datasheet').wins"), ("17", "base(6, 'last_year').origins")]),
    ("baseline_12", "| 12 months | 5 of 16 | 1 of 16 | 16 of 16 |",
     [("5", "base(12, 'last_quarter').wins"), ("1", "base(12, 'last_year').wins"), ("16", "base(12, 'datasheet').wins"), ("16", "base(12, 'last_year').origins")]),
    ("baseline_error", "36 % of a model's failures at six months against 30–31 % for the recent rates, and 38 % at twelve against 34–36 %",
     [("36", "base(6, 'last_year').forecast_pct"), ("30", "base(6, 'last_year').baseline_pct"), ("31", "base(6, 'last_quarter').baseline_pct"),
      ("38", "base(12, 'last_year').forecast_pct"), ("34", "base(12, 'last_year').baseline_pct"), ("36", "base(12, 'last_quarter').baseline_pct")]),
    ("forecast_12", "| 12 months | 16 | 1.18 | 1 of 16 | 33 % |",
     [("16", "twelve.origins"), ("1.18", "twelve.median_actual_over_expected"), ("1", "twelve.coverage_pi_disp * twelve.origins"), ("33", "twelve.mean_abs_pct_error")]),
    ("calibrated_6", "| 6 months | 14 | 43 % | 93 % | ±70 % of the forecast |",
     [("14", "cal6.origins"), ("43", "100 * cal6.coverage_pi_disp"), ("93", "100 * cal6.coverage_pi_cal"), ("70", "round(cal6.median_width_pi_cal_pct / 2, -1)")]),
    ("calibrated_12", "| 12 months | 12 | 8 % | 92 % | ±90 % of the forecast |",
     [("12", "cal12.origins"), ("8", "100 * cal12.coverage_pi_disp"), ("92", "100 * cal12.coverage_pi_cal"), ("90", "round(cal12.median_width_pi_cal_pct / 2, -1)")]),
    ("sd_log", "The sd of log(actual / forecast) is 0.34 at 6 months and 0.40 at 12", [("0.34", "m.forecast.calibrated.sd_log_6m"), ("0.40", "m.forecast.calibrated.sd_log_12m")]),
    ("next_year", "5,522 failures for Oct 2026 – Sep 2027. The model's own interval is 5,028–6,023; the calibrated one is **2,840–10,730**",
     [("5,522", "m.forecast.next_year.expected"), ("5,028", "m.forecast.next_year.pi_disp_lo"), ("6,023", "m.forecast.next_year.pi_disp_hi"),
      ("2,840", "round(m.forecast.calibrated.next_year.pi_cal_lo, -1)"), ("10,730", "round(m.forecast.calibrated.next_year.pi_cal_hi, -1)")]),
    ("last_year", "**Last year's actual:** 4,669 failures", [("4,669", "m.forecast.next_year.last_year_failures")]),
    ("spares", "| The forecast plus the dispersion measured at the lead time | 8.5 % |", [("8.5", "100 * spares.mean_stockout_share['nb']")]),
    ("spares_poisson", "| The forecast alone (Poisson) | 12.6 % |", [("12.6", "100 * spares.mean_stockout_share['poisson']")]),
    ("spares_rate", "| Last half-year's rate | 15.9 % |", [("15.9", "100 * spares.mean_stockout_share['rate']")]),
    ("spares_target", "It reached the 5 % target at only 5 of 17 origins", [("5", "(spares.origins - spares.origins_over_target)['nb']"), ("17", "spares.origins['nb']")]),
    ("shrunk_years", "The shrunk ratio beat the raw ratio in 8 of 9 years", [("8", "m.shrinkage.half_split.year_ahead.shrunk_beats_raw_all"), ("9", "m.shrinkage.half_split.year_ahead.years")]),
    ("shrunk_small", "On small models it beat the raw ratio by a wide margin (mean absolute error 8 vs 26 failures), but the first two years, with only five and nine age-usable models, make up most of that gap. Against \"every model is average\" (10) it won in 6 of 9 years",
     [("8", "small.shrunk"), ("26", "small.raw"), ("10", "small.fleet_average"),
      ("6", "(t('shrinkage_year_ahead').mae_shrunk_small < t('shrinkage_year_ahead').mae_fleet_average_small).sum()"), ("9", "len(t('shrinkage_year_ahead'))")]),
    ("catch", "On that basis catch is 0.50 (study: 0.76), median lead is 61 days, and the false-alarm rate is 0.012 per drive-year",
     [("0.50", "m.policy_sim.monitoring.catch"), ("61", "m.policy_sim.monitoring.lead_median_d"), ("0.012", "m.policy_sim.monitoring.false_alarm_rate_per_drive_year")]),
    ("policy_cheapest", "monitoring is the cheapest policy at a failure-to-planned cost ratio of 3 and 5, and breaks even at about 2.4; - at 10, \"later age + monitoring\" costs slightly less (61.2 % of the run-to-failure cost, against 61.6 % for monitoring)",
     [("3", "3 if policy(3).set_index('policy').cost['monitoring'] == policy(3).cost.min() else 0"), ("5", "5 if cheapest(5) == 'monitoring' else 0"), ("2.4", "rule.rules['rule in use'].break_even_ratio"), ("10", "10 if cheapest(10) == 'later age + monitoring' else 0"),
      ("61.2", "100 * policy(10).set_index('policy').cost_vs_rtf['later age + monitoring']"), ("61.6", "100 * policy(10).set_index('policy').cost_vs_rtf['monitoring']")]),
    ("policy_20", "age replacement plus monitoring is cheapest at 20", [("20", "20 if cheapest(20) == 'age + monitoring' else 0")]),
    ("policy_saving", "39 % instead of 55 % at a ratio of 10", [("39", "100 * (1 - min(policy(10).cost_vs_rtf))")]),
    ("silent", "The silent share is 27 % over the history", [("27", "100 * m.cm_efficacy.silent_share")]),
    ("prediction", "Median PR-AUC is 0.057 against 0.041, and prevalence is 0.0002",
     [("0.057", "pred.logistic_pr_auc.median()"), ("0.041", "pred.gbm_pr_auc.median()"), ("0.0002", "pred.prevalence.median()")]),
    ("weights", "boosting leads in 5 of 7 years (median 0.072). Against logistic regression also trained without them it leads in 5, clearly in 3",
     [("5", "weights.boosting_beats_published_logistic"), ("7", "weights.years"), ("5", "weights.boosting_beats_unweighted_logistic"), ("0.072", "weights.median_pr_auc.boosting_unweighted"), ("3", "weights.clear_wins")]),
    ("weights_scores", "expected 2.2× the failure days that came", [("2.2", "weights.expected_over_observed.logistic_weighted[-1]")]),
    ("prediction_years", "Logistic regression beats gradient boosting in all seven years", [("seven", "(pred.logistic_pr_auc > pred.gbm_pr_auc).sum()")]),
    ("prediction_recall", "Median recall is 0.69 against 0.74", [("0.69", "pred.gbm_recall_at_rule_budget.median()"), ("0.74", "pred.rule_recall.median()")]),
    ("all_history", "It beat the three-year window in 2 of 7 years (median PR-AUC 0.053 against 0.057)",
     [("2", "(drift(7, 'all').logistic_pr_auc > drift(7, '3y').logistic_pr_auc).sum()"), ("0.053", "drift(7, 'all').logistic_pr_auc.median()"), ("0.057", "drift(7, '3y').logistic_pr_auc.median()")]),
    ("horizons", "Median PR-AUC is 0.057 at 7 days, 0.107 at 30 and 0.133 at 90. Lift over prevalence falls from 223× to 95× and 37×",
     [("0.107", "drift(30, '3y').logistic_pr_auc.median()"), ("0.133", "drift(90, '3y').logistic_pr_auc.median()"), ("223", "drift(7, '3y').logistic_lift.median()"),
      ("95", "drift(30, '3y').logistic_lift.median()"), ("37", "drift(90, '3y').logistic_lift.median()")]),
    ("retired", "alarmed drives are retired at 0.040 per drive-year, unalarmed at 0.025",
     [("0.040", "m.retirement.totals.alarmed.retire_per_drive_year"), ("0.025", "m.retirement.totals.not_alarmed.retire_per_drive_year")]),
    ("hidden", "come to about 170 hidden failures over nine years: 0.8 % of the observed count. No year exceeds 2.6 %",
     [("170", "round(m.retirement.hidden.hidden_failures, -1)"), ("0.8", "100 * hidden.hidden_failures.sum() / hidden.observed_failures.sum()"), ("2.6", "hidden.hidden_share_pct.max()")]),
    ("pending", "rises from 0.23 % in 2017–18 to 2.1 % in 2025–26. New episodes run from 0.8 to 3.8 per 100 drive-years",
     [("0.23", "100 * lse.prevalence['2017–18']"), ("2.1", "100 * lse.prevalence['2025–26']"), ("0.8", "lse.onsets_per_100_drive_years['2017–18']"), ("3.8", "lse.onsets_per_100_drive_years.max()")]),
    ("pending_mean", "than the history's average (1.26 %) suggests", [("1.26", "100 * m.lse.prevalence")]),
    ("same_batch", "1.3 % more same-cohort failure pairs within 14 days than an age-matched shuffle gives (p = 0.016)",
     [("1.3", "100 * (cohort.timing.excess_ratio - 1)"), ("14", "cohort.timing.window_days"), ("0.016", "cohort.timing.p_value")]),
]

# Full-history numbers quoted on the one-year study's page.
ONE_YEAR_CLAIMS = [
    ("baseline_one_year", "(lower error at 1 of 16 twelve-month origins)", [("1", "base(12, 'last_year').wins"), ("16", "base(12, 'last_year').origins")]),
]

# The same, for the table that opens README.md. Its sources are the report's.
README_CLAIMS = [
    ("backlog", "leaves out the 12,896 drives", [("12,896", "rule.backlog.drives")]),
    ("alert_budget", "held 62 % of a year's failures in the median of seven test years, against 45 % for alarmed drives in random order",
     [("62", "100 * budget('boosting, no weights')"), ("45", "100 * budget('alarm rule, random order')"), ("seven", "len(t('alarm_triage_budget').study_year.unique())")]),
    ("alarm_order", "the riskiest quarter held 55 % of the next year's failures", [("55", "100 * triage.ranking_mean.boosting.first_25pct")]),
    ("bayes_dropped", "better in 3 of 5 years, where 4 were needed", [("3", "triage.bayes_rule.log_loss_wins"), ("5", "triage.bayes_rule.years")]),
    ("dependence", "drives that share a bad quarter leaves 14, and for drives installed together 12",
     [("14", "dep.verdicts.p_by_quarter.wear_out"), ("12", "dep.verdicts.p_by_install_quarter.wear_out")]),
    ("fleet_years", "widens the interval to 1.25–1.57 %", [("1.25", "dep.fleet_by_year.lo"), ("1.57", "dep.fleet_by_year.hi")]),
    ("wdc_jackknife", "leaving out one model at a time gives 0.27–1.20", [("0.27", "dep.wdc_jackknife.lo"), ("1.20", "dep.wdc_jackknife.hi")]),
    ("fleet", "AFR **1.41 %** (1.39–1.42) over 432,708 drives, 596.0 million drive-days and 22,953 failures",
     [("1.41", "m.fleet.afr_pct"), ("1.39", "m.fleet.afr_lo"), ("1.42", "m.fleet.afr_hi"), ("432,708", "m.fleet.drives"), ("596.0", "m.fleet.drive_days / 1e6"), ("22,953", "m.fleet.failures")]),
    ("scope", "**432,708 hard drives, 49 models, 596.0 million drive-days, 22,953 failures.**",
     [("432,708", "m.fleet.drives"), ("49", "m.fleet.models"), ("596.0", "m.fleet.drive_days / 1e6"), ("22,953", "m.fleet.failures")]),
    ("years", "from 0.96 % (2020–21) to 1.95 % (2018–19)", [("0.96", "years.afr_pct['2020–21']"), ("1.95", "years.afr_pct['2018–19']")]),
    ("mix", "a rise from 0.46 % in 2016–17 to 1.34 % in 2025–26", [("0.46", "mix.afr_from_age_and_model_mix_pct['2016–17']"), ("1.34", "mix.afr_from_age_and_model_mix_pct['2025–26']")]),
    ("regimes", "**19 of 28 fitted models wear out with age**; 4 have a constant hazard and 5 fail early",
     [("19", "regimes['wear-out (increasing hazard)']"), ("4", "regimes['random / constant hazard']"), ("5", "regimes['infant mortality (decreasing hazard)']"),
      ("28", "regimes['wear-out (increasing hazard)'] + regimes['random / constant hazard'] + regimes['infant mortality (decreasing hazard)']")]),
    ("hazard", "holds at 0.8–1.1 % a year up to age 2.5, then climbs: 1.5 % at 3 years, 2.2 % at 5 and 3.7 % at 6.5",
     [("0.8", "ages[ages.index < 2.5].min()"), ("1.1", "ages[ages.index < 2.5].max()"), ("1.5", "ages[3.0]"), ("2.2", "ages[5.0]"), ("3.7", "ages[6.5]")]),
    ("wdc", "**WDC fails at 0.57× Toshiba's rate** (0.37–0.88, with errors clustered by drive model)",
     [("0.57", "m.glm_manufacturer_irr.WDC.irr"), ("0.37", "m.model_level.clustered_by_model.WDC.irr_lo"), ("0.88", "m.model_level.clustered_by_model.WDC.irr_hi")]),
    ("vintage", "fails 1.10× as often (1.00–1.22), but that could be chance (p = 0.057)",
     [("1.10", "meta(True, 'vintage_per_year').ratio"), ("1.00", "meta(True, 'vintage_per_year').lo"), ("1.22", "meta(True, 'vintage_per_year').hi"), ("0.057", "meta(True, 'vintage_per_year').p_value")]),
    ("temperature", "activation energy −0.06 eV (−0.16 to 0.04)",
     [("−0.06", "m.temperature_arrhenius.ea_ev"), ("−0.16", "m.temperature_arrhenius.ea_lo"), ("0.04", "m.temperature_arrhenius.ea_hi")]),
    ("batches", "fail in 22 of 23 models", [("22", "cohort.significant"), ("23", "cohort.models")]),
    ("same_batch", "1.3 % more pairs within 14 days than an age-matched shuffle gives (p = 0.016)",
     [("1.3", "100 * (cohort.timing.excess_ratio - 1)"), ("14", "cohort.timing.window_days"), ("0.016", "cohort.timing.p_value")]),
    ("holiday", "0.55× the normal rate (0.48–0.62), below normal in 8 of 9 years",
     [("0.55", "m.special_causes.holiday.pooled.rate_ratio"), ("0.48", "m.special_causes.holiday.pooled.rr_lo"), ("0.62", "m.special_causes.holiday.pooled.rr_hi"),
      ("8", "(holiday.rate_ratio < 1).sum()"), ("9", "len(holiday)")]),
    ("clusters", "they run at 2.10× their year's rate", [("2.10", "m.redundancy.cluster_rr")]),
    ("cusum", "flags all 8 clusters and raises 1.2 false alarm episodes a year",
     [("8", "grid[(grid.rr == 2) & (grid.h == 3)].caught.iloc[0]"), ("8", "grid.clusters.iloc[0]"), ("1.2", "m.prospective.false_alarms_per_year")]),
    ("forecast", "median actual ÷ forecast 1.02), but its own 90 % interval held the outcome only 7 times in 17, and 1 in 16 at twelve months",
     [("1.02", "six.median_actual_over_expected"), ("7", "six.coverage_pi_disp * six.origins"), ("17", "six.origins"), ("1", "twelve.coverage_pi_disp * twelve.origins"), ("16", "twelve.origins")]),
    ("calibrated", "covers 93 % and 92 %", [("93", "100 * cal6.coverage_pi_cal"), ("92", "100 * cal12.coverage_pi_cal")]),
    ("baseline", "lower error at 4 of 17 six-month origins and 1 of 16 twelve-month ones",
     [("4", "base(6, 'last_year').wins"), ("17", "base(6, 'last_year').origins"), ("1", "base(12, 'last_year').wins"), ("16", "base(12, 'last_year').origins")]),
    ("baseline_frozen", "at 4 of 17 six-month origins and 1 of 16 twelve-month ones, so it is expected to lose",
     [("4", "base(6, 'last_year').wins"), ("17", "base(6, 'last_year').origins"), ("1", "base(12, 'last_year').wins"), ("16", "base(12, 'last_year').origins")]),
    ("next_year", "5,522 failures (calibrated interval 2,840–10,730), against 4,669 last year",
     [("5,522", "m.forecast.next_year.expected"), ("2,840", "round(m.forecast.calibrated.next_year.pi_cal_lo, -1)"), ("10,730", "round(m.forecast.calibrated.next_year.pi_cal_hi, -1)"),
      ("4,669", "m.forecast.next_year.last_year_failures")]),
    ("spares", "ran short in 8.5 % of windows, against 12.6 % for the forecast alone and 15.9 % for last half-year's rate",
     [("8.5", "100 * spares.mean_stockout_share['nb']"), ("12.6", "100 * spares.mean_stockout_share['poisson']"), ("15.9", "100 * spares.mean_stockout_share['rate']")]),
    ("spares_target", "met at only 5 of 17 origins", [("5", "(spares.origins - spares.origins_over_target)['nb']"), ("17", "spares.origins['nb']")]),
    ("catch", "catches **50 %** of failures with a median warning of 61 days, at 0.012 false alarms per drive-year. 27 % of failures give no warning",
     [("50", "100 * m.policy_sim.monitoring.catch"), ("61", "m.policy_sim.monitoring.lead_median_d"), ("0.012", "m.policy_sim.monitoring.false_alarm_rate_per_drive_year"),
      ("27", "100 * m.cm_efficacy.silent_share")]),
    ("policy", "costs 3 planned swaps or more, the cheapest policy includes the alarm (it breaks even at about 2.4), and at a ratio of 10 it saves 39 %",
     [("3", "3 if 'monitoring' in cheapest(3) and 'monitoring' in cheapest(5) and 'monitoring' in cheapest(10) and 'monitoring' in cheapest(20) else 0"), ("10", "10 if 'monitoring' in cheapest(10) else 0"), ("2.4", "rule.rules['rule in use'].break_even_ratio"), ("39", "100 * (1 - min(policy(10).cost_vs_rtf))")]),
    ("doe", "all 64 combinations of six alarm settings on nine past years", [("64", "doe.runs"), ("six", "len(doe.factors)"), ("nine", "doe.years")]),
    ("doe_pick", "the cheapest of the 64 on the six years used to pick and on the three later years",
     [("64", "64 if doe.in_use.screen_rank == 1 and doe.in_use.check_rank == 1 and doe.winner.run == doe.in_use.run else 0"), ("six", "len(doe.screen_years)"),
      ("three", "len(doe.check_years)")]),
    ("doe_earlier", "costs 12.2 more planned swaps per 1,000 drives a year on those three years", [("12.2", "doe.challenger.check.diff_per_1000"), ("three", "doe.challenger.check.years")]),
    ("ab_design", "compared on 350,252 drives assigned at random", [("350,252", "abdesign.population.eligible"), ("350,252", "abdesign.assignment.arm_a + abdesign.assignment.arm_b")]),
    ("ab_looks", "four planned looks to September 2027", [("four", "len(abdesign.analysis.looks)"), ("2027", "int(abdesign.analysis.looks[-1].through[:4])")]),
    ("ab_aa", "finds a difference that is not there 4.8 % of the time; looking every week finds one 31.8 % of the time, and counting drive-days as drives 88.7 %",
     [("4.8", "100 * ab.aa.mean['the planned looks at their boundaries']"), ("31.8", "100 * ab.aa.mean['a look at every checkpoint']"),
      ("88.7", "100 * ab.aa.mean['drive-days treated as independent']")]),
    ("network", "a Bayesian network of 46 nodes", [("46", "gm.loss_network.library.nodes")]),
    ("network_back", "the chance that a fleet-wide cluster was on is 32 %, against 4.9 % on an ordinary day",
     [("32", "100 * gm.loss_network.exact.p_cluster_given_lost"), ("4.9", "100 * gm.loss_network.exact.p_cluster")]),
    ("health_states", "fails within 30 days 23 times as often as a healthy one", [("30", "30"), ("23", "hmm.what_follows[1].times_healthy")]),
    ("health_alarm", "60.1 against 59.7 planned swaps per 1,000 drives", [("60.1", "hmm.alarm.test.model.cost_per_1000"), ("59.7", "hmm.alarm.test.rule_in_use.cost_per_1000")]),
    ("rate_seasons", "recorded 1.48 times as often on a Thursday as on a Sunday, and at 0.59 of the usual rate",
     [("1.48", "rate.weekday.highest_over_lowest"), ("0.59", "rate.holiday.multiplier")]),
    ("rate_left", "Of the 23 weeks with the most left unexplained, 13 are weeks already marked as clusters", [("23", "rate.left_over.cluster_weeks"), ("13", "rate.left_over.top_weeks_that_are_cluster_weeks")]),
    ("rate_forecast", "it said 8,808 failures against 4,669 actual, where last year's rate gave 4,924",
     [("8,808", "rate.held_out.fleet.network"), ("4,669", "rate.held_out.fleet.actual"), ("4,924", "rate.held_out.fleet.last_years_rate")]),
    ("xgb_contest", "in 6 of 7 test years and logistic regression in none", [("6", "xgb.contest.years_xgboost_beats_sklearn"), ("7", "xgb.contest.years + xgb.contest.years_xgboost_beats_logistic")]),
    ("xgb_survival", "80 % of the time, against 77 % for a Cox regression and 64 % from age and maker alone",
     [("80", "100 * xgb.survival.by_model[0].concordance"), ("77", "100 * xgb.survival.by_model[4].concordance"), ("64", "100 * xgb.survival.by_model[6].concordance")]),
    ("xgb_fair", "beats the published logistic regression in 5 of 7", [("5", "xgb.contest.years_unweighted_xgboost_beats_logistic"), ("7", "xgb.contest.years")]),
    ("xgb_blind", "it reaches 78 %", [("78", "100 * xgb.survival.by_model[1].concordance")]),
    ("prediction", "in all seven test years (median PR-AUC 0.057 against 0.041, at a prevalence of 0.0002)",
     [("seven", "(pred.logistic_pr_auc > pred.gbm_pr_auc).sum()"), ("seven", "len(pred)"), ("0.057", "pred.logistic_pr_auc.median()"), ("0.041", "pred.gbm_pr_auc.median()"), ("0.0002", "pred.prevalence.median()")]),
    ("pending", "rises from 0.23 % in 2017–18 to 2.1 % in 2025–26, so a rebuild meets more of them now than the history's average of 1.26 %",
     [("0.23", "100 * lse.prevalence['2017–18']"), ("2.1", "100 * lse.prevalence['2025–26']"), ("1.26", "100 * m.lse.prevalence")]),
    ("retired", "(0.040 per drive-year against 0.025), but the failures this could hide come to about 170 over nine years, 0.8 % of the observed count",
     [("0.040", "m.retirement.totals.alarmed.retire_per_drive_year"), ("0.025", "m.retirement.totals.not_alarmed.retire_per_drive_year"), ("170", "round(m.retirement.hidden.hidden_failures, -1)"),
      ("0.8", "100 * hidden.hidden_failures.sum() / hidden.observed_failures.sum()")]),
]


class Dot(dict):
    __getattr__ = dict.__getitem__


def baseline(table: pd.DataFrame, horizon: int, name: str) -> Dot:
    """How the life-model forecast did against one simple forecast, over the rolling-backtest origins."""
    g = table[(table.horizon_months == horizon) & (table.baseline == name)]
    return Dot(origins=len(g), wins=int((g.skill > 0).sum()), forecast_pct=100 * g.forecast_wape.median(), baseline_pct=100 * g.baseline_wape.median())


def sources(reports: Path) -> dict:
    m = json.loads((reports / "metrics.json").read_text(), object_hook=Dot)
    t = cache(lambda name: pd.read_csv(reports / "tables" / f"{name}.csv"))
    windows, policies, meta = t("special_cause_windows"), t("policy_sim_summary"), t("brand_meta_regression")
    policy = lambda ratio: policies[(policies.cost_ratio == ratio) & (policies.false_alarm_scale == 1)]  # noqa: E731
    drift, spares = t("prediction_drift"), t("spares_rolling_summary")
    return {
        "m": m, "t": t, "policy": policy, "cheapest": lambda r: policy(r).sort_values("cost").policy.iloc[0],
        "meta": lambda vintage, term: meta[(meta.vintage == vintage) & (meta.term == term)].iloc[0],
        "drift": lambda h, train: drift[(drift.horizon_d == h) & (drift.train == train) & (drift.subset == "all")].set_index("study_year"),
        "mix": t("afr_year_decomposition").set_index("label"), "years": t("afr_by_study_year").set_index("label"),
        "holiday": windows[windows.window == "holiday"], "cluster": windows[windows.window == "cluster"].set_index("start"),
        "regimes": m.weibull_regimes, "cohort": m.batches["install cohort"], "grid": t("cusum_grid"), "small": m.shrinkage.half_split.year_ahead.mean_mae_small,
        "six": m.forecast.rolling.summary["6"], "twelve": m.forecast.rolling.summary["12"], "cal6": m.forecast.calibrated.summary["6"], "cal12": m.forecast.calibrated.summary["12"],
        "spares": spares[(spares.pooling == "model") & (spares.lead_weeks == 4)].set_index("method"), "pred": t("prediction_by_year"),
        "ab": json.loads((reports / "ab_test.json").read_text(), object_hook=Dot), "doe": json.loads((reports / "alarm_doe.json").read_text(), object_hook=Dot),
        "gm": json.loads((reports / "graphical_models.json").read_text(), object_hook=Dot), "hmm": json.loads((reports / "health_hmm.json").read_text(), object_hook=Dot),
        "rate": json.loads((reports / "rate_decomposition.json").read_text(), object_hook=Dot), "xgb": json.loads((reports / "xgboost_study.json").read_text(), object_hook=Dot),
        "abdesign": json.loads((ROOT / "predictions" / "ab_test_2026-09-30.json").read_text(), object_hook=Dot),
        "ages": pd.Series({band.band_lo: band.afr_pct for band in m.afr_by_age_band_fleet}),
        "base": lambda horizon, name: baseline(t("forecast_baselines_backtest"), horizon, name),
        "triage": json.loads((reports / "alarm_triage.json").read_text(), object_hook=Dot),
        "budget": lambda name: t("alarm_triage_budget").query("per_day == 20 and model == @name").new_failures_caught.median(),
        "rule": json.loads((reports / "rule_in_use.json").read_text(), object_hook=Dot), "dep": json.loads((reports / "dependence_checks.json").read_text(), object_hook=Dot),
        "weights": json.loads((reports / "training_weights.json").read_text(), object_hook=Dot), "hidden": t("retirement_hidden_failures"), "lse": t("lse_by_year").set_index("label"),
    }


WORDS = {"three": 3, "four": 4, "six": 6, "seven": 7, "nine": 9}


def agrees(printed: str, value: float) -> bool:
    """Does the source round to the number as printed?"""
    s = printed.replace(",", "").replace("−", "-")
    if s in WORDS:
        return value == WORDS[s]
    places = len(s.partition(".")[2])
    return abs(float(s) - float(value)) <= 0.5 * 10 ** -places * (1 + 1e-6)


def check(claims, text: str, names: dict) -> list[dict]:
    flat = lambda s: re.sub(r"\s+", " ", s)  # noqa: E731
    text = flat(text)
    out = []
    for key, quote, numbers in claims:
        problems, found = [], []
        if flat(quote) not in text:
            problems.append("the report no longer says this")
        for printed, source in numbers:
            if printed.lower() not in quote.lower():
                problems.append(f"{printed} is not in the text")
            value = float(eval(source, {"len": len, "min": min, "round": round}, names))
            found.append({"printed": printed, "value": value, "source": source, "agrees": agrees(printed, value)})
            if not found[-1]["agrees"]:
                problems.append(f"printed {printed}, source gives {value:.5g}")
        out.append({"id": key, "text": quote, "numbers": found, "problems": problems})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=ROOT / "reports")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    names, failed = sources(a.reports), False
    for name, claims, path in (("report", CLAIMS, ROOT / "reports" / "FULL_HISTORY.md"), ("README", README_CLAIMS, ROOT / "README.md"),
                               ("one-year page", ONE_YEAR_CLAIMS, ROOT / "docs" / "one-year-study.md")):
        got = check(claims, path.read_text(), names)
        if a.json and name == "report":
            a.json.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n")
        bad = [c for c in got if c["problems"]]
        print(f"{name}: {len(got)} claims, {sum(len(c['numbers']) for c in got)} numbers; {len(bad)} claims don't match")
        for c in bad:
            print(f"\n{c['id']}: {c['text']}\n   " + "\n   ".join(c["problems"]))
        failed = failed or bool(bad)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
