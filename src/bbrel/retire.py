"""Informative retirement: are drives taken out of service because they look sick?

A drive that leaves the fleet without a failure flag is treated as censored, which assumes its leaving says
nothing about its risk. If operators pull drives that throw SMART warnings, the warned drives that would have
failed leave as "retired", the failure count and AFR are biased low, and the alarm scores look worse than they
are (the failures they would have caught never happen in the data).

Test: drive-days are split by model x study year x age band x alarm status, where a drive is in alarm from the
first day of the policy's high-severity rule (pending/offline sectors or reported uncorrectables, the pol
table's policy_high) onward. A Poisson GLM of retirements (a drive's last day, no failure, more than
END_MARGIN_D before the end of the data) on alarm status with model, year and age terms gives the retirement
rate ratio of alarmed drives. The failures hidden by retirement are then estimated per cell: the retirements of
alarmed drives above what the unalarmed rate predicts, times the chance an alarmed drive in that cell fails
within FOLLOW_D days had it stayed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

END_MARGIN_D = 30
FOLLOW_D = 365


def cells(con, drives_path, years_from: str = "2017-10-01") -> pd.DataFrame:
    """model x study year x age band x alarmed: drive-days, retirements and failures. Needs the pol table."""
    return con.execute(f"""
        WITH m AS (SELECT serial_number, model, (first_date - DATE '1970-01-01')::INT AS d_first,
                          (last_date - DATE '1970-01-01')::INT AS d_last, event, age_ok, entry_age_d
                   FROM '{drives_path}'),
        endd AS (SELECT max(d_last) AS d_end FROM m),
        fa AS (SELECT serial_number, min(day) FILTER (WHERE policy_high) AS first_alarm FROM pol GROUP BY 1),
        x AS (
          SELECT p.serial_number, p.model, p.day,
                 fa.first_alarm IS NOT NULL AND p.day >= fa.first_alarm AS alarmed,
                 -- study years run Oct-Sep, labelled by the starting year
                 year(DATE '1970-01-01' + p.day::INT + INTERVAL 92 DAY) - 1 AS study_year,
                 least(floor((m.entry_age_d + p.day - m.d_first) / 365.25), 8)::INT AS age_y,
                 p.day = m.d_last AND NOT m.event AND m.d_last < endd.d_end - {END_MARGIN_D} AS retired,
                 p.day = m.d_last AND m.event AS failed
          FROM pol p JOIN m USING (serial_number) JOIN fa USING (serial_number), endd
          WHERE m.age_ok AND p.day >= (DATE '{years_from}' - DATE '1970-01-01')::INT)
        SELECT model, study_year, age_y, alarmed, count(*) AS drive_days,
               sum(retired::INT) AS retirements, sum(failed::INT) AS failures
        FROM x GROUP BY ALL ORDER BY ALL""").df()


def retirement_glm(c: pd.DataFrame) -> dict:
    """Retirement rate ratio for alarmed vs not-alarmed drive-days, net of model, study year and age."""
    d = c[c.drive_days > 0].copy()
    d["log_exp"] = np.log(d.drive_days)
    for col in ("model", "study_year", "age_y"):
        d[col] = d[col].astype(str)
    out = {}
    for y, f in (("retirements", "retirements ~ alarmed + C(model) + C(study_year) + C(age_y)"),
                 ("failures", "failures ~ alarmed + C(model) + C(study_year) + C(age_y)")):
        m = smf.glm(f, d.assign(alarmed=d.alarmed.astype(int)), family=sm.families.Poisson(),
                    offset=d.log_exp).fit(scale="X2")
        b, se = m.params["alarmed"], m.bse["alarmed"]
        out[y] = {"rate_ratio": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)),
                  "hi": float(np.exp(b + 1.96 * se)), "p_value": float(m.pvalues["alarmed"]),
                  "dispersion": float(m.scale)}
    tot = d.groupby("alarmed")[["drive_days", "retirements", "failures"]].sum()
    tot["retire_per_drive_year"] = 365.25 * tot.retirements / tot.drive_days
    tot["fail_per_drive_year"] = 365.25 * tot.failures / tot.drive_days
    out["totals"] = {("alarmed" if k else "not_alarmed"): v for k, v in tot.round(6).to_dict("index").items()}
    return out


def hidden_failures(c: pd.DataFrame, follow_d: int = FOLLOW_D) -> tuple[pd.DataFrame, dict]:
    """Per study year: excess retirements of alarmed drives (over the unalarmed rate in the same model, year and
    age cell) and the failures those drives would have had in follow_d days, at their cell's alarmed hazard
    (pooled over age within model x year where a cell has too few failures to say)."""
    k = ["model", "study_year", "age_y"]
    a = c[c.alarmed].set_index(k)
    u = c[~c.alarmed].set_index(k)
    j = a.add_suffix("_a").join(u.add_suffix("_u"), how="left").fillna(0)
    rate_u = (j.retirements_u / j.drive_days_u).where(j.drive_days_u > 0, 0.0)
    j["expected_retirements"] = rate_u * j.drive_days_a
    j["excess_retirements"] = (j.retirements_a - j.expected_retirements).clip(lower=0)
    # failure hazard of alarmed drive-days, pooled over age in model x year
    my = j.groupby(level=["model", "study_year"])[["failures_a", "drive_days_a"]].transform("sum")
    haz = my.failures_a / my.drive_days_a
    j["p_fail_follow"] = 1 - np.exp(-haz * follow_d)
    j["hidden_failures"] = j.excess_retirements * j.p_fail_follow
    by_year = j.groupby(level="study_year").agg(
        alarmed_retirements=("retirements_a", "sum"), expected_retirements=("expected_retirements", "sum"),
        excess_retirements=("excess_retirements", "sum"), hidden_failures=("hidden_failures", "sum"),
        alarmed_failures=("failures_a", "sum"))
    obs = c.groupby("study_year").failures.sum()
    by_year["observed_failures"] = obs
    by_year["hidden_share_pct"] = 100 * by_year.hidden_failures / by_year.observed_failures
    by_year = by_year.reset_index()
    tot = by_year.drop(columns=["study_year", "hidden_share_pct"]).sum()
    summary = {k2: float(v) for k2, v in tot.items()}
    summary["hidden_share_pct"] = float(100 * tot.hidden_failures / tot.observed_failures)
    summary["follow_d"] = follow_d
    return by_year, summary
