"""Condition-monitoring alarm limits and the P-F interval from SMART media-error counters.

Measurand: crit = SMART 5 (reallocated sectors) + 197 (pending sectors) + 198 (offline uncorrectable),
the three media-error counters every manufacturer in the fleet reports. (SMART 187/188 are Seagate-only.)

Standard context (SMART: SFF-8035i, carried into the ATA/ACS command set as the SMART feature set):
each attribute has a raw count, a normalized value and a manufacturer threshold, and the drive
itself reports "threshold exceeded" when a pre-failure attribute's normalized value falls to its
threshold. The specification defines the reporting, not the analysis: the thresholds are vendor
firmware settings, deliberately conservative, and Backblaze Drive Stats does not record them, so the
drive's own alarm cannot be reproduced here. What the host can do is set its own limits on the raw
counts. This module does that empirically.

Alarm limits (empirical, per drive model): YELLOW at the 90th and RED at the 98th percentile of each
model's daily readings, the usual cumulative-distribution approach for a zero-based, skewed count,
grouped by model because counters and firmware behaviour differ by model. The limits are validated
against the failure history: false alarms, and failures that never alarm. Here the 90th percentile
is 0 for most models, so YELLOW means "any media error".

Scoring, per drive-day, with a 30-day horizon:
* flag rate  = share of drive-days at or above the level (the alarm burden);
* precision  = share of those drive-days whose drive fails 1-30 days later (days in the last 30 days
  of the data are excluded, since their outcome is unknown);
* recall     = share of failures with the level reached 1-30 days before failure (failures in the first
  30 days of the data are excluded: no look-back);
* lead time  = days from the first day at or above the level to failure (within the observed window).

P-F interval (RCM): P = onset of media-error growth in a drive that entered the data with zero
errors (a clean, observed onset); F = recorded failure. The time from P to F is estimated with the
product-limit estimator, censoring at the drive's last observed day, so drives still running are
handled correctly and late onsets do not bias the curve. RCM practice sets the inspection interval at
no more than half the P-F interval, so the short end of the curve sets the polling rate.
"""
from __future__ import annotations

import duckdb

from . import DUCKDB_MEMORY, DUCKDB_THREADS
import numpy as np
import pandas as pd

HORIZON = 30
PCTS = (0.90, 0.98)
LEAD_CAP = 365  # lead time = first alarm within this many days before the failure, so leads compare across years


# The alarm rule in use: any unreadable sector or uncorrectable error. The data contract states the same rule, and bbrel.contract checks that both
# projects get the same drives from it.
RULE_IN_USE = ("(coalesce(pending_sectors, 0) + coalesce(offline_uncorrectable, 0) > 0 "
               "OR coalesce(reported_uncorrectable, 0) > 0)")


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS}; SET preserve_insertion_order=false")
    return con


def build(con, drive_days, drives, min_model_days: int = 1_000_000) -> None:
    """Temp tables: dd (drive-day crit readings + fail day), limits (per-model and fleet percentiles)."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE dd AS
        SELECT m.model, m.manufacturer, d.serial_number,
               (d.date - DATE '1970-01-01')::INT AS day,
               coalesce(d.reallocated_sectors, 0) + coalesce(d.pending_sectors, 0)
                 + coalesce(d.offline_uncorrectable, 0) AS crit,
               CASE WHEN m.event THEN (m.last_date - DATE '1970-01-01')::INT END AS fail_day
        FROM '{drive_days}' d JOIN '{drives}' m USING (serial_number)
        WHERE d.date <= m.last_date  -- a drive's record ends at its first failure (prep.py)""")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE limits AS
        SELECT model, count(*) AS drive_days,
               quantile_disc(crit, {PCTS[0]}) AS p90, quantile_disc(crit, {PCTS[1]}) AS p98
        FROM dd GROUP BY 1 HAVING count(*) >= {min_model_days}""")
    fleet = con.execute(f"SELECT quantile_disc(crit, {PCTS[0]}), quantile_disc(crit, {PCTS[1]}) FROM dd").fetchone()
    con.execute(f"CREATE OR REPLACE TEMP TABLE fleet_limits AS SELECT {fleet[0]} AS p90, {fleet[1]} AS p98")
    con.execute("CREATE OR REPLACE TEMP TABLE span AS SELECT min(day) AS d0, max(day) AS d1 FROM dd")


def limits_table(con) -> pd.DataFrame:
    return con.execute("""
        SELECT l.model, any_value(d.manufacturer) AS manufacturer, l.drive_days, l.p90, l.p98,
               avg((d.crit > 0)::INT) AS share_nonzero
        FROM limits l JOIN dd d USING (model) GROUP BY l.model, l.drive_days, l.p90, l.p98 ORDER BY l.drive_days DESC""").df()


def score(con, level: str, limit_source: str = "model", by_model: bool = False) -> pd.DataFrame:
    """Score an alarm level: 'yellow' (crit > p90) or 'red' (crit > p98).

    limit_source 'model' uses each drive model's own percentile, 'fleet' one fleet-wide value.
    Restricted to drive models with their own limits, so the two sources score the same drives.
    """
    col = {"yellow": "p90", "red": "p98"}[level]
    lim = f"l.{col}" if limit_source == "model" else f"(SELECT {col} FROM fleet_limits)"
    grp = "d.model" if by_model else "'fleet'"
    return con.execute(f"""
        WITH a AS (
          SELECT {grp} AS grp, d.serial_number, d.day, d.fail_day, d.crit > {lim} AS alarm
          FROM dd d JOIN limits l USING (model)),
        dayscore AS (
          SELECT grp, count(*) FILTER (WHERE alarm) AS alarm_days, count(*) AS days,
                 count(*) FILTER (WHERE day <= (SELECT d1 FROM span) - {HORIZON}) AS days_scored,
                 count(*) FILTER (WHERE day <= (SELECT d1 FROM span) - {HORIZON}
                                  AND fail_day - day BETWEEN 1 AND {HORIZON}) AS base_hits,
                 count(*) FILTER (WHERE alarm AND day <= (SELECT d1 FROM span) - {HORIZON}) AS alarm_days_scored,
                 count(*) FILTER (WHERE alarm AND day <= (SELECT d1 FROM span) - {HORIZON}
                                  AND fail_day - day BETWEEN 1 AND {HORIZON}) AS hits
          FROM a GROUP BY 1),
        fails AS (
          SELECT grp, serial_number, any_value(fail_day) AS fail_day,
                 min(day) FILTER (WHERE alarm AND day < fail_day AND day >= fail_day - {LEAD_CAP}) AS first_alarm,
                 bool_or(alarm AND fail_day - day BETWEEN 1 AND {HORIZON}) AS caught
          FROM a WHERE fail_day IS NOT NULL GROUP BY 1, 2),
        failscore AS (
          SELECT grp, count(*) AS failures,
                 count(*) FILTER (WHERE caught) AS caught,
                 median(fail_day - first_alarm) FILTER (WHERE caught) AS median_lead_days
          FROM fails WHERE fail_day >= (SELECT d0 FROM span) + {HORIZON} GROUP BY 1)
        SELECT '{level}' AS level, '{limit_source}' AS limits, s.grp,
               s.alarm_days::DOUBLE / s.days AS flag_rate,
               s.hits::DOUBLE / nullif(s.alarm_days_scored, 0) AS precision_30d,
               s.base_hits::DOUBLE / s.days_scored AS base_rate_30d,
               (s.hits::DOUBLE / nullif(s.alarm_days_scored, 0)) / (s.base_hits::DOUBLE / s.days_scored) AS lift,
               f.caught::DOUBLE / f.failures AS recall_30d,
               f.failures, f.caught, f.median_lead_days
        FROM dayscore s LEFT JOIN failscore f USING (grp) ORDER BY s.grp""").df()


def score_by_year(con, years, min_model_days: int = 1_000_000) -> pd.DataFrame:
    """Out-of-sample alarm limits: for each study year Y (Oct-Sep), YELLOW / RED limits per model from the
    drive-days before Y only (models with at least min_model_days of them), scored on Y: flag rate and 30-day
    precision on Y's drive-days (outcome known: at least HORIZON days before the end of the data), recall and
    lead time (first alarm within LEAD_CAP days) on Y's failures. con holds build()'s dd table."""
    rows = []
    for y in years:
        y0 = int(np.datetime64(f"{y}-10-01", "D").astype(np.int64))
        y1 = int(np.datetime64(f"{y + 1}-10-01", "D").astype(np.int64)) - 1
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE ylim AS
            SELECT model, quantile_disc(crit, {PCTS[0]}) AS p90, quantile_disc(crit, {PCTS[1]}) AS p98
            FROM dd WHERE day < {y0} GROUP BY 1 HAVING count(*) >= {min_model_days}""")
        for level, col in (("yellow", "p90"), ("red", "p98")):
            r = con.execute(f"""
                WITH a AS (SELECT d.serial_number, d.day, d.fail_day, d.crit > l.{col} AS alarm
                           FROM dd d JOIN ylim l USING (model)
                           WHERE d.day BETWEEN {y0} - {LEAD_CAP} AND {y1}),
                s AS (SELECT count(*) FILTER (WHERE day >= {y0}) AS days,
                             count(*) FILTER (WHERE day >= {y0} AND alarm) AS alarm_days,
                             count(*) FILTER (WHERE day >= {y0} AND day <= (SELECT d1 FROM span) - {HORIZON}) AS days_scored,
                             count(*) FILTER (WHERE day >= {y0} AND day <= (SELECT d1 FROM span) - {HORIZON}
                                              AND fail_day - day BETWEEN 1 AND {HORIZON}) AS base_hits,
                             count(*) FILTER (WHERE alarm AND day >= {y0} AND day <= (SELECT d1 FROM span) - {HORIZON}) AS alarm_scored,
                             count(*) FILTER (WHERE alarm AND day >= {y0} AND day <= (SELECT d1 FROM span) - {HORIZON}
                                              AND fail_day - day BETWEEN 1 AND {HORIZON}) AS hits FROM a),
                f AS (SELECT serial_number, any_value(fail_day) AS fail_day,
                             min(day) FILTER (WHERE alarm AND day < fail_day AND day >= fail_day - {LEAD_CAP}) AS first_alarm,
                             bool_or(alarm AND fail_day - day BETWEEN 1 AND {HORIZON}) AS caught
                      FROM a WHERE fail_day BETWEEN {y0} AND {y1} GROUP BY 1)
                SELECT s.*, (SELECT count(*) FROM f) AS failures, (SELECT count(*) FILTER (WHERE caught) FROM f) AS caught,
                       (SELECT median(fail_day - first_alarm) FILTER (WHERE caught) FROM f) AS lead,
                       (SELECT count(*) FROM ylim) AS models,
                       (SELECT count(*) FILTER (WHERE {col} = 0) FROM ylim) AS zero_limit_models
                FROM s""").df().iloc[0]
            prec = r.hits / r.alarm_scored if r.alarm_scored else np.nan
            base = r.base_hits / r.days_scored if r.days_scored else np.nan
            rows.append({"study_year": y, "level": level, "models": int(r.models),
                         "zero_limit_models": int(r.zero_limit_models), "flag_rate": r.alarm_days / r.days,
                         "precision_30d": prec, "base_rate_30d": base, "lift": prec / base if base else np.nan,
                         "recall_30d": r.caught / r.failures if r.failures else np.nan,
                         "failures": int(r.failures), "caught": int(r.caught), "median_lead_days": r.lead})
    return pd.DataFrame(rows)


def onset_survival(con) -> tuple[pd.DataFrame, dict]:
    """Product-limit curve of time from a clean media-error onset to failure (the P-F curve).

    Returns the curve (days, cumulative probability of failure F(t) = 1 - S(t)) and a summary.
    """
    d = con.execute("""
        WITH f AS (SELECT serial_number, arg_min(crit, day) AS crit0, max(day) AS last_day,
                          any_value(fail_day) AS fail_day FROM dd GROUP BY 1),
        o AS (SELECT serial_number, min(day) AS onset FROM dd JOIN f USING (serial_number)
              WHERE f.crit0 = 0 AND dd.crit > 0 GROUP BY 1)
        SELECT o.serial_number, coalesce(f.fail_day, f.last_day) - o.onset AS t,
               (f.fail_day IS NOT NULL) AS event
        FROM o JOIN f USING (serial_number)""").df()
    t = d.t.to_numpy(dtype=float)
    e = d.event.to_numpy(dtype=bool)
    times = np.unique(t[e])
    at_risk = np.array([(t >= u).sum() for u in times])
    deaths = np.array([((t == u) & e).sum() for u in times])
    surv = np.cumprod(1 - deaths / at_risk)
    curve = pd.DataFrame({"days": times, "at_risk": at_risk, "F": 1 - surv})

    def F_at(days):
        k = np.searchsorted(times, days, side="right") - 1
        return float(curve.F.iloc[k]) if k >= 0 else 0.0

    fail_lead = t[e]
    summary = {"onsets": int(len(d)), "onsets_failed": int(e.sum()),
               "F_7d": F_at(7), "F_30d": F_at(30), "F_90d": F_at(90), "F_180d": F_at(180),
               "lead_p10_failed": float(np.quantile(fail_lead, 0.10)),
               "lead_median_failed": float(np.median(fail_lead)),
               "share_failed_within_7d": float((fail_lead <= 7).mean())}
    return curve, summary


def silent_failures(con) -> pd.DataFrame:
    """Failures with no media-error reading above zero at any time before the failure day, by manufacturer."""
    return con.execute("""
        SELECT coalesce(manufacturer, 'All') AS manufacturer, count(*) AS failures,
               count(*) FILTER (WHERE coalesce(max_crit, 0) = 0) AS silent,
               avg((coalesce(max_crit, 0) = 0)::INT) AS silent_share
        FROM (SELECT serial_number, any_value(manufacturer) AS manufacturer,
                     max(crit) FILTER (WHERE day < fail_day) AS max_crit
              FROM dd WHERE fail_day IS NOT NULL GROUP BY 1)
        GROUP BY ROLLUP (manufacturer) ORDER BY manufacturer""").df()


# ---------------------------------------------------------------------------------------------
# A rule-based monitoring policy, as recommended for drive fleets in the Hard Disk Drives reference
# (sec. 4, "Monitoring policy and thresholds"), scored against the same 30-day failure outcome.
# The "critical" tier (SMART overall health FAILED / attribute below vendor threshold) cannot be
# scored: Drive Stats records neither.
POLICY_RULES = {
    # rule: (tier, description)
    "pending_or_offline": ("high", "197 pending > 0 or 198 offline uncorrectable > 0"),
    "reported_uncorrectable": ("high", "187 reported uncorrectable > 0 (Seagate only)"),
    "realloc_growth_7d": ("medium", "5 reallocated grew in the last 7 days"),
    "realloc_level": ("watch", "5 reallocated > 0 (level, not growth)"),
    "crc_growth_7d": ("medium", "199 UDMA CRC errors grew in the last 7 days (cable, not media)"),
    "temp_over_50": ("medium", "temperature > 50 °C"),
    "temp_over_peers_5": ("medium", "temperature > 5 °C above same model + datacenter median that day"),
    "load_cycles_80pct": ("medium", "193 load cycles > 480,000 (80 % of a typical 600,000 rating)"),
    "policy_high": ("tier", "any high-tier rule"),
    "policy_high_medium_media": ("tier", "any high-tier rule or reallocation growth"),
}
GROWTH_DAYS = 7


def build_policy(con, drive_days, drives) -> None:
    """Temp table pol: one row per drive-day with a boolean per rule, plus fail_day."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE peers AS
        SELECT model, datacenter, date, median(temperature_c) AS med_temp
        FROM '{drive_days}' WHERE temperature_c BETWEEN 5 AND 80 GROUP BY ALL""")
    # where datacenter is not reported (before 2023-07) the peers are the same model on the same day
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE peers_model AS
        SELECT model, date, median(temperature_c) AS med_temp
        FROM '{drive_days}' WHERE temperature_c BETWEEN 5 AND 80 GROUP BY ALL""")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pol AS
        WITH b AS (
          SELECT d.serial_number, m.model, m.manufacturer,
                 (d.date - DATE '1970-01-01')::INT AS day,
                 CASE WHEN m.event THEN (m.last_date - DATE '1970-01-01')::INT END AS fail_day,
                 coalesce(d.reallocated_sectors, 0) AS r5, d.reported_uncorrectable AS r187,
                 coalesce(d.pending_sectors, 0) + coalesce(d.offline_uncorrectable, 0) AS r197_198,
                 coalesce(d.udma_crc_errors, 0) AS r199, d.load_cycle_count AS r193,
                 d.temperature_c AS temp, coalesce(p.med_temp, pm.med_temp) AS med_temp
          FROM '{drive_days}' d JOIN '{drives}' m USING (serial_number)
          LEFT JOIN peers p ON p.model = d.model AND p.datacenter = d.datacenter AND p.date = d.date
          LEFT JOIN peers_model pm ON d.datacenter IS NULL AND pm.model = d.model AND pm.date = d.date
          WHERE d.date <= m.last_date),
        w AS (
          SELECT *,
            min(r5) OVER win AS r5_min7, min(r199) OVER win AS r199_min7
          FROM b
          WINDOW win AS (PARTITION BY serial_number ORDER BY day
                         RANGE BETWEEN {GROWTH_DAYS} PRECEDING AND CURRENT ROW))
        SELECT serial_number, model, manufacturer, day, fail_day,
               r187 IS NOT NULL AS has_187,
               r197_198 > 0 AS pending_or_offline,
               coalesce(r187, 0) > 0 AS reported_uncorrectable,
               r5 > r5_min7 AS realloc_growth_7d,
               r5 > 0 AS realloc_level,
               r199 > r199_min7 AS crc_growth_7d,
               coalesce(temp > 50 AND temp < 80, false) AS temp_over_50,
               coalesce(temp > med_temp + 5 AND temp < 80, false) AS temp_over_peers_5,
               coalesce(r193 > 480000, false) AS load_cycles_80pct,
               r197_198 > 0 OR coalesce(r187, 0) > 0 AS policy_high,
               r197_198 > 0 OR coalesce(r187, 0) > 0 OR r5 > r5_min7 AS policy_high_medium_media
        FROM w""")
    con.execute("CREATE OR REPLACE TEMP TABLE pspan AS SELECT min(day) AS d0, max(day) AS d1 FROM pol")


def score_rule(con, rule: str, where: str = "TRUE") -> dict:
    """Score one boolean rule column of pol on the same terms as score(): flag rate, 30-day precision,
    lift over the base rate, recall (failures flagged 1-30 days ahead) and median lead time."""
    r = con.execute(f"""
        WITH a AS (SELECT serial_number, day, fail_day, {rule} AS alarm FROM pol WHERE {where}),
        s AS (SELECT count(*) FILTER (WHERE alarm) AS alarm_days, count(*) AS days,
                     count(*) FILTER (WHERE day <= (SELECT d1 FROM pspan) - {HORIZON}) AS days_scored,
                     count(*) FILTER (WHERE day <= (SELECT d1 FROM pspan) - {HORIZON}
                                      AND fail_day - day BETWEEN 1 AND {HORIZON}) AS base_hits,
                     count(*) FILTER (WHERE alarm AND day <= (SELECT d1 FROM pspan) - {HORIZON}) AS alarm_scored,
                     count(*) FILTER (WHERE alarm AND day <= (SELECT d1 FROM pspan) - {HORIZON}
                                      AND fail_day - day BETWEEN 1 AND {HORIZON}) AS hits FROM a),
        f AS (SELECT serial_number, any_value(fail_day) AS fail_day,
                     min(day) FILTER (WHERE alarm AND day < fail_day AND day >= fail_day - {LEAD_CAP}) AS first_alarm,
                     bool_or(alarm AND fail_day - day BETWEEN 1 AND {HORIZON}) AS caught
              FROM a WHERE fail_day IS NOT NULL GROUP BY 1),
        fs AS (SELECT count(*) AS failures, count(*) FILTER (WHERE caught) AS caught,
                      median(fail_day - first_alarm) FILTER (WHERE caught) AS lead
               FROM f WHERE fail_day >= (SELECT d0 FROM pspan) + {HORIZON})
        SELECT s.alarm_days::DOUBLE / s.days, s.hits::DOUBLE / nullif(s.alarm_scored, 0),
               s.base_hits::DOUBLE / s.days_scored, fs.caught::DOUBLE / fs.failures, fs.failures, fs.caught,
               fs.lead, s.alarm_days
        FROM s, fs""").fetchone()
    prec, base = r[1], r[2]
    return {"rule": rule, "tier": POLICY_RULES[rule][0], "description": POLICY_RULES[rule][1],
            "scope": "Seagate drives reporting 187" if "has_187" in where else "all drives",
            "flag_rate": r[0], "precision_30d": prec, "base_rate_30d": base,
            "lift": (prec / base) if prec is not None and base else None,
            "recall_30d": r[3], "failures": r[4], "caught": r[5], "median_lead_days": r[6],
            "alarm_days": r[7]}


def score_policy(con) -> pd.DataFrame:
    rows = []
    for rule in POLICY_RULES:
        where = "has_187" if rule == "reported_uncorrectable" else "TRUE"
        rows.append(score_rule(con, rule, where))
    return pd.DataFrame(rows)
