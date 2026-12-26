"""Tests for the GLFP fit, the redundancy model, the batch tests, the datasheet table and the
alert-policy scorer."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from bbrel import alarms, cohorts, glfp, redundancy, specs


# ------------------------------------------------------------------------------- GLFP
def simulate_glfp(p, t50_1, b1, t20_2, b2, n, rng, entry_max=2.0, window=2.0):
    eta1 = t50_1 / np.log(2) ** (1 / b1)
    eta2 = t20_2 / (-np.log(0.8)) ** (1 / b2)
    e_out, x_out, d_out = [], [], []
    while len(e_out) < n:
        t1 = np.where(rng.random(n) < p, eta1 * rng.weibull(b1, n), np.inf)
        t2 = eta2 * rng.weibull(b2, n)
        life = np.minimum(t1, t2)
        entry = rng.uniform(0, entry_max, n) * (rng.random(n) < 0.5)   # half enter new, half later
        alive = life > entry
        e, l = entry[alive], life[alive]
        end = e + window
        e_out += list(e); x_out += list(np.minimum(l, end)); d_out += list(l <= end)
    return np.array(e_out[:n]), np.array(x_out[:n]), np.array(d_out[:n])


def test_glfp_recovers_defective_fraction():
    rng = np.random.default_rng(3)
    e, x, d = simulate_glfp(p=0.04, t50_1=0.2, b1=1.0, t20_2=3.0, b2=4.0, n=60_000, rng=rng, window=3.0)
    s = glfp.fit_glfp(e, x, d).summary()
    assert s["p_defective"] == pytest.approx(0.04, abs=0.005)
    assert s["infant_median_d"] == pytest.approx(0.2 * 365.25, rel=0.15)
    assert s["beta2"] == pytest.approx(4.0, rel=0.05)
    assert s["delta_aic"] > 10          # two modes clearly beat one Weibull


def test_glfp_no_gain_on_plain_weibull():
    rng = np.random.default_rng(4)
    e, x, d = simulate_glfp(p=0.0, t50_1=0.2, b1=1.0, t20_2=3.0, b2=2.0, n=30_000, rng=rng, window=3.0)
    assert glfp.fit_glfp(e, x, d).summary()["delta_aic"] < 4


# ------------------------------------------------------------------------- redundancy
@pytest.mark.parametrize("n,m,lam,W", [(20, 3, 0.0136, 7), (10, 2, 0.05, 14), (20, 4, 0.02, 3)])
def test_product_form_matches_transient_solution(n, m, lam, W):
    a, b = redundancy.p_loss(n, m, lam, W), redundancy.p_loss_expm(n, m, lam, W)
    assert a == pytest.approx(b, rel=0.12)


def test_frailty_inflation_matches_gamma_moment():
    # for rare losses P ~ lam^(m+1), so averaging over Z multiplies by E[Z^(m+1)] = prod(1 + j tau2)
    tau2, m = 0.2, 3
    ratio = redundancy.p_loss_frailty(20, m, 0.01, 2, tau2) / redundancy.p_loss(20, m, 0.01, 2)
    assert ratio == pytest.approx(np.prod([1 + j * tau2 for j in range(m + 1)]), rel=0.02)


def test_ure_probability():
    assert redundancy.ure_probability(12.5, 1e-14) == pytest.approx(1 - np.exp(-1), rel=1e-6)


# ---------------------------------------------------------------------------- cohorts
def _drives(rng, rr_by_cohort):
    rows = []
    for c, rr in enumerate(rr_by_cohort):
        for _ in range(400):
            e = rng.uniform(1, 4)
            rows.append({"model": "M", "datacenter": "dc", "cohort": f"M|{c}", "entry_age_d": 365.25 * e,
                         "exit_age_d": 365.25 * (e + 1), "event": rng.random() < 0.02 * rr})
    return pd.DataFrame(rows)


def test_heterogeneity_null_and_alternative():
    rng = np.random.default_rng(5)
    null = _drives(rng, [1.0] * 30)
    alt = _drives(rng, list(rng.gamma(2.0, 0.5, 30)))   # tau2 = 0.5
    h0 = cohorts.heterogeneity(null, null.cohort)
    h1 = cohorts.heterogeneity(alt, alt.cohort)
    assert h0.p_value.iloc[0] > 0.01 and h0.tau2.iloc[0] < 0.2
    assert h1.p_value.iloc[0] < 0.01 and h1.tau2.iloc[0] > 0.15


# ------------------------------------------------------------------------------ specs
def test_datasheet_afr_conversion():
    assert specs.afr_from_mtbf(2.5e6) == pytest.approx(0.35, abs=0.005)
    assert specs.afr_from_mtbf(2.0e6) == pytest.approx(0.44, abs=0.005)
    assert all(v[3] in specs.SOURCES for v in specs.DATASHEET.values())


# ------------------------------------------------------------------------ policy scorer
def test_score_rule_on_toy_fleet(tmp_path):
    rows = []
    for s, fails in (("A", True), ("B", False)):
        for t in range(60):
            rows.append({"date_i": 20000 + t, "serial_number": s, "model": "M", "capacity_bytes": 1,
                         "failure": fails and t == 59, "datacenter": "dc",
                         "reallocated_sectors": float(t // 10 if s == "A" else 0), "power_on_hours": 1.0,
                         "power_cycle_count": 0.0, "reported_uncorrectable": None, "command_timeout": None,
                         "load_cycle_count": 0.0, "temperature_c": 30.0, "pending_sectors": 0.0,
                         "offline_uncorrectable": 0.0, "udma_crc_errors": 0.0})
    dd = pd.DataFrame(rows)
    con = duckdb.connect()
    con.register("dd_df", dd)
    con.execute(f"COPY (SELECT (DATE '1970-01-01' + date_i::INTEGER) AS date, * EXCLUDE (date_i) FROM dd_df) "
                f"TO '{tmp_path}/dd.parquet' (FORMAT parquet)")
    con.execute(f"""COPY (SELECT 'A' AS serial_number, 'M' AS model, 'X' AS manufacturer, TRUE AS event,
                    DATE '1970-01-01' + 20059 AS last_date
                    UNION ALL SELECT 'B', 'M', 'X', FALSE, DATE '1970-01-01' + 20059)
                    TO '{tmp_path}/drives.parquet' (FORMAT parquet)""")
    c = alarms.connect()
    alarms.build_policy(c, tmp_path / "dd.parquet", tmp_path / "drives.parquet")
    r = alarms.score_rule(c, "realloc_growth_7d")
    assert r["failures"] == 1 and r["caught"] == 1      # A's count grows every 10 days before failure
    assert alarms.score_rule(c, "crc_growth_7d")["caught"] == 0
