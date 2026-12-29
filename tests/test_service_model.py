"""The service's JSON model: same fit and scores as the study's pipeline, fixed columns, reproducible."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bbrel import predict, service_model as sm
from bbrel.ingest import SMART_RAW


def frame(n=4000, seed=0, gaps=True):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.poisson(2, n).astype(float) * rng.integers(0, 2, n) for c in sm.BASE})
    df["power_on_hours"] = rng.uniform(0, 60000, n)
    df["temperature_c"] = rng.normal(32, 4, n)
    df["capacity_tb"] = rng.choice([8.0, 12.0, 16.0], n)
    if gaps:
        for c in ("reported_uncorrectable", "command_timeout", "d7_reported_uncorrectable"):
            df.loc[rng.random(n) < 0.3, c] = np.nan
    df["manufacturer"] = rng.choice(predict.MFRS + ["Other"], n)
    risk = 0.4 * np.log1p(df.reallocated_sectors) + 0.6 * np.log1p(df.pending_sectors.fillna(0)) - 4
    df["label"] = rng.random(n) < 1 / (1 + np.exp(-risk))
    df["weight"] = np.where(df.label, 1.0, 100.0)
    df["date"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 90, n), "D")
    df["serial_number"] = [f"S{i % 900}" for i in range(n)]
    df["model"] = "ST16000NM001G"
    df["fail_date"] = pd.NaT
    return df.sort_values(["date", "serial_number"]).reset_index(drop=True)


def test_scores_match_the_study_pipeline():
    tr, te = frame(seed=1), frame(seed=2)
    m = sm.fit(tr)
    assert np.max(np.abs(sm.score(m, te) - predict._logit_scores(tr, te))) < 1e-12


def test_columns_are_fixed_by_the_model_not_the_request():
    m = sm.fit(frame(seed=1))
    te = frame(seed=2)
    one = te.iloc[[0]].copy()
    one[sm.BASE] = one[sm.BASE].fillna(0.0)               # a request with no gaps at all
    assert sm.linear_matrix(one, m["missing_flags"]).shape[1] == len(m["columns"]) == len(m["coef"])
    gappy = te.copy()
    gappy.loc[1:, "command_timeout"] = np.nan            # the same row inside a frame that has gaps
    gappy.iloc[0] = one.iloc[0]
    assert sm.score(m, one)[0] == pytest.approx(sm.score(m, gappy)[0], rel=1e-12)   # equal up to rounding


def test_other_manufacturer_is_the_all_zero_one_hot():
    m = sm.fit(frame(seed=1))
    row = frame(seed=2).iloc[[0]].assign(manufacturer="Other")
    assert sm.linear_matrix(row, m["missing_flags"])[0, -3:].tolist() == [0.0, 0.0, 0.0]


def test_fit_is_reproducible_and_json_round_trips():
    tr = frame(seed=3)
    a, b = sm.dumps(sm.fit(tr)), sm.dumps(sm.fit(tr))
    assert a == b
    m = json.loads(a)
    assert np.array_equal(sm.score(m, tr), sm.score(sm.fit(tr), tr))


def test_data_hash_sees_one_changed_value():
    tr = frame(seed=4)
    changed = tr.copy()
    changed.loc[5, "pending_sectors"] = 99.0
    assert sm.data_hash(tr) == sm.data_hash(tr.copy()) != sm.data_hash(changed)


def test_threshold_comes_from_training_negatives():
    tr = frame(seed=5)
    m = sm.fit(tr)
    recent = (tr.date > tr.date.max() - pd.Timedelta(sm.THRESHOLD_DAYS, "D")) & ~tr.label
    s = sm.score(m, tr[recent])
    w = tr.weight[recent].to_numpy()
    share = w[s >= m["alarm"]["threshold"]].sum() / w.sum()
    assert share == pytest.approx(1 - sm.ALARM_QUANTILE, abs=0.01)


SPEC = Path(__file__).parents[1] / "src/drivescore/openapi.yaml"


def test_contract_readings_are_the_models_smart_inputs():
    spec = yaml.safe_load(SPEC.read_text())
    props = set(spec["components"]["schemas"]["SmartReading"]["properties"]) - {"date"}
    wanted = {f"smart_{k}_raw" for k, name in SMART_RAW.items() if name in predict.SMART}
    assert props == wanted
    rule = spec["components"]["schemas"]["SmartRule"]["properties"]["attributes"]["items"]["enum"]
    assert set(rule) == {f"smart_{k}_raw" for k, name in SMART_RAW.items() if name in predict.CRITICAL}


def test_contract_example_is_valid_for_the_reading_rules():
    spec = yaml.safe_load(SPEC.read_text())
    ex = spec["paths"]["/v1/score"]["post"]["requestBody"]["content"]["application/json"]["example"]
    for d in ex["drives"]:
        days = pd.to_datetime([r["date"] for r in d["readings"]])
        assert days.is_monotonic_increasing and days.is_unique
        assert (days[-1] - days[0]).days <= 7 and len(days) <= 8
