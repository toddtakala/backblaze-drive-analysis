"""Training/serving skew: real Drive Stats readings, scored by the API, against what the training pipeline computed.

The fixture (scripts/make_service_fixture.py) holds, for 200 real drive-days, the raw readings for the day and
the 7 days before it, and the features and probability the training side gave that row.
"""
import math

import pytest

from conftest import CASES, MODELS
from drivescore import scoring

MODEL = scoring.Model.load(MODELS / (MODELS / "CURRENT").read_text().strip())
IDS = [f"{c['drive']['serial_number']}@{c['drive']['readings'][-1]['date']}" for c in CASES["cases"]]


def same(a, b):
    return (a is None and (b is None or math.isnan(b))) or (a is not None and a == b)


def test_fixture_is_for_the_model_in_service():
    assert CASES["model_version"] == MODEL.version


@pytest.mark.parametrize("case", CASES["cases"], ids=IDS)
def test_features_match_training(case):
    d, e = case["drive"], case["expected"]
    assert scoring.canonical_model(d["model"]) == e["model"]
    assert scoring.manufacturer(d["model"]) == e["manufacturer"]
    got = scoring.features(d, MODEL.spec["base_features"])
    wrong = {k: (got[k], v) for k, v in e["features"].items() if not same(v, got[k])}
    assert not wrong


def test_api_scores_match_training(client):
    drives = [c["drive"] for c in CASES["cases"]]
    res = client.post("/v1/score", json={"drives": drives}).json()["results"]
    worst = max(abs(r["probability"] - c["expected"]["probability"]) for r, c in zip(res, CASES["cases"]))
    assert worst < 1e-12
    assert [r["alarm"] for r in res] == [c["expected"]["alarm"] for c in CASES["cases"]]


def test_the_fixture_has_the_hard_cases():
    cases = CASES["cases"]
    assert sum(c["expected"]["label"] for c in cases) >= 50
    assert sum(any(v is None for v in c["expected"]["features"].values()) for c in cases) >= 20
    assert sum(c["drive"]["model"] != c["expected"]["model"] for c in cases) >= 5
    assert sum(len(c["drive"]["readings"]) == 1 for c in cases) + sum(len(c["drive"]["readings"]) < 8 for c in cases) > 0
