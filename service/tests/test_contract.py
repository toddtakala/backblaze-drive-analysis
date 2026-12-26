"""The API against its contract (src/drivescore/openapi.yaml): routes, response shapes, errors, headers."""
import pytest
from fastapi.routing import APIRoute

from conftest import MODELS, SPEC, response_schema, schema_validator
from drivescore.api import create_app

SPEC_ROUTES = {(p, m.upper()) for p, ops in SPEC["paths"].items() for m in ops}
CURRENT = (MODELS / "CURRENT").read_text().strip()


def check(resp, path, method, status):
    """The response has the status, media type and body the contract declares."""
    assert resp.status_code == status, resp.text
    media, ref = response_schema(path, method, status)
    assert resp.headers["content-type"].split(";")[0] == media
    if ref:
        errors = sorted(schema_validator(ref).iter_errors(resp.json()), key=str)
        assert not errors, [e.message for e in errors]
    return resp


def test_the_app_has_exactly_the_contracts_routes(client):
    app_routes = {(r.path, m) for r in client.app.routes if isinstance(r, APIRoute) for m in r.methods}
    assert app_routes == SPEC_ROUTES


def test_the_app_serves_the_contract(client):
    assert client.get("/openapi.json").json() == SPEC


def test_score_example(client, example):
    r = check(client.post("/v1/score", json=example), "/v1/score", "post", 200)
    assert r.headers["X-Model-Version"] == CURRENT == r.json()["model_version"]
    (res,) = r.json()["results"]
    assert res["status"] == "scored" and res["serial_number"] == "ZL2ABC01"
    assert res["smart_rule"] == {"flag": True, "attributes": ["smart_5_raw", "smart_187_raw", "smart_197_raw",
                                                               "smart_198_raw"]}
    assert res["agreement"] in ("both", "rule_only")


def test_abstains_on_unseen_models_and_small_drives(client, example):
    d = example["drives"][0]
    unseen = d | {"model": "ST99999NM000X"}
    small = d | {"capacity_bytes": 2_000_000_000_000}
    r = check(client.post("/v1/score", json={"drives": [unseen, small, d]}), "/v1/score", "post", 200)
    a, b, c = r.json()["results"]
    assert (a["status"], a["reason"]) == ("abstained", "model_not_in_training_data")
    assert (b["status"], b["reason"]) == ("abstained", "capacity_below_scope")
    assert "probability" not in a and c["status"] == "scored"
    assert a["smart_rule"]["flag"]                  # the rule still reads an abstained drive's SMART values


def test_vendor_prefix_and_batch_order_do_not_change_a_score(client, example):
    d = example["drives"][0]
    other = d | {"serial_number": "X", "readings": d["readings"][-1:]}
    one = client.post("/v1/score", json={"drives": [d]}).json()["results"][0]
    pair = client.post("/v1/score", json={"drives": [other, d | {"model": "Seagate " + d["model"]}]}).json()
    # 'Seagate ' is not a prefix the pipeline strips: that drive model is unseen
    assert pair["results"][1]["status"] == "abstained"
    pair = client.post("/v1/score", json={"drives": [other, d]}).json()
    assert pair["results"][1] == one


BAD = {
    "no drives": lambda d: {"drives": []},
    "unknown field": lambda d: {"drives": [d | {"firmware": "x"}]},
    "unknown SMART attribute": lambda d: {"drives": [d | {"readings": [d["readings"][0] | {"smart_1_raw": 3}]}]},
    "negative count": lambda d: {"drives": [d | {"readings": [d["readings"][0] | {"smart_5_raw": -1}]}]},
    "temperature out of range": lambda d: {"drives": [d | {"readings": [d["readings"][0] | {"smart_194_raw": 300}]}]},
    "readings out of order": lambda d: {"drives": [d | {"readings": d["readings"][::-1]}]},
    "same day twice": lambda d: {"drives": [d | {"readings": [d["readings"][1], d["readings"][1]]}]},
    "reading too early": lambda d: {"drives": [d | {"readings": [d["readings"][0] | {"date": "2026-09-22"},
                                                                 d["readings"][1]]}]},
    "nine readings": lambda d: {"drives": [d | {"readings": [d["readings"][1] | {"date": f"2026-09-{i:02d}"}
                                                             for i in range(22, 31)]}]},
    "no readings": lambda d: {"drives": [d | {"readings": []}]},
    "no model": lambda d: {"drives": [{k: v for k, v in d.items() if k != "model"}]},
    "1001 drives": lambda d: {"drives": [d] * 1001},
    "bad date": lambda d: {"drives": [d | {"readings": [d["readings"][0] | {"date": "2026-13-01"}]}]},
}


@pytest.mark.parametrize("case", BAD)
def test_invalid_requests_get_422_problem_details(client, example, case):
    r = check(client.post("/v1/score", json=BAD[case](example["drives"][0])), "/v1/score", "post", 422)
    assert r.json()["errors"]


def test_a_body_over_the_limit_gets_413(client):
    r = client.post("/v1/score", content=b"{" + b" " * (5 * 1024 * 1024) + b"}",
                    headers={"content-type": "application/json"})
    check(r, "/v1/score", "post", 413)


def test_the_rate_limit_gets_429_with_retry_after(example):
    limited = __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(create_app(MODELS, rate_per_minute=2))
    for _ in range(2):
        assert limited.post("/v1/score", json=example).status_code == 200
    r = check(limited.post("/v1/score", json=example), "/v1/score", "post", 429)
    assert int(r.headers["Retry-After"]) > 0
    assert limited.get("/healthz").status_code == 200       # health checks are not limited


def test_model_card(client):
    card = check(client.get("/v1/model"), "/v1/model", "get", 200).json()
    assert card["version"] == CURRENT


def test_promotions_start_empty(client):
    assert check(client.get("/v1/model/promotions"), "/v1/model/promotions", "get", 200).json() == {"decisions": []}


def test_batch_routes_say_there_is_no_batch_yet(client):
    check(client.get("/v1/drives/ZL2ABC01"), "/v1/drives/{serial_number}", "get", 503)
    check(client.get("/v1/fleet/alarms"), "/v1/fleet/alarms", "get", 503)
    check(client.get("/v1/fleet/alarms?source=nonsense"), "/v1/fleet/alarms", "get", 422)


def test_health_and_metrics(client, example):
    h = check(client.get("/healthz"), "/healthz", "get", 200).json()
    assert h == {"status": "ok", "model_version": CURRENT, "batch_date": None}
    client.post("/v1/score", json=example)
    text = check(client.get("/metrics"), "/metrics", "get", 200).text
    assert 'drivescore_drives_total{status="scored"}' in text
    assert 'drivescore_request_seconds_bucket{le="0.1",route="/v1/score"}' in text


def test_a_model_file_that_does_not_match_its_card_is_refused(tmp_path):
    d = tmp_path / CURRENT
    d.mkdir()
    (tmp_path / "CURRENT").write_text(CURRENT)
    (d / "card.json").write_text((MODELS / CURRENT / "card.json").read_text())
    (d / "model.json").write_text((MODELS / CURRENT / "model.json").read_text().replace('"intercept": ', '"intercept": 1+'))
    with pytest.raises(ValueError, match="SHA-256"):
        create_app(tmp_path)
