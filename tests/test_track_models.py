"""The release rule makes the decisions the rehearsal made, and MLflow's records follow it."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
DECISIONS = [json.loads(p.read_text()) for p in sorted((ROOT / "tests/data/decisions").glob("*.json"))]


def test_two_past_quarters_match_the_rehearsal():
    """Models trained again from their dates, scored through the service's JSON files, against monitoring_rehearsal.py's own fits."""
    q = pd.read_csv(ROOT / "reports/tables/monitoring_quarters.csv").set_index("quarter")
    assert len(DECISIONS) == 2
    for d in DECISIONS:
        r = q.loc[d["quarter"]]
        assert d["current"]["pr_auc"] == pytest.approx(r.gated, rel=1e-6) and d["candidate"]["pr_auc"] == pytest.approx(r.always, rel=1e-6)
        assert d["release"] == r.released


def test_release_rule_and_unseen_quarter():
    cm = pytest.importorskip("compare_models")
    assert cm.release(0.100, 0.1051) and not cm.release(0.100, 0.1049)
    card = {"training": {"as_of": "2026-06-30"}}
    assert cm.seen(card, pd.Timestamp("2026-04-01")) and not cm.seen(card, pd.Timestamp("2026-07-01"))


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    pytest.importorskip("mlflow", reason="MLflow has an environment of its own")
    import track_models as tm
    monkeypatch.setattr(tm, "STORE", tmp_path / "mlflow")
    return tm, tm.connect()


def other_model(tmp_path, name):
    """The published model under another name, which makes it another file."""
    folder = tmp_path / name
    folder.mkdir()
    src = ROOT / "models" / (ROOT / "models/CURRENT").read_text().strip()
    text = (src / "model.json").read_text().replace(src.name, name)
    card = json.loads((src / "card.json").read_text()) | {"version": name, "model_sha256": hashlib.sha256(text.encode()).hexdigest()}
    (folder / "model.json").write_text(text)
    (folder / "card.json").write_text(json.dumps(card))
    return folder, card["model_sha256"]


def test_current_moves_only_when_the_rule_is_met(tracker, tmp_path):
    tm, client = tracker
    now = ROOT / "models" / (ROOT / "models/CURRENT").read_text().strip()
    before = {p: p.read_bytes() for p in now.iterdir()}
    first = tm.set_current(client, now)
    assert tm.set_current(client, now).version == first.version          # the same file is registered once
    folder, sha = other_model(tmp_path, "lr7d-2099-01-01")
    with pytest.raises(SystemExit):
        tm.set_current(client, folder)                                   # no way around the comparison
    d = copy.deepcopy(DECISIONS[1])
    with pytest.raises(SystemExit):
        tm.decide(client, folder, d)                                     # a decision about other files
    d["current"]["model_sha256"], d["candidate"]["model_sha256"] = first.tags["model_sha256"], sha
    assert not tm.decide(client, folder, d)
    assert tm.alias(client, "current").version == first.version and tm.alias(client, "candidate").tags["version"] == folder.name
    d["release"] = True
    assert tm.decide(client, folder, d)
    assert tm.alias(client, "current").tags["version"] == folder.name and tm.alias(client, "candidate") is None
    assert before == {p: p.read_bytes() for p in now.iterdir()}          # the published files are only read


def test_the_registered_model_scores_like_the_service(tracker):
    tm, client = tracker
    import mlflow
    from drivescore.scoring import Model
    now = ROOT / "models" / (ROOT / "models/CURRENT").read_text().strip()
    v = tm.set_current(client, now)
    drive = {"model": "ST16000NM001G", "capacity_bytes": 16000900661248,
             "readings": [{"date": "2026-09-30", "smart_5_raw": 8, "smart_9_raw": 30000, "smart_12_raw": 10, "smart_187_raw": 1, "smart_188_raw": 0,
                           "smart_193_raw": 5000, "smart_194_raw": 31, "smart_197_raw": 16, "smart_198_raw": 16, "smart_199_raw": 0}]}
    got = mlflow.pyfunc.load_model(f"models:/{tm.NAME}/{v.version}").predict(pd.DataFrame({"drive": [drive]}))
    want = Model.load(now).score([drive])
    assert got == want and want[0].get("status") != "abstained"
