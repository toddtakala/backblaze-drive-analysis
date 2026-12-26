"""Live forecasts: baselines, the comparison with the forecast, scoring against frozen files, the scoreboard."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bbrel import live, specs
from bbrel.forecast import Y, day

ROOT = Path(__file__).parents[1]
T0 = day("2026-09-30")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def drives(rows):
    """rows: (model, first_day, last_day, event)."""
    d = pd.DataFrame(rows, columns=["model", "first_day", "last_day", "event"])
    d["entry_age_d"] = 0.0
    d["exit_age_d"] = (d.last_day - d.first_day + 1).astype(float)
    d["age_ok"] = True
    return d


def test_window_rates_count_exposure_inside_the_window_only():
    d = drives([("A", T0 - 1000, T0, False),          # 91 days in the quarter window
                ("A", T0 - 45, T0 - 10, True),        # 36 days, and a failure
                ("A", T0 - 500, T0 - 200, True),      # failed before the window
                ("A", T0 + 1, T0 + 50, True)])        # after the freeze: not seen
    r = live.window_rates(d, T0, 91).loc["A"]
    assert r.failures == 1
    assert r.years == pytest.approx((91 + 36) / Y)
    assert r.rate == pytest.approx(1 / ((91 + 36) / Y))


def test_baselines_cover_the_forecasts_population():
    d = drives([("ST12000NM0008", T0 - 400, T0 + 100, False),   # in service on T0
                ("ST12000NM0008", T0 - 400, T0 + 30, True),     # in service on T0, fails later
                ("ST12000NM0008", T0 - 300, T0 - 20, True),     # failed before T0
                ("ST12000NM0008", T0 - 400, T0, True),          # failed on T0: not in service after it
                ("NEW1", T0 + 5, T0 + 90, False)])              # arrives after T0
    b = live.baselines(d, "2026-09-30", "2026-12-31").set_index("model")
    assert list(b.index) == ["ST12000NM0008"] and b.loc["ST12000NM0008", "drives"] == 2
    years = (day("2026-12-31") - T0) / Y
    rate = live.window_rates(d, T0, 365).loc["ST12000NM0008", "rate"]
    assert b.loc["ST12000NM0008", "last_year"] == pytest.approx(2 * years * rate)
    afr = specs.datasheet_afr("ST12000NM0008") / 100
    assert b.loc["ST12000NM0008", "datasheet"] == pytest.approx(2 * years * -np.log1p(-afr))


def test_datasheet_baseline_only_for_models_with_a_datasheet():
    d = drives([("ST12000NM0008", T0 - 400, T0, False), ("NOSHEET", T0 - 400, T0, False)])
    b = live.baselines(d, "2026-09-30", "2026-12-31").set_index("model")
    assert np.isnan(b.loc["NOSHEET", "datasheet"]) and b.loc["ST12000NM0008", "datasheet"] > 0


def test_compare_skill_sign_and_wape():
    t = pd.DataFrame({"model": ["A", "B"], "actual": [10, 20], "expected": [12, 18],
                      **{f"{n}{s}": v for n in live.BASELINES for s, v in
                         (("", [20, 10]), ("_lo", [5, 5]), ("_hi", [30, 15]))}})
    c = live.compare(t)["last_quarter"]
    assert c["forecast_wape"] == pytest.approx(4 / 30) and c["baseline_wape"] == pytest.approx(20 / 30)
    assert c["skill"] == pytest.approx(1 - 4 / 20) and c["skill"] > 0
    assert c["baseline_model_coverage"] == 0.5


@pytest.fixture
def frozen_dir(tmp_path):
    for f in ROOT.glob("predictions/frozen_2026-09-30*"):
        shutil.copy(f, tmp_path)
    return tmp_path


def test_scoring_against_the_frozen_baselines(frozen_dir):
    sp = script("score_predictions")
    fz = json.loads((frozen_dir / "frozen_2026-09-30_full_history.json").read_text())
    hz = fz["predictions"]["failure_forecast"]["horizons"][0]
    actual = pd.Series({m["model"]: round(m["expected"]) for m in hz["models"]})
    r = sp.score_baselines(str(frozen_dir / "frozen_2026-09-30_full_history.json"), hz, actual)
    assert set(live.BASELINES) <= set(r)
    assert r["last_quarter"]["models"] == len(hz["models"])
    assert r["last_quarter"]["skill"] > 0.9            # a forecast that is right to rounding beats everything
    assert sp.score_baselines(str(frozen_dir / "frozen_2026-09-30.json"), hz, actual) == {
        "skipped": "no frozen baselines for this forecast"}


def test_a_changed_baselines_file_is_refused(frozen_dir):
    sp = script("score_predictions")
    p = frozen_dir / "frozen_2026-09-30_baselines.json"
    p.write_text(p.read_text().replace('"last_quarter"', '"last_quarter" ', 1))
    fz = json.loads((frozen_dir / "frozen_2026-09-30_full_history.json").read_text())
    with pytest.raises(SystemExit, match="sha256"):
        sp.score_baselines(str(frozen_dir / "frozen_2026-09-30_full_history.json"),
                           fz["predictions"]["failure_forecast"]["horizons"][0], pd.Series(dtype=int))


def test_scoreboard_shows_pending_then_a_miss(frozen_dir):
    sb = script("scoreboard")
    text = sb.main(frozen_dir)
    assert text.count("pending") == 8
    score = {"frozen": "predictions/frozen_2026-09-30_full_history.json", "scored_through": "2026-12-31",
             "rehearsal": False,
             "failure_forecast": {"actual": 1100, "actual_over_expected": 1100 / 1385.3, "inside_pi": False},
             "baselines": {"last_quarter": {"skill": -0.3}, "last_year": {"skill": 0.1}}}
    (frozen_dir / "score_through_2026-12-31.json").write_text(json.dumps(score))
    (frozen_dir / "score_through_2026-09-30.json").write_text(json.dumps(score | {"rehearsal": True}))
    text = sb.main(frozen_dir)
    assert text.count("pending") == 7
    row = next(x for x in text.splitlines() if x.startswith("| 2026-12-31 | 1,385"))
    assert "1,100 (0.79×) | **no** | **no** (-0.30) | yes (+0.10) | scored" in row
