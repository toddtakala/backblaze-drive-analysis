import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


def test_horizons_are_the_next_four_quarter_ends():
    import freeze_predictions as f
    assert f.horizons("2026-09-30") == f.HORIZONS
    assert f.horizons("2026-12-31") == ("2027-03-31", "2027-06-30", "2027-09-30", "2027-12-31")


def _paths(env: dict) -> list[str]:
    code = "from bbrel import paths, plots; print(paths.DATA, paths.TABLES, paths.METRICS, plots.FIG_DIR)"
    e = {k: v for k, v in os.environ.items() if not k.startswith("BBREL_")} | {"PYTHONPATH": "src"} | env
    return subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, check=True,
                          cwd=Path(__file__).parents[1]).stdout.split()


def test_default_paths_are_the_published_study():
    assert _paths({"BBREL_BEFORE_CONTRACT": "1"}) == ["data/processed", "reports/tables", "reports/metrics.json", "reports/figures"]


def test_a_run_can_go_to_its_own_folders():
    assert _paths({"BBREL_DATA": "d", "BBREL_REPORTS": "r"}) == ["d", "r/tables", "r/metrics.json", "r/figures"]
    assert _paths({"BBREL_DATA": "d", "BBREL_REPORTS": "r", "BBREL_FIG_DIR": "f"})[-1] == "f"
