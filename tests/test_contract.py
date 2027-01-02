"""The study refuses files that break the contract with the data engineering project."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

from bbrel import contract

ROOT = Path(__file__).resolve().parents[1]
SQL = {v: k for k, v in contract.TYPES.items()}
# scripts that may name the folder: the loaders that write it, and the scoring of forecasts frozen before the contract
MAY_NAME_IT = {"ingest.py", "prep.py", "history.py", "paths.py", "score_predictions.py"}


@pytest.fixture
def export(tmp_path):
    """A small export that keeps the contract: two drives on one day, one with an unreadable sector."""
    info = {"contract_version": 1, "contract_sha256": contract.checksum(contract.FILE), "last_day": "2026-09-30", "alarm_on": 1, "left_out": [], "files": {}}
    for name, spec in json.loads(contract.FILE.read_text())["files"].items():
        value = {"date": "DATE '2026-09-30'", "serial_number": "'S' || i", "pending_sectors": "i::DOUBLE", "event": "false"}
        cols = ", ".join(f"{value.get(c, 'NULL')}::{SQL[t]} AS {c}" for c, t in spec["columns"].items())
        path = tmp_path / f"{name}.parquet"
        duckdb.sql(f"COPY (SELECT {cols} FROM range(2) r(i)) TO '{path}' (FORMAT parquet)")
        info["files"][path.name] = {"rows": 2, "bytes": path.stat().st_size, "sha256": contract.checksum(path)}
    (tmp_path / "export.json").write_text(json.dumps(info))
    return tmp_path


def edit(folder: Path, **change) -> None:
    path = folder / "export.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))


def test_files_that_keep_the_contract_are_used(export):
    assert contract.problems(export, whole=True) == []
    assert contract.require(export) == export


def test_each_way_of_breaking_it_is_found(export):
    edit(export, alarm_on=2)
    assert contract.problems(export) == ["the alarm is on for 1 drives by this study's rule and for 2 by the pipeline's"]
    edit(export, alarm_on=1)
    daily = export / "daily_counts.parquet"
    original = daily.read_bytes()
    daily.write_bytes(original[:20] + bytes([original[20] ^ 1]) + original[21:])    # same size, one bit changed
    assert contract.problems(export, whole=True) == ["daily_counts.parquet was changed after the export"]
    duckdb.sql(f"COPY (SELECT DATE '2026-09-30' AS date, 'HGST' AS manufacturer, 'M' AS model, 1::INT AS drives) TO '{daily}' (FORMAT parquet)")
    assert contract.problems(export)[:2] == ["daily_counts.parquet: drives should be bigint and is int", "daily_counts.parquet: failures should be double and is absent"]
    daily.unlink()
    assert contract.problems(export) == ["daily_counts.parquet is missing"]
    edit(export, contract_sha256="another", contract_version=2)
    assert "version 2 of the contract, and this study has version 1" in contract.problems(export)[0]
    (export / "export.json").unlink()
    with pytest.raises(contract.Broken, match="there is no export.json"):
        contract.require(export)


def test_a_maker_left_out_is_named(export, capsys):
    edit(export, left_out=[{"model": "ODD", "manufacturer": "Other", "drive_days": 2000, "failures": 3}])
    contract.require.cache_clear()
    contract.require(export)
    assert capsys.readouterr().err == "Left out, maker not known: ODD (Other), 2,000 drive days, 3 failures\n"


def test_scripts_cannot_get_around_it(export):
    """paths.DATA stops on files without a contract, and no script names the data folder itself."""
    (export / "export.json").unlink()
    env = {k: v for k, v in os.environ.items() if not k.startswith("BBREL_")} | {"PYTHONPATH": str(ROOT / "src"), "BBREL_DATA": str(export)}
    run = subprocess.run([sys.executable, "-c", "from bbrel.paths import DATA"], env=env, capture_output=True, text=True)
    assert run.returncode and "there is no export.json" in run.stderr
    named = {p.name for d in ("src/bbrel", "scripts") for p in (ROOT / d).glob("*.py") if re.search(r"""["']data/processed["'/]|environ.*BBREL_DATA""", p.read_text())}
    assert named <= MAY_NAME_IT, named - MAY_NAME_IT


def test_both_projects_hold_the_same_contract():
    theirs = ROOT.parent / "backblaze-data-engineering/src/bbde/contract.json"
    if not theirs.exists():
        pytest.skip("the data engineering project isn't beside this one")
    assert theirs.read_bytes() == contract.FILE.read_bytes()
