"""Where the study reads its data and writes its reports. The defaults are the published study's folders.

    BBREL_DATA=data/processed_2026-12-31 BBREL_REPORTS=reports_2026-12-31 python scripts/run_all.py

sends a run on other data to its own folders, so the published reports stay as they are (docs/live-forecasts.md:
a new freeze needs a full run on data through the new freeze date). Figures go to BBREL_FIG_DIR if it is set,
else to <reports>/figures.

DATA is checked when a script first asks for it: its files must keep the contract with the data engineering project (bbrel.contract).
BBREL_BEFORE_CONTRACT=1 skips that, for the files the published study and its frozen forecasts were made from.
"""
from __future__ import annotations

import os
from pathlib import Path

REPORTS = Path(os.environ.get("BBREL_REPORTS", "reports"))
TABLES = REPORTS / "tables"
METRICS = REPORTS / "metrics.json"
FIGURES = Path(os.environ.get("BBREL_FIG_DIR", REPORTS / "figures"))


def __getattr__(name: str):
    if name != "DATA":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    folder = Path(os.environ.get("BBREL_DATA", "data/processed"))
    if os.environ.get("BBREL_BEFORE_CONTRACT") == "1" or not folder.exists():
        return folder
    from .contract import require
    return require(folder)
