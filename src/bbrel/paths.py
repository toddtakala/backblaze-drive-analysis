"""Where the study reads its data and writes its reports. The defaults are the published study's folders.

    BBREL_DATA=data/processed_2026-12-31 BBREL_REPORTS=reports_2026-12-31 python scripts/run_all.py

sends a run on other data to its own folders, so the published reports stay as they are (docs/live-forecasts.md:
a new freeze needs a full run on data through the new freeze date). Figures go to BBREL_FIG_DIR if it is set,
else to <reports>/figures.
"""
from __future__ import annotations

import os
from pathlib import Path

DATA = Path(os.environ.get("BBREL_DATA", "data/processed"))
REPORTS = Path(os.environ.get("BBREL_REPORTS", "reports"))
TABLES = REPORTS / "tables"
METRICS = REPORTS / "metrics.json"
FIGURES = Path(os.environ.get("BBREL_FIG_DIR", REPORTS / "figures"))
