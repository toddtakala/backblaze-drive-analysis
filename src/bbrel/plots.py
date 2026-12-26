"""Shared matplotlib style. Palette = validated categorical slots (dataviz reference palette),
assigned to manufacturers in a fixed order so colors follow the entity, never its rank."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# BBREL_THEME=dark renders for a dark web page (surface #1b253a); series use the palette's
# dark-mode steps, validated against that surface. BBREL_FIG_DIR redirects the output.
THEME = os.environ.get("BBREL_THEME", "light")
from .paths import FIGURES as FIG_DIR  # noqa: E402  (BBREL_FIG_DIR, else <BBREL_REPORTS>/figures)

if THEME == "dark":
    SURFACE = "#1b253a"
    TEXT = "#eef3fa"
    TEXT_2 = "#b3c3d9"
    GRID = "#2c3a56"
    SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
    NEUTRAL = "#8394ad"
else:
    SURFACE = "#ffffff"
    TEXT = "#191919"
    TEXT_2 = "#666666"
    GRID = "#e6e6e6"
    SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    NEUTRAL = "#9c9c9c"
MFR_COLOR = {"Seagate": SERIES[0], "Toshiba": SERIES[1], "WDC": SERIES[2], "HGST": SERIES[3]}


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT_2, "text.color": TEXT,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "lines.linewidth": 2,
        "legend.frameon": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })


def save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plain_log_ticks(ax, ticks, axis: str = "x") -> None:
    """Readable log axis: explicit major ticks with plain labels, no minor labels."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())
