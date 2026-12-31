"""Two-level factorial experiments: the design, each effect with its uncertainty from blocks, and regular fractions.

The experiment in scripts/alarm_doe.py is run once in each block (a past quarter), so a block gives one estimate of
every effect, and the blocks' spread gives the effect's standard error. No model of the error is assumed beyond that.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats


def full_factorial(k: int) -> np.ndarray:
    """All 2^k runs as a matrix of -1 and +1, in standard order (the first factor changes fastest)."""
    return np.array([[1 if (run >> j) & 1 else -1 for j in range(k)] for run in range(2 ** k)])


def terms(names: list[str], order: int = 2) -> list[tuple[str, ...]]:
    """Main effects, then interactions up to `order` factors."""
    return [t for n in range(1, order + 1) for t in itertools.combinations(names, n)]


def contrast(design: np.ndarray, names: list[str], term: tuple[str, ...]) -> np.ndarray:
    """The -1/+1 column of a term: the product of its factors' columns."""
    return np.prod(design[:, [names.index(f) for f in term]], axis=1)


def effects(y: np.ndarray, design: np.ndarray, names: list[str], order: int = 2, level: float = 0.95) -> pd.DataFrame:
    """Each term's effect (mean response at +1 minus mean at -1), estimated in every block and averaged.

    y is blocks x runs. The interval is a t interval on the blocks' estimates, with blocks - 1 degrees of freedom.
    A term is active only if its interval still excludes zero after it is widened for the number of terms tested
    (Bonferroni), so that testing many terms does not manufacture effects.
    """
    y = np.asarray(y, float)
    blocks = len(y)
    rows, tested = [], terms(names, order)
    wide = stats.t.ppf(1 - (1 - level) / (2 * len(tested)), blocks - 1)
    for term in tested:
        c = contrast(design, names, term)
        per_block = y[:, c > 0].mean(axis=1) - y[:, c < 0].mean(axis=1)
        mean, se = per_block.mean(), per_block.std(ddof=1) / np.sqrt(blocks)
        half = stats.t.ppf(0.5 + level / 2, blocks - 1) * se
        rows.append({"term": " × ".join(term), "factors": len(term), "effect": mean, "se": se, "lo": mean - half, "hi": mean + half,
                     "lo_all_terms": mean - wide * se, "hi_all_terms": mean + wide * se, "t": mean / se if se > 0 else 0.0, "p": float(2 * stats.t.sf(abs(mean / se), blocks - 1)) if se > 0 else 1.0,
                     "blocks_same_sign": int((np.sign(per_block) == np.sign(mean)).sum())})
    out = pd.DataFrame(rows)
    out["active"] = (out.lo_all_terms > 0) | (out.hi_all_terms < 0)
    return out


def fraction(design: np.ndarray, names: list[str], generators: dict[str, tuple[str, ...]]) -> np.ndarray:
    """The runs of a regular fraction: those where each generated factor equals the product of its generator's factors."""
    keep = np.ones(len(design), bool)
    for factor, word in generators.items():
        keep &= design[:, names.index(factor)] == contrast(design, names, word)
    return keep


def predict(design: np.ndarray, names: list[str], table: pd.DataFrame, grand_mean: float) -> np.ndarray:
    """The response the active terms predict for every run: the grand mean plus half of each active effect, signed."""
    out = np.full(len(design), grand_mean, float)
    for row in table[table.active].itertuples():
        out += row.effect / 2 * contrast(design, names, tuple(row.term.split(" × ")))
    return out
