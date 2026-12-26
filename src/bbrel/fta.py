"""Fault tree analysis: minimal cut sets and top-event frequency for a tree of repairable basic events.

A tree is a nested structure: a basic event's name (str), or ("or", [children]), ("and", [children]),
("koon", k, [children]) for "at least k of these". `cut_sets` returns the minimal cut sets (MOCUS: expand gates top
down, then drop every set that contains another).

Each basic event has an unavailability q (the chance it is in its failed state at a random time) and an occurrence
rate w (how often it enters that state, per year). For rare events:

* top-event probability  ~ sum over cut sets of prod q        (`top_probability`, with the min-cut upper bound)
* top-event frequency    ~ sum over cut sets of prod q x sum_i w_i / q_i   (`top_frequency`): the set occurs when
  its last member arrives while the others are already down.

`fussell_vesely` is the share of the top-event frequency from cut sets that contain an event.

Common cause: `mix_environments` averages a frequency over a shared rate multiplier (a gamma batch frailty) and a
share of the year at a raised rate (a cluster), which is how the measured correlation enters. `implied_beta`
converts the excess over independence into the beta factor of the classic model, in which a fraction beta of each
component's failure rate takes down the whole group at once.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import special


def cut_sets(node) -> list[frozenset]:
    """Minimal cut sets of a tree."""
    return _minimal(_expand(node))


def _expand(node) -> set:
    if isinstance(node, str):
        return {frozenset([node])}
    kind = node[0]
    if kind == "or":
        out = set()
        for c in node[1]:
            out |= _expand(c)
        return out
    if kind == "and":
        out = {frozenset()}
        for c in node[1]:
            out = {a | b for a in out for b in _expand(c)}
        return out
    if kind == "koon":
        _, k, children = node
        out = set()
        for combo in combinations(children, k):
            out |= _expand(("and", list(combo)))
        return out
    raise ValueError(f"unknown gate {kind!r}")


def _minimal(sets: set) -> list[frozenset]:
    by_size: dict[int, list[frozenset]] = {}
    for s in sets:
        by_size.setdefault(len(s), []).append(s)
    kept: list[frozenset] = []
    for size in sorted(by_size):
        smaller = [k for k in kept if len(k) < size]
        kept.extend(s for s in by_size[size] if not any(k <= s for k in smaller))
    return kept


def cut_probability(cuts, q: dict) -> np.ndarray:
    return np.array([np.prod([q[e] for e in c]) for c in cuts])


def cut_frequency(cuts, q: dict, w: dict) -> np.ndarray:
    """Occurrence rate of each cut set: prod q x sum_i w_i / q_i."""
    return np.array([np.prod([q[e] for e in c]) * sum(w[e] / q[e] for e in c) for c in cuts])


def top_probability(cuts, q: dict) -> tuple[float, float]:
    """(rare-event sum, min-cut upper bound 1 - prod(1 - P(cut)))."""
    p = cut_probability(cuts, q)
    return float(p.sum()), float(-np.expm1(np.log1p(-p).sum()))


def top_frequency(cuts, q: dict, w: dict) -> float:
    return float(cut_frequency(cuts, q, w).sum())


def fussell_vesely(cuts, q: dict, w: dict) -> dict:
    """Share of the top-event frequency from cut sets containing each basic event."""
    f = cut_frequency(cuts, q, w)
    out: dict = {}
    for c, fi in zip(cuts, f):
        for e in c:
            out[e] = out.get(e, 0.0) + fi
    return {e: v / f.sum() for e, v in out.items()}


def mix_environments(freq, tau2: float, cluster_rr: float = 1.0, cluster_weeks: float = 0.0, nodes: int = 40) -> float:
    """Average freq(rate multiplier) over a shared gamma frailty (mean 1, variance tau2) and a cluster that
    multiplies the rate by cluster_rr for cluster_weeks of the year."""
    share = cluster_weeks * 7 / 365.25

    def year(z: float) -> float:
        return (1 - share) * freq(z) + (share * freq(z * cluster_rr) if share > 0 else 0.0)

    if tau2 <= 0:
        return float(year(1.0))
    a = 1 / tau2
    x, wt = special.roots_genlaguerre(nodes, a - 1)
    return float((wt * np.array([year(xi / a) for xi in x])).sum() / special.gamma(a))


def implied_beta(freq_with_common_cause: float, freq_independent: float, component_rate: float) -> float:
    """Beta factor that would add the same top-event frequency: in the beta-factor model a common-cause event
    arrives at beta x the component rate and fails the whole group."""
    return (freq_with_common_cause - freq_independent) / component_rate
