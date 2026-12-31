"""A hidden Markov model of drive health: three hidden states read from the daily SMART signals.

    healthy --> degrading --> failing        (left to right: damage does not heal, though its signals can go quiet)

Each day a drive shows one of twelve symbols, built from the alarm rule's own signals: the pending-sector level
(none, 1 to 7, 8 or more), whether it has reported uncorrectable errors, and whether its reallocated sectors grew in
the last week. The model is fitted without being told which drives failed (scripts/health_hmm.py, with hmmlearn). The
states are then judged by what follows them.

Used as an alarm, the model may only use the past. `filtered` is the forward algorithm: the chance of each state on
each day given the symbols up to that day, for many drives at once. A day with no reading carries the belief forward.
"""
from __future__ import annotations

import numpy as np

STATES = ("healthy", "degrading", "failing")
MISSING = 255
PENDING_LEVELS = ("none", "1 to 7", "8 or more")


def symbol(pending, uncorrectable, grew) -> np.ndarray:
    """One of 12 symbols a day: pending level x reported uncorrectable errors x reallocated sectors grew this week."""
    pending = np.asarray(pending)
    level = (pending > 0).astype(int) + (pending >= 8).astype(int)
    return (level * 4 + (np.asarray(uncorrectable) > 0).astype(int) * 2 + np.asarray(grew).astype(int)).astype(np.uint8)


def describe_symbol(code: int) -> str:
    level, rest = divmod(int(code), 4)
    parts = ([f"pending {PENDING_LEVELS[level]}"] if level else []) + (["uncorrectable errors"] if rest & 2 else []) + (["reallocated sectors grew"] if rest & 1 else [])
    return ", ".join(parts) or "no signal"


def left_to_right(states: int, stay: float = 0.98) -> np.ndarray:
    """A starting transition matrix that can only stay or move one state on; fitting keeps its zeros."""
    t = np.zeros((states, states))
    for i in range(states):
        t[i, i] = stay if i < states - 1 else 1.0
        if i < states - 1:
            t[i, i + 1] = 1 - stay
    return t


def filtered(symbols: np.ndarray, start: np.ndarray, trans: np.ndarray, emit: np.ndarray) -> np.ndarray:
    """P(state on day t | symbols up to day t), for a drives x days matrix of symbols. Returns drives x days x states."""
    symbols = np.asarray(symbols)
    n, days = symbols.shape
    out = np.empty((n, days, len(start)), dtype=np.float32)
    belief = np.tile(np.asarray(start, float), (n, 1))
    for t in range(days):
        if t:
            belief = belief @ trans
        s = symbols[:, t]
        seen = s != MISSING
        if seen.any():
            belief[seen] *= emit[:, s[seen]].T
            belief[seen] /= belief[seen].sum(axis=1, keepdims=True)
        out[:, t] = belief
    return out


def first_day_above(prob: np.ndarray, threshold: float) -> np.ndarray:
    """The first day (1-based) a drives x days matrix of probabilities reaches the threshold, +inf if never."""
    hit = prob >= threshold
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1.0, np.inf)


def sojourn_days(trans: np.ndarray) -> np.ndarray:
    """Mean days spent in each state before leaving it; inf for a state that is never left."""
    stay = np.diag(trans)
    return np.where(stay < 1, 1 / np.maximum(1 - stay, 1e-300), np.inf)
