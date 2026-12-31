"""How well a risk score orders drives by when they fail, when some are still running at the end (censored)."""
from __future__ import annotations

import numpy as np


def concordance(time, event, risk, chunk: int = 200) -> float:
    """Harrell's C: over every pair where one drive is known to fail before the other, the share in which the one that
    failed first had the higher risk score (a tied score counts half). 0.5 is a coin flip, 1 a perfect ordering.

    A pair is usable when the earlier time is a failure: the other drive then failed later, or was still running later."""
    time, event, risk = np.asarray(time, float), np.asarray(event, bool), np.asarray(risk, float)
    first = np.flatnonzero(event)
    right = pairs = 0.0
    for start in range(0, len(first), chunk):
        i = first[start:start + chunk]
        later = time[None, :] > time[i, None]
        higher = risk[i, None] > risk[None, :]
        tied = risk[i, None] == risk[None, :]
        right += float((later & higher).sum() + 0.5 * (later & tied).sum())
        pairs += float(later.sum())
    return right / pairs


def known_by(time, event, day: float) -> tuple[np.ndarray, np.ndarray]:
    """(rows whose outcome by `day` is known, whether each of those failed by then). A drive that left earlier without
    failing is not known either way."""
    time, event = np.asarray(time, float), np.asarray(event, bool)
    known = (event & (time <= day)) | (time >= day)
    return known, (event & (time <= day))[known]
