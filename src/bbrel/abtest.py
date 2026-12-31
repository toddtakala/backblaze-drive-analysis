"""A randomized comparison (A/B test) of two SMART alarm rules, run in shadow mode on the public data.

Nobody outside Backblaze can change what happens to a drive, so this is not a live experiment. It is every other part
of one: drives are assigned to an arm at random before the outcome data exist, each arm is scored by its own rule
only, and the metric, the looks and the stopping boundaries are fixed in advance (scripts/ab_test.py freeze). It runs
for a year, because a swap is paid for on the day of the alarm and the failure it prevents often comes months later.

    arm A   the level alarm in use: a pending or offline-uncorrectable sector, or a reported uncorrectable error
    arm B   the challenger: the rule a designed experiment on past quarters picked (scripts/alarm_doe.py)

A rule is a choice of signals. Each signal's first day is found once per drive (scripts/ab_test.py, outcomes), with and
without the requirement that it holds two days running, so any rule's first alarm is the earliest of its signals'.

The metric is cost per drive, in planned swaps. A drive is swapped on its first alarm (cost 1). A drive that fails
with no alarm on an earlier day is an unplanned failure (cost `cost_ratio`, 10 by default). A swap comes first: a
drive swapped on day a cannot fail in service on a later day. Days count from the freeze date, 1 being the first day
of the test, and a missing day is +inf.

Everything here is arithmetic on arrays, so it is tested without data (tests/test_abtest.py).
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy import stats

ARMS = ("A", "B")
GROWTH_DAYS = 7
SIGNALS = {                                               # name: the condition on one drive-day, in words
    "pending1": "pending or offline-uncorrectable sectors > 0",
    "pending8": "pending or offline-uncorrectable sectors >= 8",
    "uncorrectable": "reported uncorrectable errors > 0",
    "realloc": f"reallocated sectors above their lowest value of the previous {GROWTH_DAYS} days",
    "timeout": f"command timeouts above their lowest value of the previous {GROWTH_DAYS} days",
    "crc": f"interface CRC errors above their lowest value of the previous {GROWTH_DAYS} days",
}
# A rule: the pending-sector threshold, which other signals it listens to, and whether a signal must hold two days running.
RULE_A = {"pending_min": 1, "uncorrectable": True, "realloc": False, "timeout": False, "crc": False, "two_days": False}


def columns(rule: dict) -> list[str]:
    """The first-day columns (scripts/ab_test.py, outcomes) whose earliest value is the rule's first alarm."""
    names = [f"pending{rule['pending_min']}"] + [s for s in ("uncorrectable", "realloc", "timeout", "crc") if rule[s]]
    return [f"first_{n}_{2 if rule['two_days'] else 1}" for n in names]


def describe_rule(rule: dict) -> str:
    parts = [SIGNALS[c.split("_")[1]] for c in columns(rule)]
    return " or ".join(parts) + (", each held two days running" if rule["two_days"] else "")


def alarm_day(frame, rule: dict) -> np.ndarray:
    """Each drive's first alarm day under the rule, +inf if it never alarms."""
    days = frame[columns(rule)].to_numpy(float)
    return np.where(np.isnan(days), np.inf, days).min(axis=1)

COST_RATIO = 10.0
CLEAN_DAYS = 30          # no alarm under rule B on any of the last 30 days to the freeze date
ALPHA = 0.05
POWER = 0.80


def arm(serial: str, salt: str) -> str:
    """A or B from a hash of the salt and the serial number: anyone can reproduce it, and nobody can steer it."""
    digest = hashlib.sha256(f"{salt}:{serial}".encode()).digest()
    return ARMS[digest[0] & 1]


def assignment_hash(serials, arms) -> str:
    """One hash for the whole assignment: the serial numbers in order, each with its arm."""
    h = hashlib.sha256()
    for s, a in sorted(zip(serials, arms)):
        h.update(f"{s},{a}\n".encode())
    return h.hexdigest()


def by(day, through: float = math.inf) -> np.ndarray:
    """Did it happen, and by day `through`? A day of +inf is something that never happened."""
    day = np.asarray(day, float)
    return np.isfinite(day) & (day <= through)


def cost(alarm_day, fail_day, through: float = math.inf, cost_ratio: float = COST_RATIO) -> np.ndarray:
    """Cost per drive by day `through`: 1 for a swap on the first alarm, cost_ratio for a failure with no earlier alarm."""
    a, f = np.asarray(alarm_day, float), np.asarray(fail_day, float)
    swapped = a < f                                    # the alarm came on an earlier day than the failure, or no failure
    return np.where(swapped & by(a, through), 1.0, 0.0) + np.where(~swapped & by(f, through), cost_ratio, 0.0)


def compare(x_a, x_b) -> dict:
    """Difference in means, B minus A, with its standard error and z (unequal variances)."""
    x_a, x_b = np.asarray(x_a, float), np.asarray(x_b, float)
    se = math.sqrt(x_a.var(ddof=1) / len(x_a) + x_b.var(ddof=1) / len(x_b))
    diff = float(x_b.mean() - x_a.mean())
    z = diff / se if se > 0 else 0.0
    return {"mean_a": float(x_a.mean()), "mean_b": float(x_b.mean()), "diff": diff, "se": se, "z": z, "p": float(2 * stats.norm.sf(abs(z)))}


def paired(x_a, x_b) -> dict:
    """The same difference when both rules are scored on every drive, which a live test cannot do."""
    d = np.asarray(x_b, float) - np.asarray(x_a, float)
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    return {"diff": float(d.mean()), "se": se, "z": float(d.mean() / se) if se > 0 else 0.0}


def srm(n_a: int, n_b: int) -> float:
    """Sample ratio mismatch: p-value that a fair coin gave these arm sizes. Below 0.001, distrust the test."""
    return float(stats.chisquare([n_a, n_b]).pvalue)


# The final-look |z| for an O'Brien-Fleming design with equally spaced looks, two-sided alpha 0.05
# (Jennison and Turnbull, Group Sequential Methods, 2000, table 2.3). tests/test_abtest.py checks them by simulation.
OBF_FINAL = {1: 1.960, 2: 1.977, 3: 2.004, 4: 2.024, 5: 2.040}


def obrien_fleming(looks: int) -> list[float]:
    """|z| boundaries for `looks` equally spaced looks: strict early, close to 1.96 at the end, 5 % spent in all."""
    return [round(OBF_FINAL[looks] * math.sqrt(looks / k), 3) for k in range(1, looks + 1)]


def power(effect: float, se: float, z_crit: float = 1.96) -> float:
    """Chance a two-sided test at |z| > z_crit detects a true difference `effect`, given the test's standard error."""
    shift = abs(effect) / se
    return float(stats.norm.sf(z_crit - shift) + stats.norm.cdf(-z_crit - shift))


def detectable(se: float, z_crit: float = 1.96, want: float = POWER) -> float:
    """The smallest true difference the test detects with probability `want`."""
    return float((z_crit + stats.norm.ppf(want)) * se)


def drives_per_arm(effect: float, sd_a: float, sd_b: float, z_crit: float = 1.96, want: float = POWER) -> float:
    """Drives each arm needs for the test to detect `effect` with probability `want`."""
    return float((z_crit + stats.norm.ppf(want)) ** 2 * (sd_a ** 2 + sd_b ** 2) / effect ** 2)


def drive_years_per_arm(rate: float, reduction: float, alpha: float = ALPHA, want: float = POWER) -> float:
    """Drive-years each arm needs to detect a failure rate cut by `reduction` (0.2 = 20 % fewer failures), failures being Poisson."""
    r1, r2 = rate, rate * (1 - reduction)
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(want)) ** 2 * (r1 + r2) / (r1 - r2) ** 2)


def rejection_rates(costs: np.ndarray, flagged: np.ndarray, days: np.ndarray, looks, bounds, reps: int, seed: int) -> dict:
    """A/A tests: split the drives at random `reps` times, score both halves by the same rule, and count rejections.

    costs    drives x checkpoints: each drive's cost by each checkpoint day, the last being the end of the test
    flagged  alarm days per drive in the test; days: days each drive was observed
    looks    columns of `costs` that the pre-registered design looks at; bounds: its |z| boundary at each look

    Returns the share of splits in which each way of testing declares a difference that is not there.
    """
    rng = np.random.default_rng(seed)
    n, k = costs.shape
    c, c2 = costs.astype(np.float64), costs.astype(np.float64) ** 2
    tot, tot2, tot_flag, tot_days = c.sum(0), c2.sum(0), flagged.sum(), days.sum()
    out = {"one look at the end": 0, "a look at every checkpoint": 0, "the planned looks at 1.96": 0, "the planned looks at their boundaries": 0,
           "drive-days treated as independent": 0}
    for start in range(0, reps, 50):
        m = (rng.random((min(50, reps - start), n)) < 0.5).astype(np.float64)
        n_a = m.sum(1, keepdims=True)
        n_b = n - n_a
        s_a, q_a = m @ c, m @ c2
        s_b, q_b = tot - s_a, tot2 - q_a
        var_a = (q_a - s_a ** 2 / n_a) / (n_a - 1)
        var_b = (q_b - s_b ** 2 / n_b) / (n_b - 1)
        z = np.abs((s_b / n_b - s_a / n_a) / np.sqrt(var_a / n_a + var_b / n_b))
        out["one look at the end"] += int((z[:, -1] > 1.96).sum())
        out["a look at every checkpoint"] += int((z > 1.96).any(1).sum())
        out["the planned looks at 1.96"] += int((z[:, looks] > 1.96).any(1).sum())
        out["the planned looks at their boundaries"] += int((z[:, looks] > np.asarray(bounds)).any(1).sum())
        f_a, d_a = m @ flagged, m @ days                    # the wrong unit: alarm days over drive-days, as if each day were its own drive
        f_b, d_b = tot_flag - f_a, tot_days - d_a
        p = tot_flag / tot_days
        z_days = np.abs((f_b / d_b - f_a / d_a) / np.sqrt(p * (1 - p) * (1 / d_a + 1 / d_b)))
        out["drive-days treated as independent"] += int((z_days > 1.96).sum())
    return {name: count / reps for name, count in out.items()}
