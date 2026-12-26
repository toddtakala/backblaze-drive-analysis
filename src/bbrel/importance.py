"""Importance measures for erasure-coded redundancy: which drive, and which lever, matters most for data loss.

A group of n drives tolerates m concurrent failures (17+3: n = 20, m = 3). Each drive alternates between up and down:
it fails at rate lambda_i and is back after a rebuild of W days, so in steady state it is down with probability
q_i = lambda_i W / (1 + lambda_i W). Drives fail independently given their rates. The group is "down" (data lost)
when m + 1 or more drives are down at once. Notation and definitions follow Dui & Wu, *Importance-Informed
Reliability Engineering* (2024), ch. 1.5 and 2.3-2.4, written for unavailabilities rather than reliabilities.

Component measures, for drive i (P_rest(j): probability that exactly j of the other drives are down):

* Birnbaum, I_B(i) = dQ/dq_i = Q(i down) - Q(i up) = P_rest(m): the chance that drive i is critical, i.e. that
  exactly m others are down, so its state decides the group's (eq. 1.10).
* Criticality, I_CR(i) = I_B(i) q_i / Q, and Fussell-Vesely, FV(i) = P(i down | group down): Birnbaum weighted by
  the drive's own unavailability. Birnbaum ignores how unreliable drive i itself is; these do not.
* Risk achievement worth RAW(i) = Q(i down) / Q and risk reduction worth RRW(i) = Q / Q(i up).
* Joint reliability importance (eq. 2.100-2.107), JRI(i, j) = d2Q / dq_i dq_j = P_rest(m - 1) - P_rest(m), with
  the rest excluding i and j. Its sign says whether one drive being down raises the importance of another; the
  ratio I_B(i | j down) / I_B(i | j up) is the factor by which every remaining drive's importance jumps while a
  group is degraded.

Loss frequency. The rate of data-loss events is w = sum_i lambda_i (1 - q_i) I_B(i): a loss happens when a working
drive fails while it is critical. For identical drives this equals the birth-death product form of redundancy.py
up to terms of order q^(m+2).

Lever importance. For a continuous parameter x of the annual loss probability P (AFR, rebuild days, batch
frailty tau^2, cluster weeks; for stripe loss also the unreadable-sector rate and drive capacity), the elasticity
e_x = d ln P / d ln x is the % change in P per 1 % change in x. Under equal relative changes in every parameter, the
differential importance measure (Borgonovo & Apostolakis, eq. 2.121) of x is DIM_x = e_x / sum e. Elasticities are
local; the realistic ranges (from the data where it has them) show how far each lever can actually move P.

Component assignment. Loss frequency is convex in the drives' rates, so for a fleet of models with different AFRs
filling each group from one model gives more expected losses than mixing models across groups (Jensen's
inequality; the component-assignment problem of ch. 2.4). With drives drawn at random from the fleet, the expected
loss frequency equals that of a group at the fleet's drive-weighted mean rate (each cut set's rates multiply
independently).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg

from . import redundancy

Y = 365.25


def down_prob(lams, rebuild_days: float) -> np.ndarray:
    """Steady-state probability that each drive is down (failed, not yet rebuilt). lams per drive-year."""
    x = np.asarray(lams, float) * rebuild_days / Y
    return x / (1 + x)


def count_dist(q) -> np.ndarray:
    """Poisson-binomial distribution of the number of drives down: P(exactly j), j = 0 .. len(q)."""
    p = np.zeros(len(q) + 1)
    p[0] = 1.0
    for qi in q:
        p[1:] = p[1:] * (1 - qi) + p[:-1] * qi
        p[0] *= 1 - qi
    return p


def _rest(q, drop) -> np.ndarray:
    keep = np.ones(len(q), bool)
    keep[list(drop)] = False
    return count_dist(np.asarray(q)[keep])


def unavailability(q, m: int) -> float:
    """Q = P(m + 1 or more drives down)."""
    return float(count_dist(q)[m + 1:].sum())


def component_measures(lams, m: int, rebuild_days: float) -> pd.DataFrame:
    """Birnbaum, criticality, Fussell-Vesely, RAW, RRW and share of loss events triggered, per drive."""
    lams = np.asarray(lams, float)
    q = down_prob(lams, rebuild_days)
    Q = unavailability(q, m)
    rows = []
    for i in range(len(q)):
        r = _rest(q, [i])
        ge_m, ge_m1 = r[m:].sum(), r[m + 1:].sum()
        rows.append({"drive": i, "afr": lams[i], "q": q[i], "birnbaum": r[m],
                     "criticality": r[m] * q[i] / Q, "fussell_vesely": q[i] * ge_m / Q,
                     "raw": ge_m / Q, "rrw": Q / ge_m1, "trigger_rate": lams[i] * (1 - q[i]) * r[m]})
    t = pd.DataFrame(rows)
    t["trigger_share"] = t.trigger_rate / t.trigger_rate.sum()
    return t


def loss_frequency(lams, m: int, rebuild_days: float) -> float:
    """Data-loss events per group-year: sum_i lambda_i (1 - q_i) I_B(i)."""
    return float(component_measures(lams, m, rebuild_days).trigger_rate.sum())


def joint_importance(lams, m: int, rebuild_days: float, i: int = 0, j: int = 1) -> dict:
    """JRI(i, j) = P_rest(m-1) - P_rest(m), and how much drive i's Birnbaum importance grows when drive j is down."""
    q = down_prob(lams, rebuild_days)
    r = _rest(q, [i, j])
    pm1 = r[m - 1] if m >= 1 else 0.0
    return {"jri": float(pm1 - r[m]), "birnbaum_j_up": float(r[m]), "birnbaum_j_down": float(pm1),
            "importance_jump": float(pm1 / r[m]) if r[m] > 0 else np.inf}


def p_loss_degraded(n: int, m: int, lam: float, rebuild_days: float, down: int) -> float:
    """Probability of data loss before a rebuild finishes, for a group that has just lost `down` drives (all
    rebuilding for W days). Transient chain on further failures among the n - down others, which are themselves
    rebuilt at rate 1/W; absorbing at m + 1 - down further failures; solved to time W."""
    need = m + 1 - down
    if need <= 0:
        return 1.0
    others, mu, W = n - down, Y / rebuild_days, rebuild_days / Y
    s = need + 1
    G = np.zeros((s, s))
    for j in range(need):
        G[j, j + 1] = (others - j) * lam
        if j > 0:
            G[j, j - 1] = j * mu
        G[j, j] = -G[j].sum()
    p0 = np.zeros(s)
    p0[0] = 1.0
    return float((p0 @ linalg.expm(G * W))[-1])


# ------------------------------------------------------------------------------- levers on one scale

def elasticity(f, x0: float, h: float = 0.05) -> float:
    """d ln f / d ln x at x0, central difference in log x."""
    return float((np.log(f(x0 * np.exp(h))) - np.log(f(x0 * np.exp(-h)))) / (2 * h))


def lever_table(metric, base: dict, ranges: dict) -> pd.DataFrame:
    """For each parameter: the metric at its base, low and high values (others at base), the factor change, and
    the elasticity at base. metric(**params) -> probability or rate. DIM = elasticity share."""
    p0 = metric(**base)
    rows = []
    for k, (lo, hi) in ranges.items():
        f = lambda x, k=k: metric(**{**base, k: x})                    # noqa: E731
        e = elasticity(f, base[k]) if base[k] > 0 else np.nan
        rows.append({"parameter": k, "base": base[k], "low": lo, "high": hi, "metric_base": p0,
                     "metric_low": f(lo), "metric_high": f(hi), "elasticity": e})
    t = pd.DataFrame(rows)
    t["factor_low"] = t.metric_low / p0
    t["factor_high"] = t.metric_high / p0
    t["dim"] = t.elasticity.abs() / t.elasticity.abs().sum()
    return t


def group_loss(layout: str, afr: float, rebuild_days: float, tau2: float, cluster_weeks: float,
               cluster_rr: float) -> float:
    """Annual probability that one group loses data (redundancy.p_loss_frailty)."""
    k, m = redundancy.LAYOUTS[layout]
    return redundancy.p_loss_frailty(k + m, m, afr, rebuild_days, tau2, cluster_rr=cluster_rr,
                                     cluster_weeks=cluster_weeks)


def stripe_loss(layout: str, afr: float, rebuild_days: float, ure_per_bit: float, drive_tb: float) -> float:
    """Stripe-loss events per group-year: the rate of reaching all-parity-consumed, times the chance of an
    unreadable sector while reading the k surviving data drives in full."""
    k, m = redundancy.LAYOUTS[layout]
    return redundancy.reach_rate(k + m, m, m, afr, rebuild_days) * redundancy.ure_probability(k * drive_tb, ure_per_bit)


# ------------------------------------------------------------------------------- component assignment

def assignment(models: pd.DataFrame, layout: str, rebuild_days: float, tau2: float) -> pd.DataFrame:
    """Expected data-loss events per year across a fleet, by how groups are filled.

    models: one row per drive model with drives and afr (per drive-year). Groups filled from one model have that
    model's rate; one batch per group adds the shared frailty tau^2. Groups mixed across models (and batches) have,
    in expectation, the fleet's drive-weighted mean rate. Rare-event loss rates, so fractional groups are fine."""
    k, m = redundancy.LAYOUTS[layout]
    n = k + m
    g = models.drives.to_numpy(float) / n
    lam = models.afr.to_numpy(float)
    lam_bar = float((models.drives * models.afr).sum() / models.drives.sum())

    def rate(l_, t2):
        # annual probability ~ rate for these magnitudes
        return redundancy.p_loss_frailty(n, m, l_, rebuild_days, t2)
    by_model_mixed = float(sum(gi * rate(li, 0.0) for gi, li in zip(g, lam)))
    by_model_batch = float(sum(gi * rate(li, tau2) for gi, li in zip(g, lam)))
    mixed = float(g.sum() * rate(lam_bar, 0.0))
    return pd.DataFrame([
        {"layout": layout, "filling": "models mixed across groups", "loss_events_per_year": mixed},
        {"layout": layout, "filling": "one model per group, batches mixed", "loss_events_per_year": by_model_mixed},
        {"layout": layout, "filling": "one model and one batch per group", "loss_events_per_year": by_model_batch},
    ]).assign(groups=float(g.sum()), fleet_mean_afr=lam_bar,
              vs_mixed=lambda d: d.loss_events_per_year / mixed)
