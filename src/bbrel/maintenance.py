"""Replacement-interval policy from a fitted Weibull.

Two criteria, because "when should we replace a drive?" has two defensible answers:

1. Economic age-replacement (Barlow & Proschan): replace preventively at age T at cost
   Cp, or on failure at cost Cf > Cp. Long-run cost per unit time is

        C(T) = [Cp * R(T) + Cf * (1 - R(T))] / integral_0^T R(t) dt

   A finite optimum T* exists only when beta > 1 (wear-out) and Cf/Cp is large enough.
   With beta <= 1, preventive replacement can't beat run-to-failure.

2. Risk-based: replace when the instantaneous hazard (an AFR-equivalent) crosses a
   target h*:  t* = eta * (h* eta / beta)^(1 / (beta - 1)),  for beta > 1.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, optimize

from .weibull import WeibullFit


def cost_rate(fit: WeibullFit, T: float, cp: float, cf: float) -> float:
    num = cp * fit.reliability(T) + cf * (1 - fit.reliability(T))
    den, _ = integrate.quad(lambda t: fit.reliability(t), 0, T, limit=200)
    return float(num / den)


def optimal_age_replacement(fit: WeibullFit, cost_ratio: float, t_max: float = 25.0) -> dict:
    """Optimal preventive-replacement age (years) for Cf/Cp = cost_ratio (Cp normalized to 1)."""
    cp, cf = 1.0, float(cost_ratio)
    run_to_failure = cf / fit.mttf()  # cost rate with no preventive replacement
    if fit.beta <= 1:
        return {"cost_ratio": cost_ratio, "t_star_y": np.inf, "savings_pct": 0.0,
                "note": "beta <= 1: run to failure is optimal"}
    res = optimize.minimize_scalar(lambda T: cost_rate(fit, T, cp, cf),
                                   bounds=(0.05, t_max), method="bounded")
    savings = 100 * (1 - res.fun / run_to_failure)
    at_bound = res.x > 0.98 * t_max
    return {"cost_ratio": cost_ratio, "t_star_y": float(np.inf if at_bound else res.x),
            "savings_pct": float(0 if at_bound else savings),
            "note": "no finite optimum within horizon" if at_bound else "finite optimum"}


def hazard_threshold_age(fit: WeibullFit, afr_target_pct: float) -> float:
    """Age (years) at which the Weibull hazard reaches the target annual failure rate."""
    if fit.beta <= 1:
        return np.inf
    h = afr_target_pct / 100.0
    return float(fit.eta * (h * fit.eta / fit.beta) ** (1 / (fit.beta - 1)))
