"""Spares provisioning: how many replacement drives to hold so that failures during a resupply lead time are covered.

Policy: a base stock S per pool of interchangeable drives. Every failure is replaced from stock and reordered at
once, and the order arrives a lead time L later, so the pool is short exactly when the failures in one lead time
exceed S. The service level is P(D_L <= S), the share of lead times with no stockout.

Demand D_L is the failure count over L weeks. Its mean comes from the failure forecast. Its spread does not follow
a Poisson law: drives fail in clusters (pods, batches, maintenance sweeps), and bad weeks follow bad weeks, so the
variance-to-mean ratio of an L-week count grows with L. `dispersion_at` measures that ratio at the lead time
itself, pooled over pools, and `stock_level` takes the quantile of a negative binomial with that ratio (Poisson
when it is 1).

Pooling: one stock that serves several drive models needs less safety stock than one per model if their demands
are independent. `dispersion_at` on the pooled counts includes whatever makes the models fail together, so the
gain is measured, not assumed.

`backtest` sets the stock from the first part of the data and counts the lead-time windows in the rest whose
demand exceeded it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def weekly_counts(con, daily_counts_path, start: str, weeks: int) -> pd.DataFrame:
    """Failures and mean drives in service per model and week, for `weeks` whole weeks from `start`."""
    return con.execute(f"""
        SELECT model, ((date - DATE '{start}')::INT // 7) AS week, sum(failures) AS failures, avg(drives) AS drives
        FROM '{daily_counts_path}' WHERE date >= DATE '{start}' GROUP BY ALL HAVING week < {weeks}""").df()


def pool_matrix(weekly: pd.DataFrame, pool_of: dict | None = None, value: str = "failures") -> pd.DataFrame:
    """Weeks x pools matrix. pool_of maps model -> pool; None keeps one pool per model; a constant map
    pools everything."""
    w = weekly.assign(pool=weekly.model if pool_of is None else weekly.model.map(pool_of))
    return w.pivot_table(index="week", columns="pool", values=value, aggfunc="sum").fillna(0.0).sort_index()


def window_sums(x: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """Overlapping sums over `weeks` consecutive weeks (one row per window)."""
    return x.rolling(weeks).sum().dropna()


def dispersion_at(failures: pd.DataFrame, exposure: pd.DataFrame, weeks: int) -> float:
    """Variance-to-mean ratio of the failure count over `weeks` weeks, pooled over the columns (pools).

    Each pool's expected count in a window is its own overall rate times its exposure in the window, so growth of
    the pool is not read as dispersion. Windows are non-overlapping blocks (at every possible offset, averaged), so
    the Pearson statistic has its usual degrees of freedom. Never below 1."""
    rate = failures.sum() / exposure.sum().replace(0, np.nan)
    out = []
    for off in range(weeks):
        idx = np.arange(off, len(failures) - weeks + 1, weeks)
        if len(idx) < 2:
            continue
        f = np.add.reduceat(failures.to_numpy()[off:off + len(idx) * weeks], np.arange(0, len(idx) * weeks, weeks))
        e = np.add.reduceat(exposure.to_numpy()[off:off + len(idx) * weeks], np.arange(0, len(idx) * weeks, weeks))
        e = e * rate.to_numpy()
        ok = e > 0
        pools = ok.any(axis=0).sum()
        dof = ok.sum() - pools
        if dof > 0:
            out.append(((f - e) ** 2 / np.where(ok, e, 1))[ok].sum() / dof)
    return float(max(np.mean(out), 1.0)) if out else 1.0


def demand_dist(mu: float, phi: float):
    """Count distribution with mean mu and variance phi * mu: negative binomial, or Poisson when phi <= 1."""
    if phi <= 1 + 1e-9:
        return stats.poisson(mu)
    return stats.nbinom(mu / (phi - 1), 1 / phi)


def stock_level(mu, phi: float, service: float) -> np.ndarray:
    """Smallest S with P(D <= S) >= service, for each mean in mu."""
    mu = np.atleast_1d(np.asarray(mu, float))
    return np.array([0 if m <= 0 else int(demand_dist(m, phi).ppf(service)) for m in mu])


def expected_short(mu: float, phi: float, s: int) -> float:
    """E[(D - S)+]: drives short at the end of a lead time, on average."""
    if mu <= 0:
        return 0.0
    d = demand_dist(mu, phi)
    k = np.arange(0, s + 1)
    return float(mu - s + ((s - k) * d.pmf(k)).sum())


def backtest(fit_mu_week: pd.Series, test_failures: pd.DataFrame, weeks: int, service: float, phi: float,
             exclude_weeks=()) -> dict:
    """Stock each pool at stock_level(weeks * its weekly mean, phi, service) and score it on every `weeks`-week
    window of test_failures: the share of pool-windows short, the worst pool's share, and the share of windows
    in which any pool is short. Windows that contain a week in exclude_weeks are left out."""
    pools = [p for p in test_failures.columns if p in fit_mu_week.index]
    s = pd.Series(stock_level(weeks * fit_mu_week[pools].to_numpy(), phi, service), index=pools)
    d = window_sums(test_failures[pools], weeks)
    if len(exclude_weeks):
        ex = np.asarray(list(exclude_weeks))
        end = d.index.to_numpy()
        d = d[~((ex[None, :] <= end[:, None]) & (ex[None, :] > end[:, None] - weeks)).any(axis=1)]
    short = d.gt(s, axis=1)
    return {"stock": int(s.sum()), "windows": int(len(d)), "pools": len(pools),
            "stockout_share": float(short.to_numpy().mean()),
            "worst_pool_share": float(short.mean().max()),
            "windows_with_any_short": float(short.any(axis=1).mean())}
