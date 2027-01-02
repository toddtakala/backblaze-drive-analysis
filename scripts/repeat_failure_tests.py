"""Do heat, a bad batch, heavy writing or a bad connection explain why a slot's next drive fails so often?

    python scripts/repeat_failure_tests.py 7    # reports/repeat_failure_tests_7.json; 30 instead of 7 for the second look

location_study.py finds that a new drive put into a failed drive's slot fails about four times as often as a new drive in a new pod. This
puts each possible cause into the same comparison and asks how much of that ratio is left. The reading is taken in the drive's first days in
the slot and only later failures count, so it can't be a sign of a failure already under way. The rules, and what each result would mean,
were written down before the first run: docs/repeat-failures.md.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import location_study as ls  # noqa: E402
from bbrel.paths import DATA  # noqa: E402

REPORTS = Path("reports")
DAILY = DATA / "drive_days.parquet"      # the cleaned daily data: its model names match the slots'; the raw archives' don't
FIRST_DAYS = Path("data/location/repeat_first_days.parquet")
FAILED, LEFT, NEW = ls.TYPES
DRAWS = 500


def fit(y, offset, X, strata, weight=None, start=None, steps: int = 60, close: float = 1e-8):
    """Poisson regression with one free level per stratum, which is worked out exactly at each step instead of being a column.
    weight counts a row several times (resampling). Returns the coefficients."""
    w = np.ones(len(y)) if weight is None else weight
    n = strata.max() + 1
    total = np.bincount(strata, w * y, n)
    use = (total[strata] > 0) & (w > 0)
    y, offset, X, strata, w = y[use], offset[use], X[use], strata[use], w[use]
    b = np.zeros(X.shape[1]) if start is None else start.copy()

    def level(b):
        mu = w * np.exp(offset + X @ b)
        return mu, np.bincount(strata, mu, n)

    def loglik(b):
        mu, s = level(b)
        return (w * y) @ (X @ b) - total[total > 0] @ np.log(s[total > 0])

    old = loglik(b)
    for _ in range(steps):
        mu, s = level(b)
        mu = mu * (total / np.where(s > 0, s, 1))[strata]
        mean = np.column_stack([np.bincount(strata, mu * X[:, j], n) for j in range(X.shape[1])]) / np.where(total > 0, total, 1)[:, None]
        grad = X.T @ (w * y - mu)
        hess = (X * mu[:, None]).T @ X - (mean * total[:, None]).T @ mean
        step = np.linalg.solve(hess + 1e-8 * np.eye(len(b)), grad)
        size = 1.0
        while (new := loglik(b + size * step)) < old - 1e-9 and size > 1e-4:
            size /= 2
        b, gain, old = b + size * step, new - old, new
        if abs(gain) < close:
            break
    return b


def first_days(a: pd.DataFrame, days: int = 30) -> None:
    """One pass over the daily data: the readings of each arrival's first `days` days in its slot, and of the rest of its pod on the
    same days, kept as one row per arrival and day."""
    c = ls.con()
    c.register("a", a[["arrival", "serial_number", "model", "first_day", "vault_id", "pod_id"]])
    c.register("s", ls.stints()[["serial_number", "model", "first_day", "last_day", "vault_id", "pod_id"]])
    c.execute(f"""CREATE TEMP TABLE pod_day AS SELECT DISTINCT vault_id, pod_id, first_day::DATE + i::INT AS date FROM a, range({days}) r(i);
                  CREATE TEMP TABLE need AS SELECT s.serial_number, s.model, p.date, any_value(p.vault_id) vault_id, any_value(p.pod_id) pod_id
                  FROM pod_day p JOIN s ON s.vault_id = p.vault_id AND s.pod_id = p.pod_id AND p.date BETWEEN s.first_day::DATE AND s.last_day::DATE GROUP BY 1, 2, 3;
                  CREATE TEMP TABLE got AS SELECT n.*, d.temperature_c t, d.lbas_written w, d.udma_crc_errors crc, d.command_timeout ct
                  FROM '{DAILY}' d JOIN need n USING (serial_number, model, date) WHERE d.date >= DATE '{ls.START.date()}'""")
    c.execute(f"""COPY (WITH pod AS (SELECT vault_id, pod_id, date, median(t) pod_t FROM got GROUP BY ALL)
                  SELECT a.arrival, (g.date - a.first_day::DATE)::INT AS day, g.t, g.t - pod.pod_t AS above_pod, g.w, g.crc, g.ct
                  FROM a JOIN got g ON g.serial_number = a.serial_number AND g.model = a.model AND g.date - a.first_day::DATE BETWEEN 0 AND {days - 1}
                  JOIN pod ON pod.vault_id = g.vault_id AND pod.pod_id = g.pod_id AND pod.date = g.date) TO '{FIRST_DAYS}' (FORMAT parquet)""")


def readings(days: int) -> pd.DataFrame:
    """Each arrival's readings over its first `days` days."""
    return ls.con().execute(f"""SELECT arrival, avg(t) temperature, avg(above_pod) above_pod, count(*) read_days, max(w) - min(w) written,
                                max(crc) - min(crc) crc, max(ct) - min(ct) timeouts FROM '{FIRST_DAYS}' WHERE day < {days} GROUP BY arrival""").df()


def follow_up(x: pd.DataFrame, start: int) -> pd.DataFrame:
    """Failures and days at risk per band of days since arrival, from day `start`."""
    span = ((x.last_day - x.first_day).dt.days + 1).clip(lower=1)
    scale, tf, out = x.ndays / span, (x.fail_day - x.first_day).dt.days, []
    edges = [start, *[e for e in ls.PIECES if e > start]]
    for lo, hi in zip(edges[:-1], edges[1:]):
        out.append(x.assign(band=lo, days=(np.minimum(span, hi) - lo).clip(lower=0) * scale, y=(x.failed & (tf >= lo) & (tf < hi)).astype(float)))
    d = pd.concat(out)
    return d[d.days > 0].reset_index(drop=True)


def columns(d: pd.DataFrame, bands: list[str] = (), lines: list[str] = ()) -> np.ndarray:
    """The two kinds of replacement first, then what the location study allows for, then the cause under test."""
    parts = [(d.type == FAILED).to_numpy(float), (d.type == LEFT).to_numpy(float), d.lpod.to_numpy(float)]
    for col in ("band", "dc", "half", *bands):
        parts += list(pd.get_dummies(d[col], drop_first=True).to_numpy(float).T)
    X = np.column_stack(parts + [d[c].to_numpy(float) for c in lines])
    return X


def pack(d: pd.DataFrame, X: np.ndarray, strata: np.ndarray, vault: np.ndarray):
    """Rows of one vault that look alike to the model, added up: the fit is the same and the resampling much faster."""
    key = pd.DataFrame(X.round(6)).assign(s=strata, v=vault)
    g = key.groupby(list(key.columns), sort=False).ngroup().to_numpy()
    first = np.unique(g, return_index=True)[1]
    return np.bincount(g, d.y), np.log(np.bincount(g, d.days)), X[first], strata[first], vault[first]


SHARED: tuple = ()      # what the resampling processes need; set just before they are started


def resample(seed: int, draws: int) -> list:
    """Both ratios (as logs) on whole vaults drawn at random, `draws` times."""
    sides, best, vaults = SHARED
    rng, out = np.random.default_rng(seed), []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, vaults, vaults), minlength=vaults).astype(float)
        out.append([fit(*m[:4], w[m[4]], b, close=1e-4)[0] for m, b in zip(sides, best)])
    return out


def explained(d: pd.DataFrame, bands=(), lines=(), strata=None, seed: int = 0, draws: int = DRAWS) -> dict:
    """The ratio without and with the cause on the same drives, the share of it explained, and ranges from resampled vaults."""
    d = d.assign(lpod=d.lpod.round(1), **{c: d[c].round(0) for c in lines if c == "above_pod"})
    base = pd.factorize(d.model)[0]
    within = base if strata is None else pd.factorize(pd.MultiIndex.from_frame(d[strata]))[0]
    vault, names = pd.factorize(d.vault_id)
    sides = [pack(d, columns(d), base, vault), pack(d, columns(d, bands, lines), within, vault)]
    best = [fit(*m[:4]) for m in sides]
    b0, b1 = best[0][0], best[1][0]
    global SHARED
    SHARED = (sides, best, len(names))
    chunk = 10
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 5)), mp_context=get_context("fork")) as ex:
        reps = [x for part in ex.map(resample, range(seed, seed + draws // chunk), [chunk] * (draws // chunk)) for x in part]
    r = np.array(reps)
    share = 1 - r[:, 1] / r[:, 0]
    q = lambda v: [float(np.quantile(v, p)) for p in (0.025, 0.975)]  # noqa: E731
    f = d.type == FAILED
    return {"drives_after_a_failure": int(d[f].arrival.nunique()), "their_failures": int(d[f].y.sum()), "new_pod_failures": int(d[d.type == NEW].y.sum()),
            "ratio_without": float(np.exp(b0)), "ratio_without_95": q(np.exp(r[:, 0])), "ratio_with": float(np.exp(b1)), "ratio_with_95": q(np.exp(r[:, 1])),
            "share_explained": float(1 - b1 / b0), "share_95": q(share), "verdict": verdict(1 - b1 / b0, *q(share))}


def verdict(share: float, lo: float, hi: float) -> str:
    if lo > 0:
        return "supported" if share >= 0.20 else "hint"
    return "not supported" if hi < 0.25 else "open"


def prepare(x: pd.DataFrame, start: int) -> pd.DataFrame:
    """Follow-up from day `start`, with the readings of the days before it sorted into bands."""
    x = x.merge(readings(start), on="arrival", how="left")
    seen = x[x.ndays > 0].groupby("type").temperature.apply(lambda v: v.notna().mean())
    assert (seen > 0.95).all(), f"too many drives without readings: {seen.to_dict()}"
    x["fill"] = x.written * 512 / x.capacity_bytes
    x["heat"] = pd.cut(x.temperature, [0, 25, 30, 35, 40, 99], right=False).astype(str)
    x["fill_band"] = pd.cut(x.fill, [-1, .02, .1, .25, .5, 1e9]).astype(str)
    x["bad_link"] = ((x.crc > 0) | (x.timeouts > 0)).astype(float)
    x["prefix"], x["month"] = x.serial_number.str[:4], x.first_day.dt.strftime("%Y-%m")
    return follow_up(x, start)


def by_type(d: pd.DataFrame, col: str, how: str) -> dict:
    """A reading summarized over drives, not over follow-up bands."""
    return {t: float(getattr(g[col], how)()) for t, g in d.drop_duplicates("arrival").groupby("type")}


def test(d: pd.DataFrame, cause: str, start: int, draws: int) -> dict:
    if cause == "heat":
        g = d[d.above_pod.notna()]
        return explained(g, bands=["heat"], lines=["above_pod"], draws=draws) | {"mean_temperature": by_type(g, "temperature", "mean"), "above_pod": by_type(g, "above_pod", "mean")}
    if cause == "writing":
        g = d[d.fill.between(0, 5) & (d.read_days >= min(start, 7) - 2)]
        g = g[g.model.isin(g[g.fill > 0].model.unique())]
        return explained(g, bands=["fill_band"], draws=draws) | {
            "median_share_of_capacity_written": by_type(g, "fill", "median"), "models": int(g.model.nunique()),
            "drives_and_failures_by_band": {str(k): [int(v.arrival.nunique()), int(v.y.sum())] for k, v in g.groupby(["type", "fill_band"])}}
    if cause == "connection":
        g = d[d.crc.notna()]
        rr = float(np.exp(fit(g.y.to_numpy(float), np.log(g.days.to_numpy(float)), columns(g, lines=["bad_link"]), pd.factorize(g.model)[0])[-1]))
        return explained(g, lines=["bad_link"], draws=draws) | {"share_with_new_errors": by_type(g, "bad_link", "mean"), "ratio_of_later_failure_with_errors": rr}
    return explained(d, strata=["model", {"batch": "prefix", "batch by month": "month"}[cause]], draws=draws)


def main() -> None:
    draws, start = int(os.environ.get("DRAWS", DRAWS)), int(sys.argv[1]) if len(sys.argv) > 1 else 7
    s = ls.expected(ls.stints())
    x, _ = ls.slot_design(ls.arrivals(s), s)
    x = x.reset_index(drop=True)
    x["arrival"] = x.index
    d = follow_up(x, 0)
    check = float(np.exp(fit(d.y.to_numpy(float), np.log(d.days.to_numpy(float)), columns(d), pd.factorize(d.model)[0])[0]))
    published = json.loads((REPORTS / "location.json").read_text())["slot_memory"]["rate_ratio_vs_refresh"][FAILED]["rr"]
    assert abs(check / published - 1) < 0.001, f"this doesn't reproduce the location study: {check} against {published}"
    if not FIRST_DAYS.exists():
        first_days(x)
    d = prepare(x, start)
    names = ["heat", "writing", "batch", "batch by month", "connection"]
    done = {n: test(d, n, start, draws) for n in names}
    early = {t: int((g.failed & ((g.fail_day - g.first_day).dt.days < start)).sum()) for t, g in x.groupby("type")}
    out = {"check": {"here": check, "location_study": published}, "start_day": start, "draws": draws, "failures_before_the_start": early} | done
    (REPORTS / f"repeat_failure_tests_{start}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
