"""The shared life model on made-up fleets whose answer is known."""
import numpy as np
import pytest

from bbrel import hierarchical as h
from bbrel.weibull import fit_weibull_ltrc


def fleet(rng, sizes, mu=(0.3, -3.2), sd=(0.4, 0.7)):
    """Left-truncated, right-censored drives. Returns entry, exit, event, model, and each model's true (shape, life)."""
    e, x, d, m, truth = [], [], [], [], {}
    for k, n in enumerate(sizes):
        shape, c = np.exp(rng.normal(mu[0], sd[0])), rng.normal(mu[1], sd[1])
        eta = h.REF * np.exp(-c / shape)
        enter = np.where(rng.uniform(size=n) < 0.7, 0, rng.uniform(0, 3, n))
        fail = eta * ((enter / eta) ** shape - np.log(rng.uniform(size=n))) ** (1 / shape)
        leave = enter + rng.uniform(1, 5, n)
        e.append(enter), x.append(np.minimum(fail, leave)), d.append(fail <= leave), m.append(np.full(n, f"M{k:02d}"))
        truth[f"M{k:02d}"] = (shape, eta)
    return *(np.concatenate(v) for v in (e, x, d, m)), truth


def test_likelihood_from_bins_equals_the_one_from_drives():
    e, x, d, m, _ = fleet(np.random.default_rng(0), [3000])
    names, *summary = h.summarize(e, x, d, m)
    assert summary[1].sum() == pytest.approx((x - e).sum())
    for shape, eta in ((0.7, 40.0), (1.0, 60.0), (2.4, 12.0)):
        c = np.log((h.REF / eta) ** shape)
        exact = (d * (np.log(shape / eta) + (shape - 1) * np.log(np.maximum(x, 1e-4) / eta))).sum() - ((x / eta) ** shape - (e / eta) ** shape).sum()
        assert h.log_likelihood(np.array([[np.log(shape)]]), np.array([[c]]), *summary)[0, 0] == pytest.approx(exact, abs=0.05)


def test_big_models_keep_their_own_answer_and_the_sampler_converges():
    e, x, d, m, _ = fleet(np.random.default_rng(1), [40000] * 3 + [300] * 9)
    p = h.fit(e, x, d, m, draws=1000, warmup=1000)
    for q in (p.a, p.c, p.fleet):
        rhat, ess = h.diagnose(q)
        assert rhat.max() < 1.03 and ess.min() > 200
    for k in range(3):
        own = fit_weibull_ltrc(e[m == f"M{k:02d}"], x[m == f"M{k:02d}"], d[m == f"M{k:02d}"])
        assert np.median(p.flat(f"M{k:02d}")[:, 0]) == pytest.approx(own.beta, rel=0.05)


def test_a_model_without_failures_still_gets_a_life_model():
    rng = np.random.default_rng(2)
    e, x, d, m, _ = fleet(rng, [5000] * 8 + [50])
    d[m == "M08"] = False
    p = h.fit(e, x, d, m, draws=500, warmup=800)
    big, none = (np.diff(np.quantile(np.log(p.flat(k)[:, 0]), [0.05, 0.95]))[0] for k in ("M00", "M08"))
    assert np.isfinite(none) and none > 2 * big
