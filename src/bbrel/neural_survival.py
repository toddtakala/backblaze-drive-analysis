"""A neural survival model for remaining life.

The remaining-life model (bbrel.remaining_life) is a piecewise-exponential model: a shared age curve as baseline,
times exp(alpha_k + beta_k . x) in each time band k since the landmark, fitted band by band as Poisson regressions
with the baseline's expected failures as offset. The neural model keeps that likelihood and replaces the linear
predictor with a network of the SMART state and the age, one output per band (a discrete-time neural hazard model
in the style of nnet-survival, Gensheimer and Narasimhan, 2019):

    with the age curve   h(t | x, model, a) = h(a + t | model) * exp(f_k(z)),   z = (x, log age), standardised
    no age curve         h(t | x, model, a) = exp(f_k(z, one-hot drive model)) per year, constant within a band

f is an ensemble of small networks (ReLU hidden layers), each trained by Adam on the weighted Poisson likelihood
of the band events, stopped early on a drive-grouped validation split; the ensemble's rate is the mean of its
members' rates. Output biases start at the observed over expected per band, so training starts from the baseline.

A one-hidden-layer model with the age curve can be written as SQL (sql_risk), so the daily alarm query in
survival.first_alarms scores it as it scores the remaining-life model. Torch is needed only to fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .remaining_life import BANDS_D, YEAR, AgeCurve, _sql_cum, band_offsets


def band_exposure(time: np.ndarray, bands=BANDS_D) -> np.ndarray:
    """(n, K) years of follow-up in each time band over [0, time)."""
    lo = np.asarray(bands, float)
    hi = np.append(lo[1:], np.inf)
    t = np.asarray(time, float)[:, None]
    return (np.minimum(t, hi) - np.minimum(t, lo)) / YEAR


@dataclass
class NeuralHazard:
    """Fitted ensemble. members: per network, a list of (W, b) layers (W: out x in), the last layer K outputs.
    mu, sd standardise the inputs (x then log age in years, then the one-hot drive model when `models`)."""
    members: list
    mu: np.ndarray
    sd: np.ndarray
    curve: AgeCurve | None = None
    models: list = field(default_factory=list)
    bands: tuple = BANDS_D

    def inputs(self, model, age, X) -> np.ndarray:
        z = np.column_stack([np.asarray(X, float), np.log(np.maximum(np.asarray(age, float), 1.0) / YEAR)])
        if self.models:
            idx = {s: i for i, s in enumerate(self.models)}
            oh = np.zeros((len(z), len(self.models)))
            j = np.array([idx.get(s, -1) for s in model])
            oh[np.flatnonzero(j >= 0), j[j >= 0]] = 1.0
            z = np.column_stack([z, oh])
        return (z - self.mu) / self.sd

    def rate_mult(self, model, age, X) -> np.ndarray:
        """(n, K) the ensemble's mean of exp(f_k)."""
        z = self.inputs(model, age, X)
        out = 0.0
        for layers in self.members:
            h = z
            for i, (W, b) in enumerate(layers):
                h = h @ W.T + b
                if i < len(layers) - 1:
                    h = np.maximum(h, 0.0)
            out = out + np.exp(h)
        return out / len(self.members)

    def offsets(self, model, age, t) -> np.ndarray:
        if self.curve is None:
            return band_exposure(t, self.bands)
        return band_offsets(self.curve, np.asarray(model), np.asarray(age, float), t, self.bands)

    def cumhaz(self, model, age, X, t) -> np.ndarray:
        """H(t) since the landmark for each row; t is a scalar or one value per row."""
        t = np.broadcast_to(np.asarray(t, float), (len(age),))
        return (self.rate_mult(model, age, X) * self.offsets(model, age, t)).sum(1)

    def sql_risk(self, age: str, x: list[str], mult: str, horizon_d: float) -> str:
        """SQL for 1 - exp(-H(horizon_d)) given SQL for the age in days, the covariates and the drive model's
        scale; one hidden layer and the age curve only."""
        if self.curve is None or self.models or any(len(m) != 2 for m in self.members):
            raise ValueError("SQL needs one hidden layer and the age curve")
        cols = list(x) + [f"ln(greatest({age}, 1.0) / {YEAR!r})"]
        z = [f"(({c}) - {float(m)!r}) / {float(s)!r}" for c, m, s in zip(cols, self.mu, self.sd)]
        lo = np.asarray(self.bands, float)
        hi = np.append(lo[1:], np.inf)
        K = int(np.searchsorted(lo, horizon_d, side="left"))
        rates = []
        for layers in self.members:
            (W1, b1), (W2, b2) = layers
            hid = [f"greatest({float(b1[j])!r} + " + " + ".join(f"{float(w)!r} * {zi}" for w, zi in zip(W1[j], z))
                   + ", 0)" for j in range(len(b1))]
            rates.append([f"exp({float(b2[k])!r} + " + " + ".join(f"{float(w)!r} * {h}" for w, h in zip(W2[k], hid))
                          + ")" for k in range(K)])
        terms = []
        for k in range(K):
            mean = "(" + " + ".join(r[k] for r in rates) + f") / {len(rates)}.0"
            t1 = float(min(hi[k], horizon_d))
            terms.append(f"{mean} * ({_sql_cum(self.curve, f'({age}) + {t1!r}')} - "
                         f"{_sql_cum(self.curve, f'({age}) + {float(lo[k])!r}')})")
        return f"(1 - exp(-({mult}) * ({' + '.join(terms)})))"


def fit(offsets: np.ndarray, events: np.ndarray, X: np.ndarray, age: np.ndarray, groups: np.ndarray,
        weight: np.ndarray | None = None, curve: AgeCurve | None = None, model: np.ndarray | None = None,
        hidden: tuple = (32,), seeds: tuple = (0, 1, 2), epochs: int = 40, batch: int = 4096, lr: float = 2e-3,
        weight_decay: float = 1e-5, val_frac: float = 0.1, patience: int = 4, threads: int = 16,
        log=print) -> tuple[NeuralHazard, list[dict]]:
    """Fit the ensemble on landmark rows: offsets (n, K) (baseline expected failures, or band years with no curve),
    events (n, K), covariates X, age in days, groups (drive ids, for the validation split), weights. With `model`
    (drive model per row) and no curve, the drive model is a one-hot input. Returns the model and a log per member."""
    import torch
    torch.set_num_threads(threads)
    w = np.ones(len(X)) if weight is None else np.asarray(weight, float)
    models = sorted(set(model)) if (curve is None and model is not None) else []
    tmp = NeuralHazard([], np.zeros(1), np.ones(1), curve, models)
    z = np.column_stack([np.asarray(X, float), np.log(np.maximum(age, 1.0) / YEAR)])
    if models:
        tmp.mu, tmp.sd = np.zeros(1), np.ones(1)          # raw inputs with the one-hot drive model appended
        z = tmp.inputs(model, age, X)
    mu, sd = z.mean(0), z.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    z = (z - mu) / sd
    bias0 = np.log(np.maximum((w[:, None] * events).sum(0), 1e-3) / np.maximum((w[:, None] * offsets).sum(0), 1e-12))
    codes = np.unique(groups, return_inverse=True)[1]
    members, logs = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        val_g = rng.random(codes.max() + 1) < val_frac
        va = val_g[codes]
        torch.manual_seed(seed)
        dims = [z.shape[1], *hidden, offsets.shape[1]]
        net = torch.nn.Sequential(*[m for i in range(len(dims) - 1) for m in
                                    ([torch.nn.Linear(dims[i], dims[i + 1])] +
                                     ([torch.nn.ReLU()] if i < len(dims) - 2 else []))])
        with torch.no_grad():
            net[-1].weight.mul_(0.1)
            net[-1].bias.copy_(torch.tensor(bias0, dtype=torch.float32))
        T = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)
        Ztr, Otr, Etr, Wtr = T(z[~va]), T(offsets[~va]), T(events[~va]), T(w[~va])
        Zva, Ova, Eva, Wva = T(z[va]), T(offsets[va]), T(events[va]), T(w[va])

        def nll(Z, O, E, W):
            f = net(Z)
            keep = O > 0
            mu_ = O * torch.exp(f)
            per = torch.where(keep, mu_ - E * f, torch.zeros_like(f)).sum(1)
            return (per * W).sum() / W.sum()

        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
        best, best_state, bad, hist = np.inf, None, 0, []
        n = len(Ztr)
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(n)
            for i in range(0, n, batch):
                j = perm[i:i + batch]
                opt.zero_grad()
                loss = nll(Ztr[j], Otr[j], Etr[j], Wtr[j])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(nll(Zva, Ova, Eva, Wva))
            hist.append(v)
            if v < best - 1e-7:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(best_state)
        lin = [m for m in net if isinstance(m, torch.nn.Linear)]
        members.append([(m.weight.detach().double().numpy(), m.bias.detach().double().numpy()) for m in lin])
        logs.append({"seed": seed, "epochs": len(hist), "best_epoch": int(np.argmin(hist)) + 1,
                     "val_loss": best, "train_rows": int((~va).sum()), "val_rows": int(va.sum())})
        log(f"    member {seed}: {len(hist)} epochs, best {logs[-1]['best_epoch']}, validation loss {best:.6f}")
    return NeuralHazard(members, mu, sd, curve, models), logs
