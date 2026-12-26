"""Sequence models on daily SMART histories: a GRU and a small transformer, in PyTorch.

Inputs are bbrel.sequences windows (samples, L, 21) plus static features: manufacturer (one-hot; Seagate is the
reference and "Other" all zeros, as in the logistic model) and log capacity.

Training follows the study's split discipline: the epoch is chosen on the last SEL_DAYS days of the training
window by weighted PR-AUC, with the network fitted on rows ending GAP_DAYS before them, as predict.yearly_eval
chooses gradient boosting's iterations. The networks train on the rows as sampled (every positive, 1 % of the
other drive-days) with unweighted cross-entropy, and the probability is moved back to fleet prevalence by the
case-control offset: logit - log(1 / negative rate). Every metric is computed with the inverse-sampling weights.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

MFRS = ["Toshiba", "WDC", "HGST"]          # one-hot against Seagate, as service_model; "Other" is all zeros


def static_features(manufacturer, capacity_tb) -> np.ndarray:
    m = np.asarray(manufacturer)
    return np.column_stack([(m == k).astype(np.float32) for k in MFRS]
                           + [np.log(np.asarray(capacity_tb, dtype=np.float32))]).astype(np.float32)


class Norm(nn.Module):
    """Standardize the value channels with training statistics; leave the 0/1 flag channels alone."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x):
        return (x - self.mean) / self.std


class GRUNet(nn.Module):
    def __init__(self, channels: int, static: int, norm: Norm, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm = norm
        self.inp = nn.Linear(channels, hidden)
        self.rnn = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden + static, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, s):
        h, _ = self.rnn(torch.relu(self.inp(self.norm(x))))
        return self.head(torch.cat([h[:, -1], s], dim=1)).squeeze(1)


class TransformerNet(nn.Module):
    """Tokens are patches of `patch` consecutive days (a patch counts as reported if any of its days is)."""

    def __init__(self, channels: int, static: int, norm: Norm, L: int, d: int = 64, heads: int = 4, layers: int = 2,
                 dropout: float = 0.1, patch: int = 3):
        super().__init__()
        assert L % patch == 0
        self.norm, self.patch = norm, patch
        self.inp = nn.Linear(channels * patch, d)
        self.pos = nn.Parameter(torch.zeros(1, L // patch, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.Linear(2 * d + static, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x, s):
        B, L, C = x.shape
        present = (x[:, :, -1] > 0.5).reshape(B, L // self.patch, self.patch).any(2)   # before normalization
        tokens = self.inp(self.norm(x).reshape(B, L // self.patch, self.patch * C))
        z = self.enc(tokens + self.pos[:, -tokens.shape[1]:], src_key_padding_mask=~present)
        z = torch.nan_to_num(z)
        mean = (z * present.unsqueeze(2)).sum(1) / present.sum(1, keepdim=True).clamp(min=1)
        return self.head(torch.cat([z[:, -1], mean, s], dim=1)).squeeze(1)


def channel_stats(X: np.ndarray, idx: np.ndarray, value_channels: int, n: int = 200_000, seed: int = 0):
    """Mean and std per channel from a sample of training windows, over reported days; flags get (0, 1)."""
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(idx, min(n, len(idx)), replace=False))
    x = X[pick].astype(np.float32)
    rep = x[:, :, -1] > 0.5
    v = x[:, :, :value_channels][rep]
    mean = np.zeros(X.shape[2], np.float32)
    std = np.ones(X.shape[2], np.float32)
    mean[:value_channels] = v.mean(0)
    std[:value_channels] = np.maximum(v.std(0), 1e-3)
    return mean, std


def logits(model, X, S, idx, L: int, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            out.append(model(torch.from_numpy(X[j, -L:].astype(np.float32)), torch.from_numpy(S[j])).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fit(model, X, S, y, w, fit_idx, val_idx, L: int, epochs: int = 8, batch: int = 1024, lr: float = 1e-3,
        seed: int = 0, neg_frac: float = 1.0, log=print) -> tuple[nn.Module, list[float]]:
    """Train on fit_idx; after each epoch score val_idx by weighted PR-AUC; return the best epoch's model and the
    validation curve. Each epoch uses every positive and a fresh `neg_frac` of the negatives: pass the product of
    the sampling rates to to_probability."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.BCEWithLogitsLoss()
    best, best_ap, curve = None, -1.0, []
    yt = torch.from_numpy(y.astype(np.float32))
    for ep in range(epochs):
        model.train()
        pos, neg = fit_idx[y[fit_idx]], fit_idx[~y[fit_idx]]
        order = rng.permutation(np.concatenate([pos, neg[rng.random(len(neg)) < neg_frac]]))
        total = 0.0
        for i in range(0, len(order), batch):
            j = np.sort(order[i:i + batch])
            xb = torch.from_numpy(X[j, -L:].astype(np.float32))
            loss = lossf(model(xb, torch.from_numpy(S[j])), yt[j])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(j)
        sched.step()
        ap = float(average_precision_score(y[val_idx], logits(model, X, S, val_idx, L), sample_weight=w[val_idx]))
        curve.append(ap)
        log(f"  epoch {ep + 1}: train loss {total / len(order):.4f}, validation PR-AUC {ap:.4f}")
        if ap > best_ap:
            best_ap, best = ap, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return model, curve


def to_probability(logit: np.ndarray, negative_rate: float) -> np.ndarray:
    """Case-control offset: the network saw negatives at `negative_rate`, the fleet sees all of them."""
    return 1.0 / (1.0 + np.exp(-(logit - math.log(1.0 / negative_rate))))
