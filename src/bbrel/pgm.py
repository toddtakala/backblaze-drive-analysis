"""Probabilistic graphical models of the study: the data-loss fault tree as a Bayesian network.

The fault tree (bbrel.fta, run_all.fta_section) says a 17+3 group loses data when 4 of its 20 drives are down at once,
or when 3 are down and the rebuild's read meets a pending sector. The tree treats its basic events as independent and
brings the measured dependence in from outside, by averaging over a shared frailty and a cluster. A Bayesian network
states the same model as a graph, with the shared causes as nodes:

    frailty ----+
                +--> drive 1 .. drive 20 --> drives down --+--> whole-group loss --+
    cluster ----+         (each also depends on                |                      +--> data lost
                           whether one is already down)        +--> stripe loss ------+
                                            pending sector ----------^

    frailty         the tome's shared rate multiplier (gamma, mean 1, variance tau2), in a few discrete levels
    cluster         a fleet-wide cluster week: every drive's rate times cluster_rr
    drive i         down (failed, not yet rebuilt); kappa times likelier while the group already has a drive down
    pending sector  the rebuild's read of the survivors meets an unreadable sector

Unlike the tree, the network runs both ways: given that data was lost, or that one drive has just failed, it returns
what that says about every other node. It is a snapshot (the chance of each state at a random moment), where the tree
also gives a yearly frequency.

`exact` computes everything by direct enumeration, with numpy only. `network` builds the same model in pgmpy, and
scripts/graphical_models.py checks that the library's exact inference returns the same numbers.
"""
from __future__ import annotations

import numpy as np
from scipy import special

from .importance import down_prob

MAX_COUNT = 4          # the count node's last state is "4 or more"


def inputs(metrics: dict) -> dict:
    """The fault tree's own inputs, from reports/metrics.json."""
    ft, used, red = metrics["fault_tree"], metrics["fault_tree"]["inputs"]["used"], metrics["redundancy"]
    return {"drives": 20, "parity": 3, "rate": ft["afr"], "rebuild_days": ft["rebuild_days"], "kappa": ft["kappa"], "tau2": ft["tau2"],
            "q_pending": used["q_lse"], "cluster_rr": red["cluster_rr"], "cluster_share": red["cluster_weeks"] * 7 / 365.25}


def frailty_levels(tau2: float, levels: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Values and probabilities of a gamma frailty (mean 1, variance tau2) at Gauss-Laguerre points, as bbrel.fta mixes it."""
    if tau2 < 1e-3:                                       # no spread to speak of: every tome is average
        return np.array([1.0]), np.array([1.0])
    a = 1 / tau2
    x, w = special.roots_genlaguerre(levels, a - 1)
    return x / a, w / w.sum()


def count_given(q: float, kappa: float, drives: int, already: int = 0) -> np.ndarray:
    """P(0, 1, .., MAX_COUNT or more drives down) for `drives` drives, each down with probability q, or kappa * q once one is down."""
    p = np.zeros(MAX_COUNT + 1)
    p[min(already, MAX_COUNT)] = 1.0
    for _ in range(drives):
        down = np.where(np.arange(MAX_COUNT + 1) > 0, min(1.0, kappa * q), q)
        new = p * (1 - down)
        new[1:] += (p * down)[:-1]
        new[-1] += (p * down)[-1]
        p = new
    return p


def exact(x: dict, levels: int = 12) -> dict:
    """Every number the write-up quotes, by enumeration over frailty, cluster and the count of drives down."""
    z, pz = frailty_levels(x["tau2"], levels)
    pc = np.array([1 - x["cluster_share"], x["cluster_share"]])
    m, n, ql = x["parity"], x["drives"], x["q_pending"]

    def lost(count: np.ndarray) -> np.ndarray:           # [whole group, stripe only, either] given the count distribution
        whole, stripe = count[m + 1:].sum(), count[m] * ql
        return np.array([whole, stripe, whole + stripe])

    joint = np.zeros((len(z), 2, 3))                     # frailty x cluster x (whole, stripe, either), weighted by the parents
    one_down = np.zeros((len(z), 2, 3))                  # the same, given that one drive is down
    q_all = np.zeros((len(z), 2))
    for i, zi in enumerate(z):
        for c in (0, 1):
            q = float(down_prob([x["rate"] * zi * (x["cluster_rr"] if c else 1.0)], x["rebuild_days"])[0])
            q_all[i, c] = q
            joint[i, c] = pz[i] * pc[c] * lost(count_given(q, x["kappa"], n))
            one_down[i, c] = pz[i] * pc[c] * q * lost(count_given(q, x["kappa"], n - 1, already=1))
    p_down = float((pz[:, None] * pc[None, :] * q_all).sum())
    top = joint[..., 2].sum()
    out = {
        "p_lost": float(top), "p_whole_group": float(joint[..., 0].sum()), "p_stripe": float(joint[..., 1].sum()),
        "stripe_share_given_lost": float(joint[..., 1].sum() / top),
        "p_cluster": float(pc[1]), "p_cluster_given_lost": float(joint[:, 1, 2].sum() / top),
        "frailty_mean": float((z * pz).sum()), "frailty_mean_given_lost": float((z * joint[..., 2].sum(axis=1)).sum() / top),
        "p_drive_down": p_down, "p_lost_given_one_down": float(one_down[..., 2].sum() / p_down),
        "p_cluster_given_one_down": float((pz * q_all[:, 1]).sum() * pc[1] / p_down),
        "frailty_mean_given_one_down": float((z * (pz[:, None] * pc[None, :] * q_all).sum(axis=1)).sum() / p_down),
    }
    out["lift_one_down"] = out["p_lost_given_one_down"] / out["p_lost"]
    # with the pending sector ruled out (a scrub just passed), only whole-group loss remains
    out["p_lost_given_no_pending"] = out["p_whole_group"]
    # the same network with the shared causes switched off: every tome average, no cluster
    q0 = float(down_prob([x["rate"]], x["rebuild_days"])[0])
    out["p_lost_independent"] = float(lost(count_given(q0, 1.0, n))[2])
    out["shared_causes_multiply_by"] = out["p_lost"] / out["p_lost_independent"]
    return out


def network(x: dict, levels: int = 12):
    """The same model as a pgmpy network. Nodes: frailty, cluster, drive_1..20, count_1..20, pending, whole, stripe, lost."""
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.models import DiscreteBayesianNetwork

    z, pz = frailty_levels(x["tau2"], levels)
    n, m, k = x["drives"], x["parity"], MAX_COUNT + 1
    edges, cpds = [], [TabularCPD("frailty", len(z), (pz / pz.sum()).reshape(-1, 1)),
                       TabularCPD("cluster", 2, [[1 - x["cluster_share"]], [x["cluster_share"]]]),
                       TabularCPD("pending", 2, [[1 - x["q_pending"]], [x["q_pending"]]])]
    for i in range(1, n + 1):
        parents = ["frailty", "cluster"] + ([f"count_{i - 1}"] if i > 1 else [])
        edges += [(p, f"drive_{i}") for p in parents] + [(f"drive_{i}", f"count_{i}")] + ([(f"count_{i - 1}", f"count_{i}")] if i > 1 else [])
        down = []
        for zi in z:                                       # columns in pgmpy's order: the last parent changes fastest
            for c in (0, 1):
                q = float(down_prob([x["rate"] * zi * (x["cluster_rr"] if c else 1.0)], x["rebuild_days"])[0])
                down += [q] if i == 1 else [q] + [min(1.0, x["kappa"] * q)] * (k - 1)
        cards = [len(z), 2] + ([k] if i > 1 else [])
        cpds.append(TabularCPD(f"drive_{i}", 2, [[1 - d for d in down], down], evidence=parents, evidence_card=cards))
        if i == 1:
            table = np.zeros((k, 2))
            table[0, 0] = table[1, 1] = 1
            cpds.append(TabularCPD("count_1", k, table, evidence=["drive_1"], evidence_card=[2]))
        else:
            table = np.zeros((k, k * 2))                   # columns: (count so far, this drive)
            for before in range(k):
                for d in (0, 1):
                    table[min(before + d, MAX_COUNT), before * 2 + d] = 1
            cpds.append(TabularCPD(f"count_{i}", k, table, evidence=[f"count_{i - 1}", f"drive_{i}"], evidence_card=[k, 2]))
    whole = np.array([[1.0 if c <= m else 0.0 for c in range(k)], [0.0 if c <= m else 1.0 for c in range(k)]])
    stripe = np.zeros((2, k * 2))                          # columns: (count, pending)
    for c in range(k):
        for p in (0, 1):
            stripe[1 if (c == m and p) else 0, c * 2 + p] = 1
    lost = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]])      # columns: (whole, stripe)
    edges += [(f"count_{n}", "whole"), (f"count_{n}", "stripe"), ("pending", "stripe"), ("whole", "lost"), ("stripe", "lost")]
    cpds += [TabularCPD("whole", 2, whole, evidence=[f"count_{n}"], evidence_card=[k]),
             TabularCPD("stripe", 2, stripe, evidence=[f"count_{n}", "pending"], evidence_card=[k, 2]),
             TabularCPD("lost", 2, lost, evidence=["whole", "stripe"], evidence_card=[2, 2])]
    model = DiscreteBayesianNetwork(edges)
    model.add_cpds(*cpds)
    model.check_model()
    return model, z


def ask(model, z: np.ndarray) -> dict:
    """The same quantities as `exact`, by the library's variable elimination."""
    from pgmpy.inference import VariableElimination

    infer = VariableElimination(model)
    p = lambda var, **given: infer.query([var], evidence=given or None, show_progress=False).values  # noqa: E731
    lost = float(p("lost")[1])
    return {"p_lost": lost, "p_whole_group": float(p("whole")[1]), "p_cluster_given_lost": float(p("cluster", lost=1)[1]),
            "frailty_mean_given_lost": float((z * p("frailty", lost=1)).sum()), "stripe_share_given_lost": float(p("whole", lost=1)[0]),
            "p_lost_given_one_down": float(p("lost", drive_1=1)[1]), "p_cluster_given_one_down": float(p("cluster", drive_1=1)[1]),
            "frailty_mean_given_one_down": float((z * p("frailty", drive_1=1)).sum()), "p_lost_given_no_pending": float(p("lost", pending=0)[1]),
            "nodes": len(model.nodes()), "edges": len(model.edges())}
