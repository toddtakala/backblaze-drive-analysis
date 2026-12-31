"""Score two versions of the 7-day failure model on a quarter neither has seen, and apply the release rule.

    PYTHONPATH=src python scripts/compare_models.py models/lr7d-2026-09-30 models/lr7d-2026-12-31 --quarter 2027-01-01 --out decision.json

The first model is in service, the second is the candidate. The rule is the one rehearsed in scripts/monitoring_rehearsal.py and written
down before any result was seen: the candidate replaces the current model only if its PR-AUC is at least 5% higher. The script refuses a
quarter that either model was trained on. scripts/track_models.py records the decision in MLflow.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "src")]
from monitoring_rehearsal import BETTER, FLAG  # noqa: E402

from bbrel import predict  # noqa: E402
from bbrel import service_model as sm  # noqa: E402
from bbrel.paths import DATA  # noqa: E402


def release(current: float, candidate: float) -> bool:
    return candidate >= (1 + BETTER) * current


def seen(card: dict, start: pd.Timestamp) -> bool:
    """True when the model was trained on data from the quarter or later."""
    return pd.Timestamp(card["training"]["as_of"]) >= start


def compare(current: Path, candidate: Path, quarter: str, features: Path) -> dict:
    start = pd.Timestamp(quarter)
    end = start + pd.DateOffset(months=3) - pd.Timedelta(predict.HORIZON, "D")          # later rows have no known outcome yet
    cards = {k: json.loads((d / "card.json").read_text()) for k, d in (("current", current), ("candidate", candidate))}
    for k, c in cards.items():
        if seen(c, start):
            raise SystemExit(f"the {k} model, {c['version']}, was trained on data up to {c['training']['as_of']}: it has seen {quarter}")
    test = pd.read_parquet(features, filters=[("date", ">=", start), ("date", "<=", end)])
    if test.empty:
        raise SystemExit(f"{features} has no rows for the quarter from {quarter}")
    healthy = ~test.label.to_numpy(bool)
    out = {"quarter": str(start.date()), "scored_to": str(end.date()), "rule": f"candidate PR-AUC at least {BETTER:.0%} higher",
           "data_sha256": sm.data_hash(test)}
    for k, d in (("current", current), ("candidate", candidate)):
        model = json.loads((d / "model.json").read_text())
        e = sm.evaluate(model, test, reps=20)
        w = test.weight.to_numpy(float)
        flagged = float(w[(sm.score(model, test) >= model["alarm"]["threshold"]) & healthy].sum() / w[healthy].sum())
        out[k] = {"version": cards[k]["version"], "model_sha256": cards[k]["model_sha256"], "pr_auc": e["pr_auc"], "roc_auc": e["roc_auc"],
                  "recall": e["alarm"]["recall"], "healthy_flagged": flagged, "flag_alert": bool(not FLAG / 2 <= flagged <= 2 * FLAG)}
    out["better_by"] = out["candidate"]["pr_auc"] / out["current"]["pr_auc"] - 1
    out["release"] = bool(release(out["current"]["pr_auc"], out["candidate"]["pr_auc"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("current", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--quarter", required=True, help="first day of the quarter")
    p.add_argument("--features", type=Path, default=DATA / "features_all.parquet")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = compare(a.current, a.candidate, a.quarter, a.features)
    a.out.write_text(json.dumps(d, indent=1) + "\n")
    print(f"{d['quarter']}: {d['current']['version']} {d['current']['pr_auc']:.4f}, {d['candidate']['version']} {d['candidate']['pr_auc']:.4f} "
          f"({d['better_by']:+.1%}) -> {'release the candidate' if d['release'] else 'keep the current model'}")


if __name__ == "__main__":
    main()
