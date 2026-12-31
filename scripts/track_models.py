"""Keep the versions of the 7-day failure model, their data and their scores in MLflow.

    python scripts/track_models.py history                       # the rehearsal's 28 quarters, as charts
    python scripts/track_models.py current models/lr7d-2026-09-30       # register the model in service
    python scripts/track_models.py candidate models/lr7d-2026-12-31 --decision decision.json
    python scripts/track_models.py serve                         # look at it, at http://127.0.0.1:5031

Two names in the registry say which version is which: `current` is in service, `candidate` is the challenger. A candidate becomes `current`
only when scripts/compare_models.py says the release rule is met. The published files in models/ and the frozen forecasts are only read.

MLflow runs in an environment of its own (`pip install mlflow==3.19.0`), on this computer only, with its usage statistics turned off. Its
records go to .mlflow/ (not in git): everything in them can be made again from models/ and reports/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"          # before MLflow is imported
os.environ["DO_NOT_TRACK"] = "true"
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("BBREL_MLFLOW", ROOT / ".mlflow"))
NAME, EXPERIMENT = "lr7d", "7-day failure model"


class FailureModel(mlflow.pyfunc.PythonModel):
    """The service's own scorer (src/drivescore), so MLflow and the service can't give different scores."""

    def load_context(self, context):
        from drivescore.scoring import Model
        self.model = Model.load(Path(context.artifacts["files"]))

    def predict(self, context, model_input, params=None):
        return self.model.score(list(model_input["drive"]))


def connect() -> MlflowClient:
    STORE.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{STORE / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(STORE / "files").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient(uri)


def history(tables: Path = ROOT / "reports" / "tables") -> str:
    q = pd.read_csv(tables / "monitoring_quarters.csv")
    with mlflow.start_run(run_name="rehearsal, Q4 2019 to Q3 2026") as run:
        mlflow.set_tags({"kind": "rehearsal", "source": "reports/tables/monitoring_quarters.csv", "first_quarter": q.quarter[0], "last_quarter": q.quarter.iloc[-1]})
        for step, r in enumerate(q.itertuples()):
            mlflow.log_metrics({"pr_auc_release_rule": r.gated, "pr_auc_always_retrain": r.always, "pr_auc_never_retrain": r.never,
                                "healthy_flagged": r.flagged, "largest_shift": r.max_psi, "released": float(r.released)}, step=step)
        mlflow.log_artifact(str(tables / "monitoring_quarters.csv"))
        return run.info.run_id


def version_of(client: MlflowClient, sha: str):
    try:
        found = client.search_model_versions(f"name='{NAME}'")
    except MlflowException:
        return None
    return next((v for v in found if v.tags.get("model_sha256") == sha), None)


def register(client: MlflowClient, folder: Path):
    """Record a model once: what it was trained on, how it scored, and its files. The same file again gives the same version."""
    card = json.loads((folder / "card.json").read_text())
    sha = hashlib.sha256((folder / "model.json").read_bytes()).hexdigest()
    if sha != card["model_sha256"]:
        raise SystemExit(f"{folder}/model.json does not match the SHA-256 in its card")
    old = version_of(client, sha)
    if old:
        return old
    train, hold = card["training"], card["holdout"]
    with mlflow.start_run(run_name=card["version"]):
        mlflow.log_params({"trained_from": train["window"][0], "trained_to": train["window"][1], "data_up_to": train["as_of"], "rows": train["rows"],
                           "failed_drives": train["failed_drives"], "alarm_threshold": card["alarm"]["threshold"]})
        mlflow.log_metrics({"holdout_pr_auc": hold["pr_auc"], "holdout_roc_auc": hold["roc_auc"], "holdout_recall": hold["alarm"]["recall"],
                            "holdout_precision": hold["alarm"]["precision"]})
        tags = {"model_sha256": sha, "data_sha256": train["data_sha256"], "archives_sha256": train["archives_sha256"], "commit": card["built_with"]["commit"]}
        mlflow.set_tags({"kind": "model", **tags})
        info = mlflow.pyfunc.log_model(name="model", python_model=FailureModel(), artifacts={"files": str(folder)}, code_paths=[str(ROOT / "src" / "drivescore")],
                                       pip_requirements=["numpy"])
    v = mlflow.register_model(info.model_uri, NAME, tags={**tags, "version": card["version"]})
    return client.get_model_version(NAME, v.version)


def alias(client: MlflowClient, name: str):
    try:
        return client.get_model_version_by_alias(NAME, name)
    except MlflowException:
        return None


def set_current(client: MlflowClient, folder: Path):
    v, now = register(client, folder), alias(client, "current")
    if now and now.version != v.version:
        raise SystemExit(f"{now.tags['version']} is already in service: a new version has to come in as a candidate")
    client.set_registered_model_alias(NAME, "current", v.version)
    return v


def decide(client: MlflowClient, folder: Path, decision: dict) -> bool:
    """Record the comparison, and move `current` to the candidate only if the rule was met on these two very files."""
    now, new = alias(client, "current"), register(client, folder)
    if now is None:
        raise SystemExit("no model is in service yet: run `current` first")
    for v, side in ((now, "current"), (new, "candidate")):
        if v.tags["model_sha256"] != decision[side]["model_sha256"]:
            raise SystemExit(f"the decision is about another {side} model, {decision[side]['version']}")
    client.set_registered_model_alias(NAME, "candidate", new.version)
    with mlflow.start_run(run_name=f"decision, quarter from {decision['quarter']}"):
        mlflow.set_tags({"kind": "decision", "rule": decision["rule"], "quarter": decision["quarter"], "data_sha256": decision["data_sha256"],
                         "current": decision["current"]["version"], "candidate": decision["candidate"]["version"],
                         "outcome": "released" if decision["release"] else "kept"})
        for side in ("current", "candidate"):
            mlflow.log_metrics({f"{side}_{k}": float(decision[side][k]) for k in ("pr_auc", "roc_auc", "recall", "healthy_flagged")})
        mlflow.log_metric("better_by", decision["better_by"])
        mlflow.log_dict(decision, "decision.json")
    if decision["release"]:
        client.set_registered_model_alias(NAME, "current", new.version)
        client.delete_registered_model_alias(NAME, "candidate")
    return decision["release"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="step", required=True)
    sub.add_parser("history")
    sub.add_parser("current").add_argument("folder", type=Path)
    c = sub.add_parser("candidate")
    c.add_argument("folder", type=Path)
    c.add_argument("--decision", type=Path, required=True)
    sub.add_parser("serve").add_argument("--port", type=int, default=5031)
    a = p.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    client = connect()
    if a.step == "history":
        history()
        print("logged the rehearsal")
    elif a.step == "current":
        print(f"{set_current(client, a.folder).tags['version']} is in service")
    elif a.step == "candidate":
        done = decide(client, a.folder, json.loads(a.decision.read_text()))
        print("released: the candidate is now in service" if done else "kept the current model")
    else:
        subprocess.run([sys.executable, "-m", "mlflow", "server", "--backend-store-uri", f"sqlite:///{STORE / 'mlflow.db'}", "--host", "127.0.0.1",
                        "--port", str(a.port), "--workers", "1"])


if __name__ == "__main__":
    main()
