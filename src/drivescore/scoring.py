"""Score drives with a model file. numpy only: this is the code the service and the daily batch share.

A drive arrives as Backblaze reports it: model name, capacity, and up to 8 daily readings under the Drive Stats
column names, the last being the day to score. Features are built exactly as bbrel.predict.build_features_all
builds them for training:

  * each SMART value from the latest reading;
  * d7_<attr> = latest value minus the value on the earliest reading within the 7 days before it (the
    training SQL's first_value over RANGE 7 DAYS PRECEDING); a missing value on either day gives a missing change;
  * capacity_tb = capacity_bytes / 1e12, rounded half away from zero (DuckDB's round);
  * manufacturer from the model name as reported, the model itself without its vendor prefix.

The model file (bbrel.service_model) lists every column it was fitted on; `matrix` builds exactly those.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

# Drive Stats column -> the name the model uses (bbrel.ingest.SMART_RAW, for the attributes the model reads)
SMART_COLUMNS = {
    "smart_5_raw": "reallocated_sectors", "smart_9_raw": "power_on_hours", "smart_12_raw": "power_cycle_count",
    "smart_187_raw": "reported_uncorrectable", "smart_188_raw": "command_timeout",
    "smart_193_raw": "load_cycle_count", "smart_194_raw": "temperature_c", "smart_197_raw": "pending_sectors",
    "smart_198_raw": "offline_uncorrectable", "smart_199_raw": "udma_crc_errors",
}
ATTRIBUTE = {v: k for k, v in SMART_COLUMNS.items()}
WINDOW_DAYS = 7
_VENDOR_PREFIX = re.compile(r"^(WDC|HGST|TOSHIBA|Hitachi) +")
_MAKERS = (("Seagate", ("ST", "Seagate")), ("HGST", ("HGST", "HUH", "HUS", "HMS", "Hitachi", "HDS")),
           ("WDC", ("WDC", "WD", "WUH", "WUS")), ("Toshiba", ("TOSHIBA", "MG", "HDW")))


def canonical_model(name: str) -> str:
    """bbrel.prep.CANONICAL_MODEL_SQL: 'WDC WUH721816ALE6L4' -> 'WUH721816ALE6L4'."""
    return _VENDOR_PREFIX.sub("", name)


def manufacturer(name: str) -> str:
    """bbrel.prep.MANUFACTURER_SQL, on the model name as reported."""
    for maker, prefixes in _MAKERS:
        if name.startswith(prefixes):
            return maker
    return "Other"


def capacity_tb(capacity_bytes: int) -> float:
    x = capacity_bytes / 1e12
    return float(math.copysign(math.floor(abs(x) + 0.5), x))


def _value(reading: dict, attr: str) -> float:
    v = reading.get(ATTRIBUTE[attr])
    return math.nan if v is None else float(v)


def features(drive: dict, base: list[str]) -> dict[str, float]:
    """The model's base features for one drive. `drive['readings']` must be in date order, the last being the
    day scored and the rest within WINDOW_DAYS before it (the API checks this)."""
    readings = drive["readings"]
    last, first = readings[-1], readings[0]
    out = {}
    for name in base:
        if name == "capacity_tb":
            out[name] = capacity_tb(drive["capacity_bytes"])
        elif name.startswith("d7_"):
            out[name] = _value(last, name[3:]) - _value(first, name[3:])
        else:
            out[name] = _value(last, name)
    return out


@dataclass
class Model:
    """A model file and its card, checked against each other."""
    spec: dict
    card: dict
    mean: np.ndarray = field(init=False)
    scale: np.ndarray = field(init=False)
    coef: np.ndarray = field(init=False)
    seen: frozenset = field(init=False)

    def __post_init__(self):
        self.mean, self.scale = np.asarray(self.spec["mean"]), np.asarray(self.spec["scale"])
        self.coef = np.asarray(self.spec["coef"])
        self.seen = frozenset(self.card["scope"]["models_seen"])
        if len(self.coef) != len(self.spec["columns"]):
            raise ValueError("model file: coefficients and columns differ in number")

    @classmethod
    def load(cls, directory: Path) -> "Model":
        raw = (directory / "model.json").read_bytes()
        card = json.loads((directory / "card.json").read_text())
        if hashlib.sha256(raw).hexdigest() != card["model_sha256"]:
            raise ValueError(f"{directory}/model.json does not match the SHA-256 in its card")
        return cls(json.loads(raw), card)

    @property
    def version(self) -> str:
        return self.spec["version"]

    @property
    def threshold(self) -> float:
        return self.spec["alarm"]["threshold"]

    @property
    def rule_attributes(self) -> list[str]:
        return self.spec["smart_rule"]["attributes"]

    def matrix(self, rows: list[dict[str, float]], makers: list[str]) -> np.ndarray:
        """The design matrix of bbrel.service_model.linear_matrix, for rows of base features."""
        base, flags = self.spec["base_features"], self.spec["missing_flags"]
        X = np.array([[r[c] for c in base] for r in rows], dtype=float).reshape(len(rows), len(base))
        miss = np.isnan(X)
        cols = [np.where(miss, 0.0, X)]
        cols.append(miss[:, [base.index(c) for c in flags]].astype(float))
        cols.append(np.array([[m == k for k in self.spec["manufacturers"][1:]] for m in makers], dtype=float)
                    .reshape(len(rows), len(self.spec["manufacturers"]) - 1))
        return np.hstack(cols)

    def probability(self, rows: list[dict[str, float]], makers: list[str]) -> np.ndarray:
        Z = self.matrix(rows, makers)
        Z = np.sign(Z) * np.log1p(np.abs(Z))
        z = ((Z - self.mean) / self.scale) @ self.coef + self.spec["intercept"]
        return 1.0 / (1.0 + np.exp(-z))

    def abstain_reason(self, drive: dict) -> str | None:
        if drive["capacity_bytes"] < self.card["scope"]["min_capacity_bytes"]:
            return "capacity_below_scope"
        if canonical_model(drive["model"]) not in self.seen:
            return "model_not_in_training_data"
        return None

    def score(self, drives: list[dict]) -> list[dict]:
        """One result per drive, in order, as the API's Score schema."""
        results, todo = [], []
        for i, d in enumerate(drives):
            last = d["readings"][-1]
            r = {"model": canonical_model(d["model"]), "date": str(last["date"])}
            if d.get("serial_number") is not None:
                r = {"serial_number": d["serial_number"], **r}
            above = [ATTRIBUTE[a] for a in self.rule_attributes if (_value(last, a) or 0) > 0]
            r["smart_rule"] = {"flag": bool(above), "attributes": above}
            reason = self.abstain_reason(d)
            if reason:
                r |= {"status": "abstained", "reason": reason}
            else:
                r["status"] = "scored"
                todo.append(i)
            results.append(r)
        if todo:
            base = self.spec["base_features"]
            p = self.probability([features(drives[i], base) for i in todo],
                                 [manufacturer(drives[i]["model"]) for i in todo])
            for i, pi in zip(todo, p):
                alarm = bool(pi >= self.threshold)
                flag = results[i]["smart_rule"]["flag"]
                results[i] |= {"probability": float(pi), "alarm": alarm, "threshold": self.threshold,
                               "agreement": {(True, True): "both", (True, False): "model_only",
                                             (False, True): "rule_only", (False, False): "neither"}[alarm, flag]}
        return results


def readings_problem(readings: list[dict]) -> str | None:
    """Why a drive's readings can't be scored, or None. Dates must increase and lie within the window."""
    days = [r["date"] if isinstance(r["date"], date) else date.fromisoformat(r["date"]) for r in readings]
    if any(b <= a for a, b in zip(days, days[1:])):
        return "readings must be in date order with no date twice"
    if (days[-1] - days[0]).days > WINDOW_DAYS:
        return f"every reading must be within {WINDOW_DAYS} days before the last one"
    return None
