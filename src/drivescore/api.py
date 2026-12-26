"""The prediction service's HTTP API. The contract is openapi.yaml beside this file, written first; the app serves
it at /openapi.json and the tests hold every route and response to it.

    DRIVESCORE_MODELS=models uvicorn drivescore.api:app

Settings (environment):
  DRIVESCORE_MODELS   folder of model versions, with a CURRENT file naming the one in service (default ./models)
  DRIVESCORE_RATE     requests a minute per client before 429 (default 120; 0 turns the limit off)
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import yaml
from fastapi import FastAPI, Path as PathParam, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.exceptions import HTTPException

from .scoring import Model, readings_problem

SPEC_PATH = Path(__file__).with_name("openapi.yaml")
MAX_BODY_BYTES = 4 * 1024 * 1024
PROBLEM = "application/problem+json"

Count = Annotated[float | None, Field(default=None, ge=0)]


class SmartReading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    smart_5_raw: Count
    smart_9_raw: Count
    smart_12_raw: Count
    smart_187_raw: Count
    smart_188_raw: Count
    smart_193_raw: Count
    smart_194_raw: Annotated[float | None, Field(default=None, ge=-40, le=125)]
    smart_197_raw: Count
    smart_198_raw: Count
    smart_199_raw: Count


class DriveInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    serial_number: Annotated[str | None, Field(default=None, max_length=64)]
    model: Annotated[str, Field(min_length=1, max_length=64)]
    capacity_bytes: Annotated[int, Field(ge=1)]
    readings: Annotated[list[SmartReading], Field(min_length=1, max_length=8)]

    @model_validator(mode="after")
    def _window(self):
        problem = readings_problem([r.model_dump() for r in self.readings])
        if problem:
            raise ValueError(problem)
        return self


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    drives: Annotated[list[DriveInput], Field(min_length=1, max_length=1000)]


def load_spec() -> dict:
    """The contract as JSON values (YAML would read the example's dates as date objects)."""
    return json.loads(json.dumps(yaml.safe_load(SPEC_PATH.read_text()), default=str))


def problem(status: int, title: str, detail: str | None = None, **extra) -> JSONResponse:
    body = {"type": "about:blank", "title": title, "status": status}
    if detail:
        body["detail"] = detail
    return JSONResponse(body | extra, status_code=status, media_type=PROBLEM)


def create_app(models_dir: Path | None = None, rate_per_minute: int | None = None) -> FastAPI:
    models_dir = Path(models_dir or os.environ.get("DRIVESCORE_MODELS", "models"))
    rate = int(os.environ.get("DRIVESCORE_RATE", "120")) if rate_per_minute is None else rate_per_minute
    current = (models_dir / "CURRENT").read_text().strip()
    model = Model.load(models_dir / current)
    spec = load_spec()

    app = FastAPI(title=spec["info"]["title"], version=spec["info"]["version"], docs_url="/docs", redoc_url=None)
    app.openapi = lambda: spec          # serve the hand-written contract, not a generated one
    app.state.model = model

    registry = CollectorRegistry()
    requests = Counter("drivescore_requests", "HTTP requests", ["route", "status"], registry=registry)
    latency = Histogram("drivescore_request_seconds", "Request latency", ["route"], registry=registry,
                        buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5))
    scored = Counter("drivescore_drives", "Drives in score requests", ["status"], registry=registry)
    alarms = Counter("drivescore_alarms", "Scored drives by alarm and rule agreement", ["agreement"],
                     registry=registry)
    hits: dict[str, deque] = defaultdict(deque)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        start = time.perf_counter()
        route = request.url.path
        if rate and route.startswith("/v1/"):
            q, now = hits[request.client.host if request.client else "-"], time.monotonic()
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= rate:
                resp = problem(429, "Too many requests", f"limit is {rate} a minute")
                resp.headers["Retry-After"] = str(int(60 - (now - q[0])) + 1)
                requests.labels(route, 429).inc()
                return resp
            q.append(now)
        if int(request.headers.get("content-length") or 0) > MAX_BODY_BYTES:
            requests.labels(route, 413).inc()
            return problem(413, "Request too large", f"the limit is {MAX_BODY_BYTES // 1024 // 1024} MB")
        response = await call_next(request)
        response.headers["X-Model-Version"] = model.version
        scope_route = request.scope.get("route")
        label = scope_route.path if scope_route else "unmatched"
        requests.labels(label, response.status_code).inc()
        latency.labels(label).observe(time.perf_counter() - start)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        errors = [{"path": "/".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
                  for e in exc.errors()]
        return problem(422, "Invalid request", f"{len(errors)} problem(s) in the request", errors=errors)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return problem(exc.status_code, {404: "Not found", 405: "Method not allowed"}.get(exc.status_code, "Error"),
                       str(exc.detail) if exc.detail else None)

    @app.post("/v1/score")
    def score(body: ScoreRequest):
        drives = [d.model_dump() for d in body.drives]
        results = model.score(drives)
        for r in results:
            scored.labels(r["status"]).inc()
            if r["status"] == "scored":
                alarms.labels(r["agreement"]).inc()
        return {"model_version": model.version, "results": results}

    @app.get("/v1/drives/{serial_number}")
    def drive(serial_number: Annotated[str, PathParam(min_length=1, max_length=64)],
              days: Annotated[int, Query(ge=1, le=365)] = 30):
        return problem(503, "No batch yet", "the daily batch has not scored any day yet")

    @app.get("/v1/fleet/alarms")
    def fleet_alarms(date: date | None = None, source: Literal["model", "rule", "both", "either"] = "model",
                     limit: Annotated[int, Query(ge=1, le=1000)] = 100, cursor: str | None = None):
        return problem(503, "No batch yet", "the daily batch has not scored any day yet")

    @app.get("/v1/model")
    def model_card():
        return model.card

    @app.get("/v1/model/promotions")
    def promotions():
        log = models_dir / "promotions.jsonl"
        lines = log.read_text().splitlines() if log.exists() else []
        return {"decisions": [json.loads(x) for x in reversed(lines) if x.strip()]}

    @app.get("/healthz")
    def health():
        return {"status": "ok", "model_version": model.version, "batch_date": None}

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


def __getattr__(name: str):
    # `uvicorn drivescore.api:app` builds the app on first use, so importing the module needs no model
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
