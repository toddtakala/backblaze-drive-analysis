import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from drivescore.api import create_app, load_spec

ROOT = Path(__file__).parents[2]
MODELS = ROOT / "models"
SPEC = load_spec()
CASES = json.loads((Path(__file__).parent / "fixtures/skew_cases.json").read_text())


@pytest.fixture(scope="session")
def client():
    return TestClient(create_app(MODELS, rate_per_minute=0))


@pytest.fixture
def example():
    op = SPEC["paths"]["/v1/score"]["post"]
    return copy.deepcopy(op["requestBody"]["content"]["application/json"]["example"])


def schema_validator(ref: str) -> Draft202012Validator:
    """A JSON Schema validator for a component of the contract; its $refs resolve inside the spec."""
    return Draft202012Validator({**SPEC, "$ref": ref})


def response_schema(path: str, method: str, status: int) -> tuple[str, str | None]:
    """(media type, $ref) the contract declares for a response."""
    r = SPEC["paths"][path][method]["responses"][str(status)]
    if "$ref" in r:
        r = SPEC["components"]["responses"][r["$ref"].rsplit("/", 1)[1]]
    (media, body), = r["content"].items()
    return media, body["schema"].get("$ref")
