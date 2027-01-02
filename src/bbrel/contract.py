"""The agreement with the data engineering project, which makes the files this study reads.

data_contract.json is a copy of the contract kept there (src/bbde/contract.json). It fixes the files, their columns and types, and what the
words mean: which drives count, where a drive's record ends, when the alarm is on. `bbrel.paths.DATA` calls `require`, so a script can't open
files that were made under another contract, were changed since, or give another answer to the alarm rule.

    python -m bbrel.contract <export folder>     # the same checks, and every file's checksum (reads all of it)
"""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import duckdb

from .alarms import RULE_IN_USE

FILE = Path(__file__).with_name("data_contract.json")
TYPES = {"DATE": "date", "VARCHAR": "string", "BIGINT": "bigint", "INTEGER": "int", "BOOLEAN": "boolean", "DOUBLE": "double"}


class Broken(RuntimeError):
    pass


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def problems(folder: Path, whole: bool = False) -> list[str]:
    """Every way the files in `folder` break the contract. Empty if they keep it. whole: read each file's checksum too."""
    if not (folder / "export.json").exists():
        return ["there is no export.json: the data engineering project didn't make these files"]
    info, spec = json.loads((folder / "export.json").read_text()), json.loads(FILE.read_text())
    if info.get("contract_sha256") != checksum(FILE):
        return [f"they were made under version {info.get('contract_version', 'none')} of the contract, and this study has version {spec['version']} "
                "(or one of the two copies was edited alone)"]
    found = []
    for name, want in spec["files"].items():
        path, said = folder / f"{name}.parquet", info["files"][f"{name}.parquet"]
        if not path.exists():
            found.append(f"{path.name} is missing")
            continue
        got = {c: TYPES.get(t, t) for c, t, *_ in duckdb.sql(f"DESCRIBE SELECT * FROM '{path}'").fetchall()}
        found += [f"{path.name}: {c} should be {want['columns'].get(c, 'absent')} and is {got.get(c, 'absent')}"
                  for c in sorted(got.keys() | want["columns"].keys()) if got.get(c) != want["columns"].get(c)]
        if path.stat().st_size != said["bytes"] or (whole and checksum(path) != said["sha256"]):
            found.append(f"{path.name} was changed after the export")
    if not found:
        alarmed = duckdb.sql(f"""SELECT count(*) FROM '{folder / 'drive_days.parquet'}' JOIN (SELECT serial_number FROM '{folder / 'drives.parquet'}' WHERE NOT event)
                                 USING (serial_number) WHERE date = DATE '{info['last_day']}' AND {RULE_IN_USE}""").fetchall()[0][0]
        if alarmed != info["alarm_on"]:
            found.append(f"the alarm is on for {alarmed:,} drives by this study's rule and for {info['alarm_on']:,} by the pipeline's")
    return found


@lru_cache
def require(folder: Path) -> Path:
    """The folder, if its files keep the contract. Says which drives the export left out."""
    found = problems(folder)
    if found:
        raise Broken(f"The files in {folder} can't be used: " + "; ".join(found) + ".\nMake them with `docker compose run --rm pipeline export` in the "
                     "data engineering project and set BBREL_DATA to the folder it writes. For files made before the contract, to repeat or score "
                     "published work only, set BBREL_BEFORE_CONTRACT=1.")
    for m in json.loads((folder / "export.json").read_text())["left_out"]:
        print(f"Left out, maker not known: {m['model']} ({m['manufacturer']}), {m['drive_days']:,} drive days, {m['failures']:,} failures", file=sys.stderr)
    return folder


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    bad = problems(folder, whole=True)
    print("\n".join(bad) if bad else f"{folder} keeps the contract")
    sys.exit(bool(bad))
