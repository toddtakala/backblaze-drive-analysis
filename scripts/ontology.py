"""The study as an ontology: build its facts, check them, ask it questions, and draw the answers.

    python scripts/ontology.py                # all of it: build, check, run every query, draw figures 83-87
    python scripts/ontology.py build          # ontology/build/facts.ttl from the study's tables, and all.nt with everything in it
    python scripts/ontology.py check          # Turtle syntax, then the SHACL rules in ontology/shapes.ttl
    python scripts/ontology.py serve          # keep Apache Jena Fuseki running, for your own queries

Fuseki 6 (https://jena.apache.org/download/, Apache 2.0) needs Java 21. Set FUSEKI_HOME to its folder, and JAVA if `java` isn't
the right one. The server answers on this computer only (--localhost), holds the data in memory and accepts no updates.

Figures are drawn only from what the .rq files in ontology/queries return, so a figure can't differ from its query. The answers are
saved as reports/tables/ontology_*.csv. tests/test_ontology.py checks them against the study's own tables.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bbrel.paths import TABLES  # noqa: E402

HERE = ROOT / "ontology"
BUILD = HERE / "build"
HAND_WRITTEN = [HERE / "ontology.ttl", HERE / "fmea.ttl"]
NS = "https://github.com/toddtakala/backblaze-drive-analysis/blob/main/ontology/ontology.ttl#"
FACTS = NS.replace("ontology.ttl#", "facts/")
PREFIXES = f"""@prefix : <{NS}> .
@prefix f: <{FACTS}> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
START, END = "2023-07-01", "2026-09-30"          # locations are known from START; END is the last day of the data
READING_IRI = {"reallocated_sectors": ":Smart5", "reported_uncorrectable": ":Smart187", "pending_sectors": ":Smart197",
               "offline_uncorrectable": ":Smart198"}
ROW_IRI = {"G17+3-a": "G1", "G17+3-b": "G2", "G8+2-a": "G3", "G8+2-b": "G4"}      # the README's short names for the group rows


# ---- facts ------------------------------------------------------------------------------------------------------------------------
def iri(*parts) -> str:
    return f"<{FACTS}{'/'.join(urllib.parse.quote(str(p), safe='') for p in parts)}>"


def text(s) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def number(x, digits: int = 4) -> str:
    return f'"{float(x):.{digits}f}"^^xsd:decimal'


def date(d) -> str:
    return f'"{d}"^^xsd:date'


def yes(b) -> str:
    return "true" if b else "false"


def models(tables: Path) -> list[str]:
    """Every current model, with its failure rate, alarms and age pattern where the study has them (small models have none)."""
    afr = pd.read_csv(tables / "afr_by_model.csv")
    small = pd.read_csv(tables / "afr_by_study_year_model.csv").drop_duplicates("model").set_index("model").manufacturer.drop(afr.model)
    catch = pd.read_csv(tables / "cm_catch_by_model.csv").set_index("model")
    pattern = pd.read_csv(tables / "weibull_by_model.csv").set_index("model").regime.map(
        lambda s: "constant" if s.startswith("random") else s.split(" (")[0])
    out = [f"{iri('maker', m)} a :Maker ; rdfs:label {text(m)} ." for m in sorted(afr.manufacturer.unique())]
    for r in afr.itertuples():
        line = (f"{iri('model', r.model)} a :DriveModel ; rdfs:label {text(r.model)} ; :madeBy {iri('maker', r.manufacturer)} ; "
                f":capacityTB {number(r.capacity_tb, 1)} ; :drives {r.drives} ; :driveDays {r.drive_days} ; :failures {int(r.failures)} ; "
                f":afr {number(r.afr_pct)} ; :afrLow {number(r.afr_lo)} ; :afrHigh {number(r.afr_hi)}")
        if r.model in catch.index:
            line += f" ; :shareAlarmed {number(catch.catch[r.model])} ; :shareSilent {number(catch.silent_share[r.model])}"
        if r.model in pattern.index:
            line += f" ; :agePattern {text(pattern[r.model])}"
        out.append(line + " .")
    return out + [f"{iri('model', m)} a :DriveModel ; rdfs:label {text(m)} ; :madeBy {iri('maker', maker)} ." for m, maker in small.items()]


def yearly(tables: Path) -> list[str]:
    y = pd.read_csv(tables / "afr_by_study_year_model.csv")
    return [f"{iri('rate', r.model, r.study_year)} a :YearRate ; :rateOf {iri('model', r.model)} ; :studyYear {text(r.label)} ; "
            f":driveDays {int(r.drive_days)} ; :failures {int(r.failures)} ; :afr {number(r.afr_pct)} ; :afrLow {number(r.afr_lo)} ; "
            f":afrHigh {number(r.afr_hi)} ." for r in y.itertuples()]


def readings(tables: Path) -> list[str]:
    t = pd.read_csv(tables / "smart_readings_by_maker.csv")
    return [f"{iri('coverage', r['manufacturer'], c)} a :ReadingCoverage ; :coverageBy {iri('maker', r['manufacturer'])} ; "
            f":coverageOf {name} ; :shareOfDrives {number(r[c])} ." for _, r in t.iterrows() for c, name in READING_IRI.items()]


def ratings(tables: Path) -> list[str]:
    """Drive rows from the FMEA; group rows from its rescoring on measured rebuild times and unreadable sectors, not the datasheet's."""
    t = pd.read_csv(tables / "fmea_worksheet.csv")
    t = pd.concat([t[t.focus == "drive"], pd.read_csv(tables / "fmea_worksheet_measured.csv")])
    return [f":{ROW_IRI.get(r.id, r.id)} :severity {r.S} ; :frequency {r.F} ; :monitoring {r.M} ; :shareCaughtInTime {number(r.monitored)} ."
            for r in t.itertuples()]


def places_and_stays(tables: Path) -> list[str]:
    """The slots with three or more failures: where they are, the drives that sat in them, and each change of drive."""
    s = pd.read_csv(tables / "ontology_slot_stays.csv", dtype=str).sort_values(
        ["datacenter", "vault", "pod", "slot", "first_day", "last_day"], key=lambda c: c.astype(int) if c.name in ("vault", "pod", "slot") else c)
    levels = [("Datacenter", ["datacenter"]), ("Cluster", ["datacenter", "cluster"]), ("Vault", ["datacenter", "vault"]),
              ("Pod", ["datacenter", "vault", "pod"]), ("Slot", ["datacenter", "vault", "pod", "slot"])]
    out = [f"{iri('fleet')} a :Fleet ; rdfs:label \"Backblaze\" ."]
    parent = {"Datacenter": lambda r: iri("fleet")}
    for (up, up_key), (kind, _) in zip(levels, levels[1:]):
        parent[kind] = lambda r, up=up, up_key=up_key: iri(up.lower(), *(r[k] for k in up_key))
    for kind, key in levels:
        for _, r in s.drop_duplicates(key + (["cluster"] if kind == "Vault" else [])).iterrows():
            label = r["datacenter"] if kind == "Datacenter" else f"{r['datacenter']}, cluster {r['cluster']}" if kind == "Cluster" else \
                ", ".join([r["datacenter"]] + [f"{k} {r[k]}" for k in key[1:]])
            out.append(f"{iri(kind.lower(), *(r[k] for k in key))} a :{kind} ; rdfs:label {text(label)} ; :isPartOf {parent[kind](r)} .")
    for _, r in s.drop_duplicates(["serial_number", "model"]).iterrows():
        out.append(f"{iri('drive', r['model'], r['serial_number'])} a :Drive ; rdfs:label {text(r['serial_number'])} ; :isOfModel {iri('model', r['model'])} .")
    for key, group in s.groupby(["datacenter", "vault", "pod", "slot"], sort=False):
        before = None
        for n, (_, r) in enumerate(group.iterrows(), 1):
            stay, failed = iri("stay", *key, n), isinstance(r["fail_day"], str)
            out.append(f"{stay} a :Stay ; :inSlot {iri('slot', *key)} ; :ofDrive {iri('drive', r['model'], r['serial_number'])} ; "
                       f":firstSeenOn {date(r['first_day'])} ; :lastSeenOn {date(r['last_day'])} ; :startKnown {yes(r['first_day'] > START)} ; "
                       f":endedInFailure {yes(failed)} ; :stillInPlace {yes(not failed and r['last_day'] == END)} .")
            if before is not None and r["last_day"] < before[1]:
                continue          # logged there while another drive still was (one drive, one day): a stay, but not a replacement
            if before is not None:
                gap = (pd.Timestamp(r["first_day"]) - pd.Timestamp(before[1])).days
                out.append(f"{iri('replacement', *key, n - 1)} a :Replacement ; :drivesOut {before[0]} ; :drivesIn {stay} ; :gapDays {gap} .")
            before = (stay, r["last_day"])
    return out


def facts(tables: Path = TABLES) -> str:
    parts = [("Models", models), ("Yearly rates", yearly), ("Readings", readings), ("FMEA ratings", ratings), ("Slots", places_and_stays)]
    return PREFIXES + "".join(f"\n# {name}\n" + "\n".join(make(tables)) + "\n" for name, make in parts)


# ---- Fuseki -----------------------------------------------------------------------------------------------------------------------
def fuseki() -> tuple[str, Path] | None:
    """Java and Fuseki's jar, or None when they aren't here."""
    home = os.environ.get("FUSEKI_HOME")
    found = [Path(home)] if home else sorted(d for d in (Path.home() / ".local/opt").glob("apache-jena-fuseki-*") if d.is_dir())
    jar = found[-1] / "fuseki-server.jar" if found else None
    brew = Path("/opt/homebrew/opt/openjdk@21/bin/java")
    java = os.environ.get("JAVA") or (str(brew) if brew.exists() else shutil.which("java"))
    return (java, jar) if java and jar and jar.exists() else None


def tool(name: str, *args) -> subprocess.CompletedProcess:
    have = fuseki()
    if not have:
        sys.exit("Apache Jena Fuseki or Java 21 wasn't found: see the top of scripts/ontology.py")
    return subprocess.run([have[0], "-cp", str(have[1]), name, *map(str, args)], capture_output=True, text=True)


def build() -> Path:
    BUILD.mkdir(exist_ok=True)
    (BUILD / "facts.ttl").write_text(facts())
    everything = BUILD / "all.nt"
    merged = tool("riotcmd.riot", "--output=ntriples", *HAND_WRITTEN, BUILD / "facts.ttl")
    if merged.returncode:
        sys.exit(merged.stderr)
    # riot also prints its log here; in N-Triples every line of data starts with < or _:
    everything.write_text("".join(line + "\n" for line in merged.stdout.splitlines() if line.startswith(("<", "_:"))))
    return everything


def broken_rules(data: Path) -> list[str]:
    """The SHACL messages for every rule the data breaks."""
    run = tool("shacl.shacl_validate", "--shapes", HERE / "shapes.ttl", "--data", data)
    if "sh:conforms" not in run.stdout:
        sys.exit(run.stdout + run.stderr)
    if re.search(r"sh:conforms\s+true", run.stdout):
        return []
    return re.findall(r'sh:resultMessage\s+"([^"]*)"', run.stdout) or ["the data breaks a rule"]


@contextlib.contextmanager
def server(data: Path, port: int | None = None):
    """Fuseki on this computer only, in memory, read-only; stopped at the end."""
    java, jar = fuseki() or sys.exit("Fuseki wasn't found")
    if port is None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    run = subprocess.Popen([java, "-jar", str(jar), "--localhost", "--port", str(port), "--file", str(data), "/drives"],
                           cwd=BUILD, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/drives"
    try:
        for _ in range(120):
            with contextlib.suppress(OSError):
                ask(url, "ASK { ?s ?p ?o }")
                break
            if run.poll() is not None:
                sys.exit("Fuseki stopped while starting")
            time.sleep(0.25)
        else:
            sys.exit("Fuseki didn't answer within 30 seconds")
        yield url
    finally:
        run.terminate()
        run.wait(10)


def ask(url: str, query: str) -> pd.DataFrame:
    body = urllib.parse.urlencode({"query": query}).encode()
    want = "application/sparql-results+json" if re.search(r"^\s*ASK", query, re.M) else "text/csv"
    with urllib.request.urlopen(urllib.request.Request(f"{url}/sparql", body, {"Accept": want}), timeout=30) as r:
        answer = r.read().decode()
    return pd.DataFrame() if want != "text/csv" else pd.read_csv(io.StringIO(answer), keep_default_na=False, dtype=str)


def queries() -> dict[str, str]:
    return {p.stem: p.read_text() for p in sorted((HERE / "queries").glob("*.rq"))}


def answers(url: str) -> dict[str, pd.DataFrame]:
    return {name: ask(url, q) for name, q in queries().items()}


# ---- command line -----------------------------------------------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", nargs="?", default="all", choices=["all", "build", "check", "serve"])
    p.add_argument("--port", type=int, default=3031)
    a = p.parse_args()
    data = build()
    broken = broken_rules(data)
    if broken:
        sys.exit("The data breaks these rules:\n  " + "\n  ".join(sorted(set(broken))))
    print(f"{data.relative_to(ROOT)} built; every rule in ontology/shapes.ttl holds")
    if a.step == "serve":
        with server(data, a.port) as url:
            print(f"SPARQL endpoint: {url}/sparql   (this computer only; Ctrl-C stops it)")
            with contextlib.suppress(KeyboardInterrupt):
                while True:
                    time.sleep(3600)
    if a.step == "all":
        with server(data) as url:
            results = answers(url)
        for name, t in results.items():
            t.to_csv(TABLES / f"ontology_{name}.csv", index=False, quoting=csv.QUOTE_MINIMAL)
            print(f"{name}: {len(t)} rows")
        import ontology_figures
        ontology_figures.draw(results)


if __name__ == "__main__":
    main()
