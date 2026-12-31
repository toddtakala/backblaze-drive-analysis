"""The ontology's facts follow its rules, and every query gives the answer the study's own tables give."""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import ontology as onto  # noqa: E402

TABLES = ROOT / "reports" / "tables"
SLOT = ["datacenter", "vault", "pod", "slot"]
needs_fuseki = pytest.mark.skipif(onto.fuseki() is None, reason="needs Apache Jena Fuseki and Java 21")


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def stays():
    s = table("ontology_slot_stays")
    s["place"] = [f"{r.datacenter}, vault {r.vault}, pod {r.pod}, slot {r.slot}" for r in s.itertuples()]
    return s


# ---- without Fuseki ---------------------------------------------------------------------------------------------------------------
def test_every_term_used_is_defined():
    defined = set(re.findall(r"^(:\w+) a ", (onto.HERE / "ontology.ttl").read_text(), re.M))
    named = set(re.findall(r"^(:\w+) a ", (onto.HERE / "fmea.ttl").read_text(), re.M))
    shapes = set(re.findall(r"^(:\w+) a sh:", (onto.HERE / "shapes.ttl").read_text(), re.M))
    texts = [p.read_text() for p in onto.HERE.glob("*.ttl")] + list(onto.queries().values()) + [onto.facts(TABLES)]
    for t in texts:
        t = re.sub(r'"[^"\n]*"|<[^>\n]*>|#[^\n]*', " ", t)
        used = set(re.findall(r"(?<![\w?]):[A-Za-z]\w*", t))
        assert used <= defined | named | shapes, used - defined - named - shapes


def test_stays_hold_every_failure_the_location_study_counted():
    s, bad = stays(), table("location_bad_slots")
    assert s.groupby(SLOT).ngroups == len(bad)
    assert s.fail_day.notna().sum() == bad.O.sum()


def test_a_drive_logged_beside_another_is_not_a_replacement():
    out = onto.facts(TABLES)
    s = stays().sort_values(["first_day", "last_day"])
    inside = sum((g.last_day < g.last_day.cummax()).sum() for _, g in s.groupby(SLOT))
    assert inside == 1
    assert out.count(" a :Replacement ") == len(s) - s.groupby(SLOT).ngroups - inside


# ---- with Fuseki ------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def data(tmp_path_factory):
    onto.BUILD = tmp_path_factory.mktemp("build")
    return onto.build()


@pytest.fixture(scope="module")
def got(data):
    with onto.server(data) as url:
        yield onto.answers(url)


@needs_fuseki
def test_the_rules_hold(data):
    assert onto.broken_rules(data) == []


@needs_fuseki
def test_the_rules_catch_planted_faults(data, tmp_path):
    """Each fault, added to good data, must break exactly the rule meant for it."""
    text, f = data.read_text(), onto.FACTS
    stay = re.search(rf"<({f}stay/[^>]+)> <{re.escape(onto.NS)}inSlot>", text).group(1)
    drive = re.search(rf"<({f}drive/[^>]+)> <{re.escape(onto.NS)}isOfModel>", text).group(1)
    other_slot = [s for s in re.findall(rf"<({f}slot/[^>]+)> <{re.escape(onto.NS)}isPartOf>", text) if s.split("slot/")[1] not in stay][0]
    n, day = onto.NS, "http://www.w3.org/2001/XMLSchema#date"
    faults = {
        "A stay is in exactly one slot.": f"<{stay}> <{n}inSlot> <{other_slot}> .",
        "A drive has exactly one model.": f"<{drive}> <{n}isOfModel> <{f}model/ST24000NM002H> .\n<{drive}> <{n}isOfModel> <{f}model/MG08ACA16TEY> .",
        "A stay starts on or after 2023-07-01 and not after it ends.": f'<{stay}> <{n}firstSeenOn> "2030-01-01"^^<{day}> .',
        "A failure chain has a warning sign, or says why it has none.": f"<{n}D2> <{n}detectedBy> <{n}MediaErrors> .",
        "Severity is 1 to 10.": f'<{n}D1> <{n}severity> "11"^^<http://www.w3.org/2001/XMLSchema#integer> .',
    }
    for rule, triple in faults.items():
        bad = tmp_path / "bad.nt"
        bad.write_text(text + triple + "\n")
        assert set(onto.broken_rules(bad)) == {rule}


@needs_fuseki
def test_the_server_refuses_changes(data):
    import urllib.error
    import urllib.parse
    import urllib.request
    with onto.server(data) as url:
        for path in ("update", ""):
            body = urllib.parse.urlencode({"update": "DELETE WHERE { ?s ?p ?o }"}).encode()
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(f"{url}/{path}", body, timeout=10)
        assert len(onto.ask(url, onto.queries()["2_causes"])) == 9


@needs_fuseki
def test_causes(got):
    t, sheet = got["2_causes"].set_index("row"), table("fmea_worksheet").set_index("id")
    measured = table("fmea_worksheet_measured").set_index("id")
    for row in ("D1", "D2", "D3", "D4", "D5"):
        assert float(t.caught[row]) == pytest.approx(sheet.monitored[row], abs=1e-4)
    for row, name in {v: k for k, v in onto.ROW_IRI.items()}.items():
        assert float(t.caught[row]) == pytest.approx(measured.monitored[name], abs=1e-4)
        assert t.group[row] == measured.focus[name]
    assert t.index[t.sign == ""].tolist() == ["D2"] and t.why["D2"]


@needs_fuseki
def test_levels(got):
    t = got["3_levels"]
    assert t.isa95.tolist() == ["Enterprise", "Site", "Area", "Storage zone", "Storage unit", "Other"]
    s = stays()
    assert t.example.iloc[-1] == s[s.fail_day.notna()].place.value_counts().idxmax()


@needs_fuseki
def test_models(got):
    want = table("afr_by_model").merge(table("cm_catch_by_model")[["model", "catch"]], on="model").sort_values("afr_pct", ascending=False)
    t = got["4_models"]
    assert t.model.tolist() == want.model.tolist()
    assert t.failures.astype(int).tolist() == want.failures.astype(int).tolist()
    assert t.afr.astype(float).to_numpy() == pytest.approx(want.afr_pct.to_numpy(), abs=1e-4)
    assert t.alarmed.astype(float).to_numpy() == pytest.approx(want.catch.to_numpy(), abs=1e-4)


@needs_fuseki
def test_slot_history(got):
    s = stays()
    want = s[s.place == s[s.fail_day.notna()].place.value_counts().idxmax()].sort_values(["first_day", "last_day"])
    t = got["5_slot_history"]
    assert t.drive.tolist() == want.serial_number.tolist() and t["from"].tolist() == want.first_day.tolist() and t.to.tolist() == want.last_day.tolist()
    assert (t.failed == "true").tolist() == want.fail_day.notna().tolist()


@needs_fuseki
def test_slots_not_the_model(got):
    """The location study counts models among all drives of a slot; the query counts them among the ones that failed."""
    s = stays()
    failed = s[s.fail_day.notna()].groupby("place").model.agg(["size", "nunique"])
    failed = failed[failed["size"] >= 4]
    t = got["6_slots_not_the_model"].set_index("place")
    assert t.failures.astype(int).to_dict() == failed["size"].to_dict() and t.models.astype(int).to_dict() == failed["nunique"].to_dict()
    assert len(t) == (table("location_bad_slots").O >= 4).sum()


@needs_fuseki
def test_blind_spots(got):
    r = table("smart_readings_by_maker").set_index("manufacturer").stack()
    r = r[(r < 0.99)]
    assert len(got["7_blind_spots"]) == len(r)
    assert set(got["7_blind_spots"].maker[got["7_blind_spots"].number == "187"]) == {"HGST", "Toshiba", "WDC"}


@needs_fuseki
def test_wearing_out_unseen(got):
    w, c = table("weibull_by_model"), table("cm_catch_by_model").set_index("model").catch
    wear = [m for m in w[w.regime.str.startswith("wear-out")].model if c.get(m, 1) < 0.5]
    assert set(got["8_wearing_out_unseen"].model) == set(wear)


@needs_fuseki
def test_saved_answers_are_current(got):
    for name, t in got.items():
        saved = pd.read_csv(TABLES / f"ontology_{name}.csv", dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(saved, t)
