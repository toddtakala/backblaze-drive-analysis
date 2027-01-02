import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_claims import agrees, check


@pytest.mark.parametrize("printed,value,ok", [("1.41", 1.405, True), ("1.41", 1.404, False), ("2,890", 2890.0, True), ("−0.06", -0.0636, True), ("0.90", 0.896, True), ("seven", 7, True), ("7", 8, False)])
def test_rounding_as_printed(printed, value, ok):
    assert agrees(printed, value) is ok


def test_a_changed_number_a_changed_sentence_and_a_wrong_quote_are_all_caught():
    text = "The rate is\n1.41 % in 9 years."
    ok, changed, gone, absent = check([("ok", "rate is 1.41 %", [("1.41", "x")]), ("changed", "in 9 years", [("9", "x")]), ("gone", "rate was 1.41 %", [("1.41", "x")]),
                                       ("absent", "in 9 years", [("1.41", "x")])], text, {"x": 1.4102})
    assert not ok["problems"]
    assert "source gives" in changed["problems"][0]
    assert gone["problems"] == ["the report no longer says this"]
    assert "not in the text" in absent["problems"][0]


def test_the_report_and_the_readme_match_the_results_files():
    from check_claims import CLAIMS, ONE_YEAR_CLAIMS, README_CLAIMS, ROOT, sources

    names = sources(ROOT / "reports")
    for claims, path in ((CLAIMS, ROOT / "reports" / "FULL_HISTORY.md"), (README_CLAIMS, ROOT / "README.md"),
                         (ONE_YEAR_CLAIMS, ROOT / "docs" / "one-year-study.md")):
        bad = [(c["id"], c["problems"]) for c in check(claims, path.read_text(), names) if c["problems"]]
        assert not bad, f"{path.name}: {bad}"
