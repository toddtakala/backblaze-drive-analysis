"""The fishbone's judgments are tied to the results they rest on."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cause_diagram as cd  # noqa: E402

R = lambda rr, lo=None, hi=None: {"rr": rr, "lo": lo or rr / 1.4, "hi": hi or rr * 1.4}  # noqa: E731


def made_up():
    return {"all": R(4.0), "no_pod_term": R(5.0), "left": R(1.8, 0.8, 4.0), "left_failures": 8, "without_bad": R(3.1), "bad": 42, "bad_expected": 17.0,
            "worst": 12, "worst_mixed": 11, "position": {"est": 1.14}, "pulled": R(2.9), "not_pulled": R(6.3), "first_month": R(13.0),
            "tests": {k: {"verdict": v, "ratio_without": 3.3, "ratio_with": 2.4, "above_pod": {"after a failure": -0.6},
                               "median_share_of_capacity_written": {"after a failure": 0.5, "refresh or new pod": 0.08},
                               "share_with_new_errors": {"after a failure": 0.003, "refresh or new pod": 0.0004}} for k, v in cd.TESTED.items()},
            "verdicts_from_day_30": dict(cd.TESTED)}


def test_every_cause_has_a_known_status_some_evidence_and_a_next_step():
    rows = cd.causes(made_up())
    assert len({r["cause"] for r in rows}) == len(rows)
    for r in rows:
        assert r["status"] in cd.STATUS and r["evidence"] and r["what_would_settle_it"]


def test_only_the_slot_and_the_pod_count_as_supported():
    assert [r["cause"] for r in cd.causes(made_up()) if r["status"] == "supported"] == ["A fault that stays in the slot", "Something the whole pod shares"]


def test_results_that_support_the_diagram_pass():
    cd.check(made_up())


@pytest.mark.parametrize("change, broken", [({"bad": 18}, "more slots fail repeatedly"), ({"all": R(1.2, 0.8, 1.6)}, "replacements after a failure"),
                                            ({"pulled": R(7.0)}, "early pulls"), ({"verdicts_from_day_30": cd.TESTED | {"heat": "supported"}}, "same verdicts")])
def test_a_result_that_no_longer_supports_it_stops_the_script(change, broken):
    with pytest.raises(SystemExit, match=broken):
        cd.check(made_up() | change)
