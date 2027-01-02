"""The claim judge: the claims match the report, the labeling page gives nothing away, and the scoring is right."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "judge"))
import build_claims  # noqa: E402
import judge  # noqa: E402
import label  # noqa: E402

DATA = json.loads((ROOT / "judge/claims.json").read_text())


def test_claims_and_evidence_are_current():
    assert build_claims.build() == DATA["claims"] and build_claims.evidence() == DATA["evidence"]
    assert len({c["text"] for c in DATA["claims"]}) == len(DATA["claims"]) and set(DATA["evidence"]) == {c["evidence"] for c in DATA["claims"]}
    assert all(len(r) == len(e["columns"]) for e in DATA["evidence"].values() for r in e["rows"])


def call(url, body=None, **headers):
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


def test_labeling_page(tmp_path):
    s = label.serve(0, ROOT / "judge/claims.json", tmp_path / "labels.json")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    try:
        got = call(url + "/data")
        assert all(set(c) == {"id", "text", "evidence"} for c in got["data"]["claims"]) and len(got["data"]["glossary"]) == 25
        call(url + "/label", {"id": 7, "label": "supported", "note": "ok"})
        call(url + "/label", {"id": 7, "label": "can't tell"})
        assert json.loads((tmp_path / "labels.json").read_text()) == {"7": {"label": "can't tell", "note": "", "text": next(c["text"] for c in DATA["claims"] if c["id"] == 7)}}
        for bad, headers in (({"id": 7, "label": "maybe"}, {}), ({"id": 999, "label": "supported"}, {}), ({"id": 7, "label": "supported"}, {"Host": "evil.example"}), ({"id": 7, "label": "supported"}, {"Content-Type": "text/plain"})):
            with pytest.raises(urllib.error.HTTPError):
                call(url + "/label", bad, **headers)
    finally:
        s.shutdown()


def test_model_never_sees_the_answer():
    changed = next(c for c in DATA["claims"] if c["change"])
    for style in judge.STEPS:
        sent = json.dumps(judge.messages(changed, DATA["evidence"], style), ensure_ascii=False)
        assert changed["text"] in sent and changed["original"] not in sent and '"change"' not in sent and "truth" not in sent


def test_ask_reads_a_verdict_and_marks_anything_else():
    replies = iter(['{"reason": "row 1", "verdict": "supported"}', '{"reason": "", "verdict": "yes"}'])

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"message": {"content": next(replies)}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    assert judge.ask(url, [], 0, 0)["verdict"] == "supported"
    assert judge.ask(url, [], 0, 0)["verdict"] == judge.NO_ANSWER
    s.shutdown()


def test_a_stopped_run_goes_on_where_it_stopped(tmp_path):
    jobs, asked, partial = [({"id": i}, run) for run in range(2) for i in (1, 2)], [], tmp_path / "a.partial"

    def one(claim, run):
        asked.append((claim["id"], run))
        if len(asked) == 3:
            raise TimeoutError
        return {"verdict": f"{claim['id']}-{run}"}
    with pytest.raises(TimeoutError):
        judge.collect(jobs, one, partial, "v1")
    kept = len(partial.read_text().splitlines())
    answers = judge.collect(jobs, one, partial, "v1")
    assert kept >= 2 and len(asked) == 5                                              # only the one that failed is asked twice
    assert answers == {"1": [{"verdict": "1-0"}, {"verdict": "1-1"}], "2": [{"verdict": "2-0"}, {"verdict": "2-1"}]}
    with pytest.raises(SystemExit):
        judge.collect(jobs, one, partial, "v2")


def test_scoring_by_hand():
    y, n = "supported", "not supported"
    claims = [{"id": i, "text": str(i), "change": "cause" if i > 6 else "", "truth": n if i > 6 else y} for i in range(1, 11)]
    model = [y] * 5 + [n] + [n, n, "can't tell", y]
    answers = {str(i): [{"verdict": m}, {"verdict": y}] for i, m in enumerate(model, 1)}
    labels = {str(i): {"label": y, "text": str(i)} for i in range(1, 11)}
    s = judge.score(claims, answers, labels)
    assert (s["changed_caught"]["count"], s["changed_caught"]["of"]) == (3, 4) and (s["false_alarms"]["count"], s["false_alarms"]["of"]) == (1, 6)
    assert s["balanced_accuracy"] == pytest.approx((3 / 4 + 5 / 6) / 2) and s["kappa"] == pytest.approx((.8 - .52) / .48)      # chance: .6 × .6 + .4 × .4
    assert s["balanced_accuracy_interval"][0] < s["balanced_accuracy"] < s["balanced_accuracy_interval"][1] and [w["id"] for w in s["wrong"]] == [6, 10]
    assert s["same_answer_every_run"]["count"] == 6 and s["verdicts"][n] == {n: 2, "can't tell": 1, y: 1}
    assert s["against_hand_labels"]["hand"]["balanced_accuracy"] == .5                  # always "supported" is no better than guessing
    labels["1"]["text"] = labels["10"]["text"] = "worded differently then"
    assert judge.score(claims, answers, labels)["against_hand_labels"]["claims"] == 8


def test_a_second_computer_takes_from_the_end_and_may_fail(tmp_path):
    import time
    jobs = [({"id": i}, run) for run in range(2) for i in range(1, 7)]
    seen = {1: [], 2: []}

    def machine(n, fails_at=None):
        def one(claim, run):
            time.sleep(.005)
            if fails_at and len(seen[n]) == fails_at:
                raise ConnectionError
            seen[n].append((claim["id"], run))
            return {"verdict": "supported"}
        return one
    answers = judge.collect(jobs, machine(1), tmp_path / "a", "v", 1, machine(2), 1)
    assert sorted(seen[1] + seen[2]) == sorted((c["id"], r) for c, r in jobs) and seen[1][0] == (1, 0) and seen[2][0] == (6, 1)
    assert all(len(v) == 2 for v in answers.values())
    seen = {1: [], 2: []}
    judge.collect(jobs, machine(1), tmp_path / "b", "v", 1, machine(2, fails_at=2), 1)
    assert len(seen[2]) == 2 and len(seen[1]) == 10                                   # the job it dropped was not lost


def test_an_answer_cut_off_is_kept_and_flagged():
    assert judge.read_answer('{"reason": "x", "verdict": "supported"}')["verdict"] == "supported"
    for bad in ('{"asserts": "Each year', "", '{"verdict": "maybe"}', "[]"):
        got = judge.read_answer(bad, "length")
        assert got["verdict"] == judge.NO_ANSWER and got["why"] == "length" and judge.flagged(got["verdict"])


def test_wilson_and_kappa():
    assert judge.wilson(1, 10) == pytest.approx([.0179, .4042], abs=1e-3)
    assert judge.kappa(["a", "b"], ["a", "b"]) == 1 and judge.kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0
