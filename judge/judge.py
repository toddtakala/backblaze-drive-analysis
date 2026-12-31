"""Ask a local open model whether each claim is supported by its evidence, then measure it against the answer key.

    python judge/judge.py ask --part tuning         # needs llama-server running on this computer (see README.md)
    python judge/judge.py score --part tuning

The key is which sentences were changed on purpose (build_claims.py). The model sees the claim, its evidence and the glossary: never the key.
A claim counts as flagged when the verdict is anything but "supported", because a person would then look at it.
Each claim is asked several times, because the same model can answer differently on another run. The first answer is the one scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import threading
import urllib.request
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from label import LABELS, glossary

HERE = Path(__file__).resolve().parent
PROMPT = """You check sentences from a hard-drive reliability report against the results behind them.

Use only the evidence given. Answer with one of:
- "supported": the evidence shows it, in these words. Small rounding is fine.
- "not supported": the evidence says otherwise, or the sentence claims more than the evidence shows.
- "can't tell": this evidence doesn't settle it either way.

Read the wording strictly. Common faults:
- a cause is claimed where the evidence only shows that two things go together
- something is stated as certain although its interval includes 1 (for a ratio) or 0 (for a difference), or its p is above 0.05
- the sentence says "all", "every" or "always" and the evidence has an exception
- the direction or the size is wrong
- a word is used in another sense than the glossary's

{steps}

Glossary:
{glossary}"""
NO_ANSWER = "no answer"
STEPS = {
    "short": ("First give the reason in one or two sentences, naming the rows you used. Then give the verdict.", ["reason"]),
    "stepwise": ("""Fill in four fields, in this order:
1. "asserts": what the sentence asserts, including any cause, certainty, "all" or direction in its wording.
2. "shows": the exact numbers that bear on it, copied from the evidence. When it counts or compares, go through every row.
3. "gap": anything the sentence asserts that those numbers don't show, or "none". Differences of rounding are not a gap.
4. "verdict": "supported" only if the gap is "none".""", ["asserts", "shows", "gap"]),
}
STEPS["examples"] = (STEPS["stepwise"][0] + """

A sentence may put into words what the numbers show. "Much wider", "the highest" and "about a third" are fair when the numbers bear them out,
even if the evidence never uses those words. Only a real gap counts. Examples, from an invented table of pumps:

Evidence: failure rate against supplier A (95% interval): B 1.20 (0.80 to 1.80); C 0.60 (0.45 to 0.80). Leaks: 2021, 14; 2022, 11; 2023, 17.
- "Supplier C's pumps fail much less often than A's." shows: 0.60 (0.45 to 0.80). gap: none. supported
- "Supplier B shows no clear difference from A." shows: 1.20 (0.80 to 1.80), which includes 1. gap: none. supported
- "The most leaks were found in 2023." shows: 14, 11, 17; the highest is 17, in 2023. gap: none. supported
- "Leaks fell in one of the two years after 2021." shows: 14 to 11 is a fall; 11 to 17 is a rise; one fall. gap: none. supported
- "Supplier B's pumps fail more often than A's." shows: 1.20 (0.80 to 1.80). gap: the interval includes 1, so it could be chance. not supported
- "Switching to supplier C causes fewer failures." shows: 0.60 (0.45 to 0.80). gap: a comparison doesn't show the cause. not supported
- "Leaks rose every year." shows: 14, 11, 17. gap: 2022 was lower than 2021. not supported""", ["asserts", "shows", "gap"])


def shape(style: str) -> dict:
    fields = STEPS[style][1]
    return {"type": "object", "properties": {**{f: {"type": "string"} for f in fields}, "verdict": {"type": "string", "enum": list(LABELS)}}, "required": [*fields, "verdict"], "additionalProperties": False}


def as_text(e: dict) -> str:
    lines = [e["title"], "", "| " + " | ".join(e["columns"]) + " |", "|" + "---|" * len(e["columns"]), *("| " + " | ".join(r) + " |" for r in e["rows"])]
    return "\n".join(lines + (["", e["note"]] if e["note"] else []))


def messages(claim: dict, evidence: dict, style: str = "stepwise") -> list[dict]:
    system = PROMPT.format(steps=STEPS[style][0], glossary="\n".join(f"- {a}: {b} {c}" for a, b, c in glossary()))
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Evidence:\n{as_text(evidence[claim['evidence']])}\n\nSentence:\n{claim['text']}"}]


def ask(url: str, msgs: list[dict], seed: int, temperature: float, style: str = "stepwise", think: bool = False) -> dict:
    body = {"messages": msgs, "seed": seed, "temperature": temperature, "max_tokens": 4000 if think else 1200, "chat_template_kwargs": {"enable_thinking": think},
            "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "schema": shape(style)}}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        choice = json.load(r)["choices"][0]
    return read_answer(choice["message"]["content"], choice.get("finish_reason", ""))


def read_answer(content: str, finish: str = "stop") -> dict:
    """An answer cut off at the length limit, or not one of the three verdicts, is kept as "no answer", so one bad answer doesn't lose the run.
    It counts as flagged, because a person would then have to look."""
    try:
        got = json.loads(content)
        if got.get("verdict") in LABELS:
            return got
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    return {"verdict": NO_ANSWER, "why": finish, "said": str(content)[-500:]}


def kappa(a: list, b: list) -> float:
    """Cohen's kappa: agreement beyond chance. 0 is what chance gives, 1 is perfect."""
    n, ca, cb = len(a), Counter(a), Counter(b)
    seen, chance = sum(x == y for x, y in zip(a, b)) / n, sum(ca[k] * cb[k] for k in ca) / n ** 2
    return float("nan") if chance == 1 else (seen - chance) / (1 - chance)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if not n:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - half), min(1.0, mid + half)]


def share(k: int, n: int) -> dict:
    return {"count": k, "of": n, "share": k / n if n else None, "interval": wilson(k, n)}


def flagged(verdict: str) -> bool:
    return verdict != "supported"


def measure(rows: list[tuple[bool, bool]], seed: int = 1) -> dict:
    """rows: (was the claim changed, was it flagged)."""
    bad, good = [f for c, f in rows if c], [f for c, f in rows if not c]
    fair = lambda b, g: (sum(b) / len(b) + 1 - sum(g) / len(g)) / 2  # noqa: E731
    rng = random.Random(seed)
    boot = sorted(fair(rng.choices(bad, k=len(bad)), rng.choices(good, k=len(good))) for _ in range(4000))
    return {"changed_caught": share(sum(bad), len(bad)), "false_alarms": share(sum(good), len(good)),
            "right_answers": share(sum(c == f for c, f in rows), len(rows)), "kappa": kappa([c for c, _ in rows], [f for _, f in rows]),
            "balanced_accuracy": fair(bad, good), "balanced_accuracy_interval": [boot[100], boot[3899]]}      # 0.5 is what guessing, or always giving one answer, gets


def score(claims: list[dict], answers: dict, labels: dict) -> dict:
    """The first answer is the one scored. The hand labels are a comparison, on the claims whose wording hasn't changed since."""
    rows = [(c, [r["verdict"] for r in answers[str(c["id"])]]) for c in claims]
    is_bad = lambda c: c["truth"] == "not supported"  # noqa: E731
    out = {"claims": len(rows), **measure([(is_bad(c), flagged(v[0])) for c, v in rows]),
           "same_answer_every_run": share(sum(len({flagged(x) for x in v}) == 1 for _, v in rows), len(rows)), "runs": len(rows[0][1]), "no_answer": sum(x == NO_ANSWER for _, v in rows for x in v),
           "verdicts": {truth: dict(Counter(v[0] for c, v in rows if c["truth"] == truth)) for truth in ("supported", "not supported")},
           "caught_by_kind": {k: share(sum(flagged(v[0]) for c, v in rows if c["change"] == k), sum(c["change"] == k for c, _ in rows)) for k in sorted({c["change"] for c, _ in rows if c["change"]})},
           "wrong": [{"id": c["id"], "text": c["text"], "truth": c["truth"], "judge": v[0]} for c, v in rows if flagged(v[0]) != is_bad(c)]}
    both = [(c, v) for c, v in rows if labels.get(str(c["id"]), {}).get("text") == c["text"]]
    if {is_bad(c) for c, _ in both} == {True, False}:
        out["against_hand_labels"] = {"claims": len(both), "judge": measure([(is_bad(c), flagged(v[0])) for c, v in both]), "hand": measure([(is_bad(c), flagged(labels[str(c["id"])]["label"])) for c, _ in both])}
    return out


def collect(jobs: list[tuple[dict, int]], one, partial: Path, version: str, parallel: int = 1, helper=None, helpers: int = 0) -> dict:
    """Ask every (claim, run) and save each answer as it comes, so a run that is stopped goes on from there. An answer given is never asked for again.
    A second computer (`helper`) can take jobs from the end of the list. If it fails, its job goes back and the first computer finishes alone."""
    done = {}
    if partial.exists():
        for row in map(json.loads, partial.read_text().splitlines()):
            if row["version"] != version:
                raise SystemExit(f"{partial} holds answers to other instructions or from another model")
            done[row["id"], row["run"]] = row["answer"]
    lock = threading.Lock()

    left = deque((c, run) for c, run in jobs if (c["id"], run) not in done)

    def save(claim, run, got, by):
        with lock:
            done[claim["id"], run] = got
            with partial.open("a") as f:
                f.write(json.dumps({"version": version, "id": claim["id"], "run": run, "by": by, "answer": got}, ensure_ascii=False) + "\n")
            print(f"{len(done)} of {len(jobs)}", flush=True)

    def work(fn, second):
        while True:
            try:
                job = left.pop() if second else left.popleft()
            except IndexError:
                return
            try:
                got = fn(*job)
            except Exception as e:
                left.append(job)
                if not second:
                    raise
                print(f"second computer stopped: {e!r}", flush=True)
                return
            save(*job, got, 2 if second else 1)

    with ThreadPoolExecutor(parallel + helpers) as pool:
        busy = [pool.submit(work, one, False) for _ in range(parallel)]
        extra = [pool.submit(work, helper, True) for _ in range(helpers)] if helper else []
        for f in busy + extra:
            f.result()
    if left:            # what the second computer gave back after the first had finished
        work(one, False)
    answers = {}
    for c, run in jobs:
        answers.setdefault(str(c["id"]), []).append(done[c["id"], run])
    return answers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("do", choices=["ask", "score"])
    ap.add_argument("--part", choices=["tuning", "test"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--style", choices=list(STEPS), default="stepwise")
    ap.add_argument("--think", action="store_true", help="let the model reason at length first (slow)")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--also", help="address of a second computer with the same model, which takes claims from the end of the list")
    ap.add_argument("--also-parallel", type=int, default=2)
    ap.add_argument("--labels", type=Path, default=HERE / "labels.json")
    ap.add_argument("--answers", type=Path)
    a = ap.parse_args()
    data = json.loads((HERE / "claims.json").read_text())
    claims = [c for c in data["claims"] if c["part"] == a.part]
    answers_file = a.answers or HERE / f"answers_{a.part}.json"
    fingerprint = lambda style, think: hashlib.sha256((PROMPT + json.dumps([STEPS[style], think, glossary()])).encode()).hexdigest()[:12]  # noqa: E731
    if a.do == "ask":
        if a.part == "test" and answers_file.exists():
            raise SystemExit(f"{answers_file} exists. The final test is run once: tuning on it would make its result worthless.")
        with urllib.request.urlopen(a.url + "/v1/models", timeout=10) as r:
            model = Path(json.load(r)["data"][0]["id"]).name
        # The first run has no randomness; the others use the usual setting, to see whether the answer holds.
        # Reasoning at length needs some randomness from the start, or the model can repeat itself without end.
        first, later = (0.6, 0.6) if a.think else (0.0, 0.7)
        ask_at = lambda url: lambda c, run: ask(url, messages(c, data["evidence"], a.style), run, later if run else first, a.style, a.think)  # noqa: E731
        answers = collect([(c, run) for run in range(a.runs) for c in claims], ask_at(a.url), answers_file.with_name(answers_file.name + ".partial"), fingerprint(a.style, a.think) + model, a.parallel,
                          ask_at(a.also) if a.also else None, a.also_parallel if a.also else 0)
        answers_file.write_text(json.dumps({"model": model, "prompt": fingerprint(a.style, a.think), "style": a.style, "think": a.think, "answers": answers}, indent=1, ensure_ascii=False) + "\n")
    else:
        got = json.loads(answers_file.read_text())
        if got["prompt"] != fingerprint(got["style"], got["think"]):
            print("NOTE: the instructions changed after these answers were given")
        out = {"model": got["model"], "part": a.part, "style": got["style"], "think": got["think"], **score(claims, got["answers"], json.loads(a.labels.read_text()) if a.labels.exists() else {})}
        answers_file.with_name(answers_file.name.replace("answers", "score")).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps({k: v for k, v in out.items() if k != "wrong"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
