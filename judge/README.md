# Can a language model check the report's wording?

Code checks every number in the report (`scripts/check_claims.py`). It can't tell whether the words around a number are fair: a cause claimed
where there is only a link, or a result stated as certain when it could be chance. This tests whether a free model on one's own computer can.

**Result.** On 56 sentences it had never been tuned on, the judge was right on 50. It caught 26 of 29 sentences changed to say more than the
evidence does, and wrongly flagged 3 of the report's own 27. Calling every sentence fair would have caught none.

| Final test, 56 sentences | Result | 95% interval |
|---|---|---|
| Changed sentences caught | 26 of 29 (90%) | 74% to 96% |
| Report sentences wrongly flagged | 3 of 27 (11%) | 4% to 28% |
| Right answers | 50 of 56 (89%) | 79% to 95% |
| Balanced accuracy (0.50 is guessing) | 0.89 | 0.80 to 0.96 |
| Agreement beyond chance (Cohen's kappa) | 0.79 | |
| Same verdict when asked twice | 47 of 56 (84%) | 72% to 91% |

**What it is good for:** a second reader that points at sentences to look at again. **What it isn't:** a gate that passes or fails a report by
itself. Asked a second time, it caught 24 of 29 and wrongly flagged 4 of 27, so one answer is not the last word.

The three false alarms were checked by hand, and the report was right each time: the judge had misread a row of the table (twice) or not
allowed for rounding. The three it missed claimed a dip that the longer data doesn't show, a cause where there was only a link, and a forecast
stated as certain.

## How it was done

1. **Claims.** `build_claims.py` makes 97 sentences, each with the result rows behind it: 48 from the report, some reworded to stand alone, and
   49 changed on purpose so that the evidence no longer supports them. The changes overstate a cause, certainty, direction, scope, size or term.
   8 more report sentences were left out because the evidence shown couldn't settle them.
2. **Truth.** A changed sentence should be flagged; a report sentence should not. "Flagged" means *not supported* or *can't tell*.
3. **Judge.** The model gets the sentence, the evidence and the [glossary](../docs/glossary.md). It writes what the sentence asserts, what the
   evidence shows and the gap between them, then a verdict.
4. **Tuning.** Four versions of the instructions were compared on 41 sentences, and the best was frozen before the final test (`tuning.json`).

   | Version | Changed caught | False alarms | Balanced accuracy |
   |---|---|---|---|
   | Short instructions | 15 of 20 | 6 of 21 | 0.73 |
   | Step by step | 20 of 20 | 10 of 21 | 0.76 |
   | Step by step, with examples | 19 of 20 | 11 of 21 | 0.71 |
   | **Step by step, reasoning at length first** | 15 of 20 | 0 of 21 | 0.88 |

5. **Final test.** Run once on the other 56, twice per sentence. The first answer is the one scored. `judge.py` refuses to run it again.

A person also labelled the first set of sentences without knowing which were changed. (Those labels are not published here.) On the 30 test sentences whose wording has not changed since,
28 of them changed ones, the person found 22 of 28 and the judge 25 of 28. That is one reader and only 2 unchanged sentences, so it doesn't
show that the judge reads better than people.

## Limits

- The faults were planted by the same AI assistant that built the test. Real mistakes in a report may be harder to see.
- The report's sentences are taken to be fair because they were checked against the results, not because outside readers agreed.
- 56 sentences give wide intervals, and most kinds of fault have fewer than ten examples (`score_test.json`).
- It is one model and one report. A different model or subject needs its own test.
- One of the 112 answers ran past the length limit. It counts as flagged; it was a second answer, so it doesn't affect the scores above.
- The first 21 answers came from an Apple M4 and the rest from a Linux laptop, with the same model file, software version and instructions.

## Run it

```bash
python judge/build_claims.py                    # judge/claims.json, from the report and the results files
llama-server -m Qwen3-8B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 32768 -np 4 --offline
python judge/judge.py ask --part tuning --runs 1 --style stepwise --think
python judge/judge.py score --part test         # the final test's saved answers
```

`python judge/label.py` opens the labelling page, on this computer only (http://127.0.0.1:8766).

Model: Qwen3-8B, Q4_K_M (5.03 GB, Apache 2.0), run by llama.cpp build b13844 on the processor, without a paid service. Nothing is sent to an
outside service.

The recorded answers were made with the glossary as it stood on 30 December 2026, 14 terms. Eleven more were added on 1 January 2027. The
sentences kept their numbers, but one now quotes new figures (50% and 61 days), and the policy and monitoring evidence was updated. Asking
again would send the new versions.
