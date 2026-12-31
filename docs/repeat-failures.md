# Why does a slot's next drive fail so often?

The data points at the slot, not the drive, but can't say which part of it is at fault. This page sorts the possible causes in an Ishikawa
(fishbone) diagram and says how each could be settled.

**The problem.** A new drive put into a failed drive's slot fails **4.0 times** as often (2.9 to 5.6) as a new drive in a new pod.
[`location.md`](location.md) has the measurement.

![Possible causes of repeat failures](../reports/figures/82_repeat_failure_causes.png)

**How to read it.** A fishbone lists what *could* cause a problem, so it can hold causes the data can't test, as long as each says so. The
causes and their marks are a judgment call. The numbers are read from the study's results.

## What the data says

- **The slot is the best-supported cause.** 42 slots had three or more failures, and chance would give 17. In 11 of the 12 worst, different drive
  models failed in turn. It isn't the whole story: without those 42 slots, the ratio is still 3.1 (2.2 to 4.3).
- **The pod explains part of it.** Before allowing for how the rest of the pod does, the ratio is 5.0.
- **The fault may outlive the swap.** The ratio is 2.9 after a drive pulled early on a warning, and 6.3 after any other failure. A drive that goes
  silent because of its slot would look just like this.
- **The first month is the worst,** at 13.3 times. A fault left in the slot, rough handling and the heavy writing of a rebuild would all do that, so
  it doesn't choose between them.
- **The drive model and the slot's place in the pod don't explain it.** Models are compared with themselves, and the last quarter of slots fails
  only 1.14 times as often as the first.

## Four causes tested

If a cause explains the repeat failures, the ratio should fall toward 1 once drives are compared with that cause held equal. Each reading
comes from a drive's first 7 days in the slot, and only failures from day 7 on count, so a reading can't be a sign of a failure already under
way. That leaves out 21 of the 165 failures and starts the ratio at 3.3 instead of 4.0. The rules were written down before the first run.

| Cause | Ratio without it | With it held equal | Share explained (95% range) | Result |
|---|---|---|---|---|
| Heat | 3.3 | 3.3 | 1% (-5 to 6%) | Doesn't explain it |
| Errors on the data link | 3.3 | 3.3 | 0% (-1 to 6%) | Doesn't explain it |
| A bad batch | 3.3 | 2.4 | 26% (-9 to 89%) | Can't tell |
| Filling the new drive at once | 3.9 | 3.1 | 18% (-52 to 115%) | Can't tell |

- **Heat.** These drives ran 0.6 °C *cooler* than the rest of their pod.
- **Errors on the data link** (interface CRC errors and command timeouts) are rare: of the replacements that got through their first week, 0.3% had logged
  new ones (14 of 5,380). In new pods it was 0.02% (35 of 142,134), about 11 times rarer. Drives with them failed 9 times as often later, but on
  only 7 failures. So a bad link may matter in a few slots, but too few to matter for the ratio. Power faults and worn contacts leave no reading.
- **A bad batch.** Batches are guessed from the model and the first four characters of the serial number, since lot numbers aren't published. Only a third
  of the replacements share a batch with drives in new pods, and those had 34 of the 144 failures, too few to decide. Within the same batch, replacements still
  fail 2.4 times as often (1.1 to 3.8).
- **Filling the new drive at once.** A replacement gets half its capacity written in its first week, against 8% for a drive in a new pod. Hardly any new-pod
  drive is filled that fast, so there is little to compare with. Only the 29 models that report it are in this row.

Taking readings from the first 30 days, and failures after that, gives the same four results. `scripts/repeat_failure_tests.py` runs the tests.

## What would settle it

| Possible cause | What to do |
|---|---|
| A fault that stays in the slot | Move the drives of the 42 worst slots to other slots, and see whether the failures follow the drive or stay |
| Swapped, but the fault stayed | Test the returned drives: a good drive points to the slot |
| Power, backplane or contacts | Test them at each repeat slot, and record the result |
| Handling, training, slot mix-ups | Record who swapped which drive, when and why |
| A bad batch | Build dates or lot numbers, which aren't published |
| Filling the new drive at once | Refill some replacements slowly, and compare |

The full list is in `reports/tables/repeat_failure_causes.csv`. `scripts/cause_diagram.py` draws the diagram, and stops if new results no longer
support one of its marks.
