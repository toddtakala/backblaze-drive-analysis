# Where drives sit: common-cause failures in the vault, and the pod slot as a repairable system

Since mid-2023 Drive Stats says where each drive sits: its vault, pod and slot. A Backblaze Vault is 20 storage
pods; a file's 17+3 erasure-coded shards go to one drive in each pod, and the 20 drives that share a slot number
across the vault's pods form a tome. So the tome is the redundancy group, the pod is the shared chassis, power and
backplane, and the slot is the position a replacement drive inherits. The redundancy model so far
(`bbrel.redundancy`) took its correlation from install batches and a fleet-wide cluster, and its rebuild time as a
scenario, because location wasn't available when it was built. This study measures both from location, treats each
slot as a repairable system (does a slot that has had a failure fail again?), and reprices the replacement policies
for what it finds.

Code: `src/bbrel/location.py` (the loader), `scripts/location_study.py` (the study, figures 66 and 67),
`scripts/repair_window.py` (the repair window, figure 68), `scripts/slot_pull_split.py` (pulled or died, figure 70),
`scripts/slot_repricing.py` (the policies repriced, figure 69), `scripts/tome_overlap.py` (the fault tree checked
against the tomes, figure 71) and `scripts/pending_deadline.py` (a repair deadline for pending sectors, figure 72) and `scripts/lse_projection.py`
(the deadline as the fleet ages, figure 73) and `scripts/model_mixing.py` (mixing models across a vault's pods,
figure 76) and `scripts/plan_pricing.py` (the action plan priced per tome, figure 77).
Results: `reports/{location,repair_window,slot_pull_split,slot_repricing,tome_overlap,pending_deadline,lse_projection,model_mixing,plan_pricing}.json` and the
matching `reports/tables/*.csv`.

![Common-cause failures by location](../reports/figures/66_common_cause.png)

## Short answer

- **The tome, the group that matters for data loss, barely shares failures.** When one tome drive fails, another
  fails within 7 days 1.32% of the time. Failing independently at the fleet's average rate, that would be 0.53%;
  most of the gap is which tomes fail at all (1.02% for the same tomes 31 to 180 days apart: they're one drive
  model, often one batch). The short-term dependence beyond that and beyond the fleet-wide clusters is
  κ = 1.12 (0.95 to 1.30), not clearly above none. It multiplies the 17+3 loss rate by κ³ = 1.4 (0.86 to 2.2).
- **Pods fail together, but mostly on paper.** Two drives in the same pod fail on the same day 11 times as often as
  the same pods' background: 713 pairs, against 17 if pods' drives failed independently. The drives in these
  clusters had SMART warnings a week earlier as often as single failures did (77% against 74%), and most reported
  until their failure day. That's flagged drives removed in one visit, not a shared sudden failure, and a pod's
  drives sit in 60 different tomes, so it costs no redundancy.
- **A failed drive is replaced fast.** A new drive starts in the failed drive's slot after a median of 1 day and a
  mean of 3.0 days; 65% within a day, 93% within a week, 99% within 35 days. With a day to fill the new drive, the
  rate of losing a whole tome (four down, at independent rates with κ) is 1.6 × 10⁻⁹ per tome-year: once in about
  36,000 years across the fleet's 17,461 tomes. Stripe loss and the tomes' shared frailty are much more (below).
- **A slot remembers a failure.** A new drive put into the slot of a failed drive fails 4.0 times as often (2.9 to
  5.6) as a new drive installed in a new pod, adjusted for model, datacenter, half-year, time since arrival and the
  rest of the pod's record: 13 times as often in its first 30 days, 2 times after a year. A new drive replacing one
  that left without failing isn't clearly different from the pod fills (1.8×, 0.8 to 4.0).
  The possible causes, and how to settle them, are in [`repeat-failures.md`](repeat-failures.md).
- **Partly a few dozen bad slots.** 42 slots had 3 or more failures in the 39 months, against 17 expected; 12 had 4
  to 7, against 0.6. In 9 of the 12, two to four different drive models failed in turn. Without the 42, the
  replacement excess is still 3.1× (2.2 to 4.3).
- **A SMART pull carries some of it.** A replacement after a drive that was warned and still reporting on its last
  day, the profile of a proactive pull, fails 2.9 times (1.9 to 4.2) as often as a new-pod install; after any other
  failure 6.3 times (4.0 to 9.9). The worst is a drive that was warned and then went silent before it was taken out:
  6.8 times, 22 times in the first 90 days, and its slots are eight times as likely to be bad slots.
- **The replacement policies survive it.** Repricing every policy with those measured ratios, a planned swap's
  replacement at 2.9× and an unplanned failure's at 6.3×, flips no clear comparison between triggers. The SMART rule's
  false alarms cost the most: its saving at 10:1 in the 1-year test falls from 16 points to 10.
- **The fault tree was low by about four.** Tomes had two drives down at once 118 times in 49,578 tome-years,
  against 85 from the tree's own inputs, and three down twice, against 0.32. The tomes share more frailty than an
  install batch: fitted to the count of two down, a variance of 1.09 (0.72 to 1.51) against the batch's 0.49.
- **Survivors carry pending sectors at today's rate, a little above it.** A 17-drive rebuild read after a tome
  failure meets a pending sector 35% of the time (30 to 39%), against the 19% the tree took from the 2015-26
  prevalence. Most of the gap is that pending sectors have grown more common; near a failure, mates have 1.13 times
  (1.07 to 1.19) the same model's rate that day, and pod-mates, which share no data with the failed drive, as much.
  With both measured inputs the tree's top event is 4.6 × 10⁻⁶ per tome-year (2.5 to 7.9): one data-loss event in
  about 12 years across the fleet, not 50.
- **A 30-day repair deadline for pending sectors takes it to 1 in a million.** Repairing every pending sector within
  30 days of its onset leaves a 17-drive rebuild meeting one 7% of the time instead of 35%, and the top event at
  0.96 × 10⁻⁶ (0.5 to 1.8): one event in about 60 years. 31 days is the longest that meets 1 in a million, 38 gets
  back to the tree's 1.2 before the check, and the 63 days the FMEA's rebuild target asks for leaves 1.6 × 10⁻⁶.
- **Smaller effects:** slots 45 to 59 of a 60-slot pod fail 1.14× (1.08 to 1.20) as often as slots 0 to 14, and pods
  differ less than install batches (frailty τ² = 0.27 against 0.49).

**A correction.** The first version of this study, published the same day, keyed vaults on `vault_id` alone. Vault
ids are reused across datacenters (vault 1000 runs in iad1, sac0 and yyz1 at once; 91 of the 273 ids are shared), so
91 "vaults" were two or three physical vaults merged, and their pods looked like 86- and 120-drive pods. Every group
is now keyed on (datacenter, vault_id). κ and the pod clusters barely moved, because the pairs already had to share a
datacenter; the slot results moved a little (3.8× became 3.7×, and the replacements after a failure against after a
drive left 2.3× became 2.2×). Those are that version's numbers; today's are 4.0× and 2.3×.

## The data

`bbrel.location` reads the 13 quarterly archives from Q3 2023, when `pod_slot_num` begins (1 July 2023), to Q3 2026,
and keeps one row per stint: a drive's run of days at one (vault, pod, slot), with its first and last day, the day
it failed, and its power-on hours on its first day there. On the day a drive fails its slot is often blank (6,344 of
14,553 failures); each slotless stint is folded into the same drive's slotted stint at that pod, nearest in time,
which keeps 14,513 failures with a slot. The total matches the main history to within five failures. A vault is
(datacenter, vault_id); the 172 stints without a datacenter take their drive's or their pod's.

On 15 January 2025: 267 vaults, every one of 20 pods; pods of 60 slots (4,705), 26 (520) and 45 (98); a median of 20
drives per tome. The modal drive model holds 94% of a tome, 97% of a pod and 93% of a vault, so location and model go
together and every comparison below holds the model fixed. Over the window: 422,487 drives, 992,000 drive-years.

## Common cause

Pairs of failures of the same model and datacenter, up to 180 days apart, are counted by the days between them (the
lag) and by where the two drives sat:

- **same slot**: consecutive occupants of one position;
- **same tome**: the same slot number in another pod of the vault;
- **same pod**: another slot in the pod;
- **same vault**: elsewhere in the vault;
- **control**: the same model and datacenter in another vault.

A group that fails more than others (one batch, one bad model) has more pairs at every lag. A shared shock, or a
second failure during a rebuild, adds pairs only at short lags. So each group's pairs per lag-day, corrected for the
window's triangle, are divided by the same group's at lags of 31 to 180 days. Intervals come from 500 replicates
resampling vaults.

**Pairs per lag-day ÷ the same group's at 31 to 180 days** (`location_lag_profile.csv`):

| Days apart | Same pod | Same tome | Same vault | Control | Same slot |
|---|---|---|---|---|---|
| 0 | **11.1** | 1.41 | 1.25 | 0.90 | 2.4 |
| 1 | **3.4** | 1.41 | 1.60 | 1.33 | 4.8 |
| 2-3 | 1.95 | 0.99 | 1.29 | 1.16 | 10.9 |
| 4-7 | 1.73 | 1.41 | 1.27 | 1.20 | 3.0 |
| 8-14 | 1.31 | 1.46 | 1.18 | 1.17 | 4.9 |
| 15-30 | 1.19 | 1.33 | 1.13 | 1.12 | 3.4 |

Over lags of 0 to 7 days the ratio is 3.17 (2.84 to 3.55) for the pod, 1.30 (1.11 to 1.51) for the tome, 1.31 for the
vault and 1.17 (1.10 to 1.27) for the control. The control's excess is the fleet's own bursts (the April 2026
cluster among them), which the redundancy model already carries. Over it, the tome's short-term dependence is
**κ = 1.12 (0.95 to 1.30)** and the pod's 2.72 (2.41 to 3.10).

**After a failure, another in the same tome** (`location_second_failure.csv`):

| Within | Observed | Same tomes at 31-180 days | Independent, at the fleet's rate |
|---|---|---|---|
| 1 day | 0.23% | 0.15% | 0.08% |
| 3 days | 0.53% | 0.44% | 0.23% |
| 7 days | 1.32% | 1.02% | 0.53% |
| 14 days | 2.70% | 2.03% | 1.06% |

The 2.5-fold gap to independence at 7 days is mostly heterogeneity: a failure is more likely in a tome of a drive
model that fails often, and its 19 neighbours are that model too. The redundancy study priced that by filling groups
from one model (11 times the expected losses of mixed groups). What is left at short lags is κ.

**Data loss.** In the birth-death chain, κ multiplies every surviving drive's rate while the tome has a failed drive
(`redundancy.loss_rate(..., dependence=κ)`), so the 17+3 loss rate scales by about κ³: 1.4 (0.86 to 2.2). At the
fleet's 1.46% AFR and a 3-day rebuild that is 6.8 × 10⁻¹⁰ losses per tome-year, against 4.9 × 10⁻¹⁰ independent
(`location_data_loss.csv`). Rebuild time (about 340 times between 7 days and 1) and the model mix matter far more,
and the rebuild time is measured below.

**The pod's same-day failures.** 519 pod-days had two failures, 48 had three, and four had four to eight
(`location_pod_events.csv`). Three checks say they are mostly removals batched into one visit:

- 77% of the drives in them had a SMART warning (reallocated, pending, offline-uncorrectable or reported-uncorrectable
  sectors) a week before, against 74% of single failures. A shared sudden cause would leave fewer warned drives.
- 84% reported every day up to their failure day (89% of single failures); 11% were silent for 3 days or more,
  against 6%. A few were dead drives waiting for the visit.
- They fall on weekends no more often than single failures (23%), so the recording follows the same work pattern.

They don't threaten data: the drives of one pod are in 60 different tomes.

## The repair window

![The repair window](../reports/figures/68_repair_window.png)

The redundancy study took the time a tome runs short a drive as a scenario: 1, 3 or 7 days. For every failed drive,
`repair_window.py` finds when a new drive starts reporting in the same (datacenter, vault, pod, slot), allowing it to
start up to 2 days before the failed drive's last day. A failure whose slot gets no new drive in the data (60 of
14,513) is censored where its pod stops reporting or the data ends, and the windows are summarized by Kaplan-Meier,
the mean restricted to a year (`repair_window_km.csv`, `repair_window_groups.csv`).

| | Mean | Median | 90th pct | Within 1 day | Within 7 days |
|---|---|---|---|---|---|
| All failures | **3.0 days** | 1 | 6 | 65% | 93% |
| sac0 / phx1 / sac2 | 2.4 / 2.5 / 2.9 | 1 | 5-6 | 62-66% | 93-95% |
| ams5 / iad1 | 3.4 / 5.7 | 1 | 8 / 15 | 79% / 67% | 89% / 85% |
| Failed in 2023 / 2024 / 2025 / 2026 | 1.8 / 2.4 / 2.1 / 5.3 | 0-1 | 3-16 | 58-76% | 83-99% |
| Failed Fri-Sun / Mon-Thu | 3.0 / 3.0 | 1 | 6 | 64% / 66% | 93% |
| With others in the pod that day / alone | 2.9 / 3.0 | 1 | 5-6 | 72% / 65% | 94% / 93% |

Weekends and batched removals don't slow it. 2026 does: its mean is more than twice the earlier years', with a longer
tail (90th percentile 16 days). Only 29 failed drives were refilled as part of a pod refresh, so the window is a
single replacement's.

**Only the mean matters.** A tome is a finite-source loss system: each drive up for an exponential time at its
failure rate, then down for a window drawn from any distribution. Its stationary distribution, and so the rate at
which a failure finds m drives already down, depends on the window only through its mean (Engset insensitivity; it
holds with κ too, which only makes the failure rate depend on the number down). A simulation at a failure rate high
enough to count the events (20 drives, windows 3.5 days, up 174 days) gives 0.537, 0.097 and 0.0111 failures per
drive-year that find 1, 2 and 3 drives already down with the measured windows, against 0.537, 0.097 and 0.0110 with
exponential windows of the same mean and 0.537, 0.097 and 0.0110 from the formula. The long tail of the measured
windows doesn't change the loss rate beyond what its mean does.

**Loss.** The new drive then has to be filled from the other 19 drives of the tome, which the data doesn't show:
writing a whole 16-24 TB drive at its sustained rate takes about a day at the least. With κ (`repair_window_loss.csv`):

| Degraded time | 17+3 losses per tome-year | Fleet (17,461 tomes): one loss in |
|---|---|---|
| Assumed 1 / 3 / 7 days | 2.5 × 10⁻¹¹ / 6.8 × 10⁻¹⁰ / 8.6 × 10⁻⁹ | 2.3 million / 84,000 / 6,600 years |
| Measured window, 3.0 days, no fill time | 6.7 × 10⁻¹⁰ | 86,000 years |
| Measured window + 1 day fill (4.0 days) | **1.6 × 10⁻⁹ (1.0 to 2.5 with κ's interval)** | **36,000 years** |
| Measured window + 3 days fill (6.0 days) | 5.4 × 10⁻⁹ | 10,600 years |
| iad1's window + 1 day (6.7 days) | 7.5 × 10⁻⁹ | 7,600 years, if the whole fleet were as slow |

The redundancy study's 3-day scenario was close to the measured window but left out the fill. The loss rate grows as
about the cube of the degraded time, so the fill day costs 2.4 times the losses, and a 2026-like window (5.3 days,
plus a day) would cost about 4 times as much as the 4-day case. Backblaze's own durability figure counts more than
drive failures; this is the drive-failure part of it at the fleet's measured rates.

## The slot as a repairable system

![The pod slot as a repairable system](../reports/figures/67_repairable_slot.png)

Every drive that arrives in a slot after the first week is classed by what came before it:

- **after a failure**: the slot's previous drive failed and left at most 60 days before;
- **after a drive left**: the previous drive left without failing, at most 60 days before;
- **refresh or new pod**: 10 or more arrivals in the pod within a week, or the pod's first fill. With vaults keyed by
  datacenter these are almost all first fills of new pods (167,080 of 167,789 arrivals).

Only new drives are compared (under 0.1 years of power-on time at arrival; replacements arrive at a median of
15 hours). A Poisson model of failures per band of days since arrival (0-29, 30-89, 90-364, 365+) adjusts for drive
model, datacenter, half-year of arrival and the log of the rest of the pod's observed ÷ expected failures, with
standard errors clustered by vault (`location_slot_memory.csv`).

| New drives | Arrivals | Failures | AFR, first 30 days | 30-89 days | 90-364 days | 365+ days | Rate ratio vs refresh |
|---|---|---|---|---|---|---|---|
| after a failure | 5,678 | 165 | 9.4% | 4.9% | 1.5% | 1.1% | **4.0 (2.9, 5.6)** |
| after a drive left | 692 | 8 | 1.9% | 1.0% | 1.4% | 0.3% | 1.8 (0.8, 4.0) |
| refresh or new pod | 144,054 | 1,662 | 1.0% | 1.0% | 0.7% | 0.6% | 1 |

- Against the replacements after a drive left, the replacements after a failure fail 2.3 times as often (1.02 to
  5.0, p = 0.05). Both are single installs, and the rest of their pods did alike (observed ÷ expected 1.12 and 1.18),
  so what differs is the slot's last occupant, but on 8 failures that contrast is on the edge.
- Without the pod term the ratio is 5.0 (3.5 to 7.1): the pod explains a little of it.
- The excess is front-loaded: 40 of the 165 failures came in the first 30 days. Split by band, the ratio is 13.3
  (8.4 to 21.2) in the first 30 days, 7.3 (4.7 to 11.4) at 30-89, 3.1 (2.0 to 4.7) at 90-364 and 2.1 (1.3 to 3.3)
  after a year (`slot_repricing.json`).

**Bad slots.** Against a Poisson with each slot's own expected failures (from the model × age-year rates), slots with
one or two failures are as common as expected or less (13,642 and 361, against 13,526 and 468). The tail isn't: 30
slots had three failures (16 expected), 5 had four (0.6), 4 had five, 2 had six and one had seven
(`location_slot_counts.csv`, `location_bad_slots.csv`). In 9 of the 12 with four or more, two to four different drive
models failed in turn, which points to the slot (connector, backplane, power), not the drive. The 42 slots with three
or more hold 42 of the 165 new-replacement failures, from 62 arrivals. Without them the replacement excess is 3.1
(2.2 to 4.3) and the comparison with replacements after a drive left 3.3 (1.2 to 9.2). That check removes slots by
their outcome, so it is a sensitivity check, not an estimate.

**Slot position.** In 60-slot pods, observed ÷ expected by slot number runs from 0.88 to 1.23 (χ² = 88 on 59 degrees
of freedom, p = 0.008). By slots of 15: 0.95, 0.98, 1.04 and 1.08, so slots 45 to 59 fail 1.14 times as often as
slots 0 to 14 (1.08 to 1.20, pods resampled). Drive Stats doesn't say how the numbers map to the chassis, so the
cause (airflow, vibration, cabling) is open.

**Pods.** Among the 2,609 pods expecting two or more failures, the pod frailty is τ² = 0.27 by method of moments,
against 0.49 between install batches on the full history: which batch a drive came in says more about its
failure rate than which pod it sits in. A Laplace trend test on each pod's failure days, on the clock of its own
expected failures (so the drives' ageing is taken out), has a standard deviation of 1.13 across 1,999 pods where a
trendless pod would give 1. 4.3% of pods show a significant rise and 3.4% a significant fall, against 2.5% each by
chance, and the pooled statistic is 3.3. Pods differ in trend as well as in level, with a slight drift upward.

## Pulled or died

![The slot excess by how the previous drive left](../reports/figures/70_slot_pull_split.png)

Drive Stats records a drive pulled on a SMART warning as a failure, so "after a failure" mixes failures with
proactive pulls. The previous drive's own history tells them apart, roughly (`slot_pull_split.py`):

- **pulled**: a SMART warning (reallocated, pending, offline-uncorrectable or reported-uncorrectable sectors above
  zero) in its last 60 days, and a report every day to its failure day: taken out while it still worked;
- **died**: no warning in its last 60 days;
- **warned, silent**: a warning, then two or more days without a report before its failure day: it stopped working
  before it was taken out.

The replacements after each, in the slot model above (`slot_pull_split.csv`):

| Previous drive | New drives | Failures | Rate ratio vs new pod | First 90 days |
|---|---|---|---|---|
| pulled | 3,821 | 97 | **2.8 (1.8, 4.1)** | 4.5 (2.4, 8.6) |
| died | 416 | 8 | 3.8 (1.7, 8.3) | 8.3 (3.3, 21) |
| warned, silent | 1,142 | 60 | **6.8 (4.2, 11.0)** | 22 (14, 36) |
| left without failing | 666 | 8 | 1.6 (0.7, 3.7) | 1.3 (0.3, 5.8) |

- **A pull carries the excess too**, so the slot, not only the failure, is what fails again. Against the deaths a
  pull's replacement is no different (0.73, 0.36 to 1.5), on only 8 failures after deaths; with the warning required
  a week before the failure, 0.94 (0.40 to 2.2).
- **Against every other failure, a pull carries less than half**: 2.9 (1.9 to 4.2) against 6.3 (4.0 to 9.9), a ratio
  of 0.45 (0.28 to 0.74, p = 0.002).
- **Warned, then silent, is the worst**, and 3.6% of those slots are bad slots, against 0.44% after a pull or a
  death. A drive the system stops seeing before it is pulled looks like a slot fault: connector, backplane or power.

## The policies repriced for the slot

![The replacement policies repriced for the slot](../reports/figures/69_slot_repricing.png)

Every policy study priced the drive that goes into a slot as a generic new one, with the fleet's failure rate by age
year: the simulation's replacement curve, the drive-history scoring's H_new, and P_new in the life rule
(`docs/life-threshold.md`). `slot_repricing.py` gives the replacement the excess measured above instead, band by band
in time since arrival, which raises a replacement's chance of failing within a year from 0.9% to 4.0% and within five
years from 6.3% to 14.5%; after a drive left, to 1.6% and 10.9%.

Which replacements carry it: four scenarios, the last from the split above.

- **fresh**: every replacement a generic new drive, as published;
- **every removal**: the excess follows every removal Backblaze would count, failures and alarm swaps alike (the
  slot, not the failure, is what fails again);
- **failures only**: it follows only unplanned failures, and a drive swapped on an alarm is replaced like one that
  left without failing;
- **measured split**: an alarm swap's replacement at the pulled ratio, 2.9, and an unplanned failure's at the ratio
  after every other failure, 6.3, each with the band shape of the overall excess.

The policies are rescored on the drives' histories (the scoring of `policy_paths.py`, with each replacement's
cumulative hazard by why its slot was emptied) and in the five-year simulation (`policy_sim.simulate` with
`replacement_curves`), for the two main designs at their own links. The life rule's threshold, 1/c + P_new(L), is also
recomputed with the swap's replacement risk, on the nearest threshold of the cached alarm grid. The fresh scenario
reproduces the published tables exactly. Intervals pair the policies over 1,000 replicates resampling drive models.

**On the drives' histories, % of running to failure** (`slot_repricing_paths.csv`; fresh / every removal / failures
only / measured split):

| | 2:1 | 5:1 | 10:1 | 20:1 |
|---|---|---|---|---|
| 3-year test, SMART rule | 151 / 156 / 149 / 148 | 75 / 82 / 76 / 77 | 50 / 58 / 52 / 53 | 37 / 46 / 40 / 41 |
| 3-year test, landmark life rule | 95 / 96 / 95 / 95 | 77 / 80 / 77 / 78 | 64 / 69 / 65 / 66 | 63 / 77 / 66 / 70 |
| 3-year test, recalibrated life rule | 104 / 105 / 103 / 103 | 72 / 76 / 72 / 73 | 54 / 61 / 56 / 57 | 55 / 71 / 59 / 63 |
| 1-year test, SMART rule | 314 / 322 / 311 / 309 | 142 / 154 / 142 / 144 | 84 / 97 / 86 / 90 | 55 / 69 / 58 / 62 |
| 1-year test, landmark life rule | 98 / 98 / 98 / 98 | 78 / 80 / 78 / 79 | 63 / 67 / 64 / 65 | 49 / 55 / 50 / 52 |
| 1-year test, recalibrated life rule | 98 / 99 / 98 / 98 | 75 / 78 / 75 / 75 | 61 / 68 / 62 / 64 | 50 / 60 / 51 / 54 |

- **The measured split sits between fresh and every removal**, nearer fresh: every comparison between triggers keeps
  its sign and its clarity from the fresh scenario, and in the 1-year test at 20:1 the landmark life rule's lead
  over the SMART rule becomes clear (-10.1 points, -19.4 to -0.9). The SMART rule's saving over running to failure at
  10:1 in the 1-year test is 10 points, against 16 fresh. Repricing the threshold helps the recalibrated rule by 2.3
  points (0.4 to 5.7) at 10:1 in the 1-year test. Its 11.7 at 20:1 in the 3-year test could be chance (-0.1 to 40.6).

- **No clear comparison flips.** The landmark life rule against the SMART rule keeps its sign everywhere
  (`slot_repricing_pairs.csv`) except at 5:1 in the 3-year test under "every removal", where neither is clearly better
  (-2.6 points, -18.8 to 11.1, from +2.1, -13.6 to 16.7). Under "every removal" three edges change: in the 1-year test
  at 20:1 it becomes clearly better (-13.9 points, -26.3 to -4.4, from -6.6, -14.6 to 1.2), in the 3-year test at 10:1
  its deficit stops being clear (+11.1, -1.9 to 22.8, from +14.7, 1.8 to 26.5), and in the 3-year test at 3:1 so does
  its lead over running to failure (-10.4, -19.9 to 1.5, from -12.0, -21.2 to -1.4).
- **If the slot carries the excess, false alarms cost more.** Under "every removal" a swap's replacement is as risky
  as a failure's, so a swap no longer avoids a risky replacement, and a false alarm adds one. The SMART rule, with the
  most false alarms, loses most: at 10:1 in the 1-year test its saving over running to failure falls from 15.9 points
  to 2.6. Running to failure itself has 4.9% more unplanned failures over five years in the simulation.
- **Repricing the threshold helps only then.** The life rule's threshold rises by P_new's excess (at 10:1 with a
  365-day link, from 0.109 to 0.140), which matters only at high cost ratios: -2.8 points (-6.5 to -0.5) for the
  recalibrated rule at 10:1 in the 1-year test, and -12 to -17 points, not clearly, at 20:1 in the 3-year test.
- **If only failures carry it, nothing in the table moves by more than 4 points.** A swap avoids the excess
  but its replacement is still the "after a drive left" kind, and the two roughly offset.
- The simulation agrees: the same orderings, with smaller moves (`slot_repricing_sim.csv`).

## The fault tree checked against the tomes

![The fault tree checked against the tomes](../reports/figures/71_tome_overlap.png)

The fault tree (README, figure 36) predicts data loss from the rate at which a tome reaches three or four drives
down. Losses are too rare to count, but the lower rungs aren't: a failure that finds another tome drive still down
takes the tome to two down, and that happens often enough to test the tree. Each failure leaves its tome a drive
short from its failure day for its own measured window until a new drive reports in the slot, plus a day to fill
it; the 60 failures never replaced in the data are followed to the end of their pod or the data, at most a year.
The tree's chain (the same 17+3 Markov model, with the batch frailty, the cluster weeks and κ) gives the rate of
reaching each rung, at the failure rate measured in these tomes (1.46% a year), over the 49,578 tome-years seen.

| Drives down at once | Observed (95%) | Independent | Batch and clusters | The tree, with κ | Tome frailty fitted |
|---|---|---|---|---|---|
| 2 | 118 (98 to 141) | 44 | 76 | 85 (72 to 99) | 118 |
| 3 | 2 (0.24 to 7.2) | 0.06 | 0.26 | 0.32 | 0.72 |
| 4 | 0 (under 3.7) | 0.0001 | 0.0008 | 0.0011 | 0.0041 |

- **Two down came 1.39 times as often as the tree says** (1.01 to 1.79 resampling vaults; on the count alone
  p = 0.0004), and three down twice, against 0.32 (p = 0.04). Giving every tome-mate its own model's failure rate
  that year instead of the fleet's, and κ, still expects only 78, so it isn't the model mix.
- **The excess isn't mostly in the windows.** With every window set to the 4.0-day mean there are still 104
  overlaps, against the tree's 85. 28 of the 118 are ST24000NM002H tomes, and 57 fall in 2026 (14 in the half-year of
  2023, 23 and 24 in 2024 and 2025), as that model's failures rose.
- **Fitted to the count of two down, a tome's drives share a frailty of variance 1.09** (0.72 to 1.51 over the
  count's interval), more than twice the 0.49 of an install batch. The tree's batch term was measured across install
  cohorts of a model in the fleet; a tome is more alike than that: one model, often one batch, the same age, the
  same vault and the same workload. With that variance the tree expects 0.72 tomes at three down, and two is
  unremarkable (p = 0.16).

### Pending sectors on the surviving drives

The tree's stripe branch needs the chance that the 17 drives a rebuild reads include one with a pending sector. It
took that from the fleet's prevalence over 2015-26 (1.26% of drive-days), as if the survivors of a degraded tome
were like any drive. For each failure the surviving tome-mates (in service on the day, not failed by then) were
looked up in the daily SMART data on the failure day and the three days after, and 60, 45 and 30 days before; each
against the fleet's share with a pending sector for its model on that day. The drives in the failed drive's own pod,
other slots, share its chassis, power and cooling but none of its data, and are the comparison.

| | Before (days −60 to −30) | During (days 0 to 3) |
|---|---|---|
| Tome-mates, observed / same model and day | 1.13 (1.06 to 1.22) | 1.23 (1.15 to 1.33) |
| Pod-mates, observed / same model and day | 1.15 (1.06 to 1.25) | 1.24 (1.14 to 1.34) |
| Tome-mates, share with a pending sector | 3.08% | 3.45% |

- **A 17-drive read meets a pending sector 35% of the time** (30 to 39%; 13,626 failures with at least 17 surviving
  mates, drawing 17 of them so that pending sectors clustered in a tome count as clustered), against 31% for drives
  of the same models on the same days, and the tree's 19%.
- **Most of the gap is time.** Pending sectors have grown more common every year, to 2.1% of the study drives'
  days in 2025-26 against the 1.26% averaged over 2015-26, and the tree used the average.
- **The rest is place, not data.** Near a failure, mates carry 1.13 times (1.07 to 1.19) the pending sectors of the
  same model that day, rising from before to during; pod-mates rise the same way, so it isn't something passed
  along the tome's data. A rebuild reads the tome when its pods are having a bad month.

### The tree with both

| | Whole group | Stripe | Top event, per tome-year | Fleet: one event in |
|---|---|---|---|---|
| Before the check (batch 0.49, q = 0.19) | 1.9 × 10⁻⁸ | 1.1 × 10⁻⁶ | 1.2 × 10⁻⁶ | 50 years |
| Tome frailty and pending on mates (1.09, q = 0.35) | 7.3 × 10⁻⁸ | 4.5 × 10⁻⁶ | **4.6 × 10⁻⁶** (2.5 to 7.9) | **12 years** |

The interval runs both inputs to their ends together; κ's interval alone gives 3.3 to 6.3 × 10⁻⁶. Stripe loss is
still 98% of it, the pending-sector event's Fussell–Vesely importance is 0.998, and correlation now multiplies
whole-group loss by 53 and stripe loss by 9.3 (β = 5.1 × 10⁻⁶).

### A repair deadline for pending sectors

![A repair deadline for pending sectors](../reports/figures/72_pending_deadline.png)

With 98% of the top event in the stripe branch, the lever is how long a pending sector stays pending. A repair
deadline, every pending sector rewritten from parity, remapped or its drive replaced within D days of its onset,
shortens the episodes, and so the share of time a drive carries one. The study's data drives had 31,978 pending
episodes that began from July 2023, the same window as the check: 93% were still pending a day after onset, 78%
after a week, 63% after 30 days, 45% after 90 and 24% after a year (Kaplan-Meier; a quarter were still pending at
the end of the data).

In steady state a drive's prevalence is the onset rate (3.45 a year per 100 drives not pending) times its mean time
pending, over one plus the same (`bbrel.lse`). With a deadline the mean comes only from episodes up to D days, which
the window sees whole. Without one, the formula leans on the long tail of episodes still open and gives 2.4%, where
the drives were pending on 1.66% of their days; so a deadline is taken to scale prevalence by its prevalence over
the observed 1.66%, at most 1. Each pending tome-mate of each failure is then kept pending with that probability,
drawing 17 mates as in the check, and the tree is run on the result.

| Deadline | 17-drive read meets a pending sector | Top event, per million tome-years | Fleet: one event in |
|---|---|---|---|
| none | 35% | 4.6 | 12 years |
| 365 days | 30% | 4.0 | 14 years |
| 90 days | 15% | 2.0 (1.0 to 3.7) | 29 years |
| 63 days | 12% | 1.6 (0.8 to 3.0) | 36 years |
| 30 days | 7% | 0.96 (0.5 to 1.8) | 60 years |
| 7 days | 2% | 0.35 (0.18 to 0.66) | 164 years |
| 1 day | 0.3% | 0.14 (0.07 to 0.26) | 418 years |

- **31 days is the longest deadline that keeps the tree at 1 in a million**, 38 the longest that gets it back to the
  1.2 it said before the check, and 115 the longest that halves it. The intervals run the tome frailty and the
  vault-resampled chance on the mates to their ends together.
- **The FMEA's deadline isn't enough on the tree.** The 63 days that let a 17+3 critical rebuild get through 95% of
  the time on the 2015-26 prevalence leave 1.6 × 10⁻⁶ here: pending sectors are more common now, and the tree
  counts them on the tome-mates of a failure.
- **There is a floor.** Whole-group loss, four drives down, needs no pending sector and stays at 7.3 × 10⁻⁸; a pending
  sector can also start while three drives are down. Even a one-day deadline leaves 1.4 × 10⁻⁷, one event in about
  400 years.
- **On the formula's own ratio a deadline buys more**: 49 days for 1 in a million and 60 to get back to 1.2. The
  observed prevalence is the safer base.

### The deadline as the fleet ages

![Pending sectors as the fleet ages](../reports/figures/73_lse_projection.png)

The deadline rests on the window's onset rate, 3.45 episodes a year per 100 drives not pending, and the share of
drive-days pending has risen every study year: 1.22% in 2023-24, 1.64%, 2.11% in 2025-26. `scripts/lse_projection.py`
asks what the next two years would need. Onsets and pending drive-days are fitted by Poisson regression on drive-day
cells (study year by model by whole year of age, 8 and over pooled) on model, age and a slope in age for each
model, over the last three study years. The drives in service on 30 September 2026 are then aged a year at a time:
each year of age keeps the share of drives that stayed through 2025-26, and installs go on at 2025-26's 50,405 a
year and model mix. With a deadline, prevalence is the onset rate times the time pending capped at the deadline,
so g = projected onset rate / the window's scales the pending events: each deadline's chance of meeting one on a
17-drive read becomes 1 - (1 - q)^g, pending sectors arrive g times as often, and the tree is rerun.

| Onset rate, per 100 drive-years | 2026-27 | 2027-28 | Tree deadline for 1 in a million | Top event at 30 days |
|---|---|---|---|---|
| 2025-26's 3.51, held | 3.51 | 3.51 | 31 days | 0.98 (1 in 59 years) |
| exits and installs as in 2025-26 | 5.08 | 6.77 | 19, then 13 days | 1.36, then 1.76 |
| no retirements | 5.14 | 7.07 | 19, then 13 | 1.37, then 1.83 |
| every drive retired at 7 years | 4.87 | 5.74 | 20, then 16 | 1.31, then 1.51 |

- **Onsets have levelled; durations haven't.** Episodes began at 1.3 per 100 drive-years in 2020-21 and 3.8 in
  2023-24, then 3.1 and 3.5. What rose is how long they last: 33% of the episodes that began in 2022-23 were still
  pending 90 days later, then 38%, 46% and 52% for 2025-26 (earlier years ran 34% to 50%). A deadline caps the time
  pending, so it is the onset rate that sets it.
- **The regression runs high on onsets.** Fitted on 2021-22 to 2023-24, it matched the share pending on the drive
  mix actually seen in the next two years to within 6%, but projected onsets 58% and 67% too high. Ex ante, fitted to
  2024-25 and run on the fleet of 1 October 2025, it ran 34% high on onsets and 17% on the share pending; holding
  2024-25's rate ran 11% and 22% low. The drives that develop pending sectors leave first, so the age curve seen
  across models is steeper than any cohort's. The held rate and the regression bracket the next year.
- **So 30 days holds for now.** At the held rate the tree needs 31 days. If onsets climb as the regression says, 30
  days would leave 1.3 to 1.4 in a million in 2026-27, and retirement at 7 years barely moves it.

### Mixing models across a vault's pods

![Mixing models across a vault's pods](../reports/figures/76_model_mixing.png)

A tome is one slot across a vault's 20 pods and a pod holds one model, so a tome's models are its vault's: on
30 September 2026, 94% of a full tome's drives were one model and two thirds of tomes held only one. The tree gives
every drive the fleet's failure rate and every tome the same chance of meeting a pending sector. `scripts/model_mixing.py`
prices each of the 15,402 full tomes with each drive at its own model's failure rate and share of pending drive-days
since July 2023, scaled so the fleet's drives average the tree's values. The cut sets are summed exactly for unequal
drives with elementary symmetric polynomials (whole-group loss is the sum over drives of w_i e_3 of the others' down
probabilities); with equal drives they give the tree's 7.3 × 10⁻⁸ and 4.5 × 10⁻⁶ exactly.

Two inputs are refitted, since the tree's absorb some of the spread between models. The tome frailty of 1.09 was
fitted to the 118 tomes seen with two down with equal drives; with each drive at its model's rate, the models alone
give 90 of those (76%), and the frailty left over, at which the tomes as they stand give 118, has variance 0.32. The
35% chance of meeting a pending sector was measured on the mates of actual failures, which fall most in weak-model
tomes; the base chance for an average tome is set at 29% so that its failure-weighted mean is 35%. The refit expects
0.82 tomes with three down, against the 2 seen and the tree's 0.72.

| Arrangement of the same pods | Per million tome-years | Fleet: one event in | Share of a tome one model |
|---|---|---|---|
| as they stand | 8.0 | 8 years | 94% |
| segregated by model (sorted, vault by vault) | 7.7 | 8 years | 95% |
| shuffled at random within the datacenter (20 draws) | 2.7 | 24 years | 28% |
| dealt so each vault gets as many models as it can | 2.4 | 27 years | 23% |
| as they stand, HUH721212ALN604 replaced by average drives | 4.0 | 16 years | 94% |

- **The tree was low by about 1.7×.** With the spread between models put back, 8.0 × 10⁻⁶ per tome-year against
  4.6, because a weak model's tomes have both more failures and more pending sectors and the stripe branch
  multiplies them.
- **One model carries half of it.** HUH721212ALN604's 440 tomes, 1.4 × 10⁻⁴ each, are 49% of the fleet's frequency;
  replacing its 9,328 drives halves the total. The next are HUH721212ALE604 (9%) and two small, old Seagate
  models, ST12000NM0007 and ST10000NM0086, at 1.8 and 1.4 × 10⁻⁴ a tome.
- **Mixing cuts it to a third**, and the vaults are already close to the worst arrangement. Pods are moved within
  their datacenter among vaults with pods of the same size, keeping each pod's drives and slots.
- **Under the action plan's 30-day deadline** the chance a rebuild's read meets a pending sector falls to 6.7%,
  and the base chance is refitted to it the same way (each model keeps its pending rate's ratio to the fleet's):

  | With the 30-day deadline | Per million tome-years | Fleet: one event in | HUH721212ALN604's share |
  |---|---|---|---|
  | as they stand | 2.0 | 33 years | 61% |
  | HUH721212ALN604 replaced | 0.78 | 83 years | 1% |
  | dealt across vaults | 0.41 | 157 years | 6% |
  | dealt, and HUH721212ALN604 replaced | 0.29 | 222 years | 1% |

  The tree's "about 1 in a million" under the deadline is about 2 with the models put back, and the worst model's
  share grows, since the deadline removes the pending-sector term it shares with every tome but not its failure
  rate. The action plan replaces HUH721212ALN604 in 2027 and mixes models in new vaults.
- **What it leaves out.** The residual frailty is held after mixing, though some of it may also be the model;
  moving a pod means migrating its data, which isn't priced; and a vault's pods are bought and installed together,
  which is why they match.

### The action plan priced per tome

![The action plan priced per tome](../reports/figures/77_plan_pricing.png)

`scripts/plan_pricing.py` puts the plan's own rules through the per-tome tree of the section above, with its
residual frailty and base chance.

**Action 1 is already a deadline.** Its SMART alarm includes any pending or offline-uncorrectable sector, so on a
model under the alarm policy a pending drive is pulled at the next weekly poll: 1 to 8 days after onset, taken as
even over the week plus a day to pull. Models where replacing on an alarm doesn't pay at 10:1 (MG11ACA24TE and
ST10000NM0086, which action 3 watches) keep action 4's 30 days. A mix of deadlines averages the prevalence ratio of `pending_deadline.py` over its days; each drive's
prevalence for the rebuild's read is its model's times k, the factor on every tome that gives the deadline's
measured chance of meeting a pending sector, failure-weighted. k is 0.125 at 30 days, 0.023 for 1 to 8 days and
0.038 for 1 to 15.

**And it changes how often slots go down.** With the rule in use (`scripts/rule_in_use.py`), recorded removals rise from
6,010 a year run to failure to 10,420 under monitoring, of which 2,950 unplanned. If a planned swap takes the slot out
for the rebuild window, drives go down 1.73 times as often while the failures that can't be deferred fall to 0.49 of the
rate; if the swap copies the drive first, both are 0.49. The tree's rates are today's removals, which already
include the pulls Backblaze makes now, so these are bounds.

| The plan, priced per tome | Per million tome-years | Fleet: one event in | HUH721212ALN604's share |
|---|---|---|---|
| no deadline | 8.0 | 8 years | 49% |
| action 4 alone: 30 days | 2.0 | 33 years | 61% |
| the plan: alarm pull at the poll (1–8 days), others 30 | 0.64 | 101 years | 50% |
| the plan, alarm pull within 1–15 days | 0.86 | 75 years | 54% |
| the plan, swaps copy the drive first | 0.07 | 925 years | 51% |
| the plan, swaps take the slot out | 1.34 | 49 years | 52% |
| the plan, HUH721212ALN604 replaced | 0.32 | 202 years | 0% |

- **The 30 days is a backstop.** Most pending drives are pulled by action 1 within a week, which takes the plan
  to a third of what the 30 days alone gives. The 7,300 replacements a year of a 30-day deadline are mostly
  action 1's own.
- **Swap practice is the larger lever.** Taking a slot out for each planned swap would double the plan's figure;
  copying first would make it nine times smaller. The plan has to say how a swap is done.
- **Replacing HUH721212ALN604 in order.** It has 9,328 drives in 312 pods across 36 vaults, but 9,104 of them are
  in nine vaults built wholly of it. The cut from replacing it, by drives replaced:

  | Order | 50% of the cut | 80% | 90% |
  |---|---|---|---|
  | oldest pod first | 4,103 | 7,290 | 8,280 |
  | riskiest vault first | 3,765 | 6,445 | 7,477 |
  | one pod from each of the nine vaults in turn | 2,009 | 4,204 | 5,606 |
  | greedy, pod by pod | 1,862 | 4,010 | 5,348 |

  A tome's risk is convex in its count of weak drives, so the first pods out of each vault are worth the most; the
  greedy search takes about nine of each vault's 20 pods before finishing any. Over a one-year programme at an even
  pace, oldest pod first against one pod from each vault in turn,
  the order moves the expected events from 0.0076 to 0.0068, small, but it costs nothing.
- **It doesn't pay on failures.** An earlier version of this page said that it did, because it priced waiting as waiting
  for an age limit, not for an alarm. Over the last year, drives of this model that had never alarmed raised a first
  alarm at 4.37 % a year and failed without one at 0.26 % (8,171 drive-years). Over five years at 10:1, acting on alarms
  costs about 4,500 planned swaps, or 6,700 if both rates double; replacing all of them now costs 12,300. The rates would
  have to be 6.5 times as high to break even. So replacement is an option for data loss only, and copying first buys more.
- **What it leaves out.** The weekly poll is taken as even over the week plus a day; a pulled drive's pending
  sector is counted gone on the day it is pulled; the swap bounds use the simulation's fleet-wide ratios.

## The repair deadlines, side by side

Five deadlines for pending sectors appear in this study. Each answers a different question.

| Deadline | What it achieves | Rate of pending sectors used |
|---|---|---|
| 63 days | A 17+3 rebuild with no parity left gets through 95 % of the time (the FMEA's target) | 2015–26 average |
| 45 days | The same target | 2025–26 |
| 31 days | The fault tree's data-loss rate stays at 1 in a million per group-year | July 2023 on, measured on a failure's tome-mates |
| **30 days** | The action plan's backstop, for models whose drives aren't pulled on the alarm | the same |
| 21 days | With one-day rebuilds, the FMEA's stripe-loss row reaches Low | the same |

If pending sectors become as common as the model-and-age regression projects for 2026–27, the 45 and 31 days become 29 and 19.

## What it means for the earlier studies

- **The redundancy model** needs no new term for shared shocks in a tome: κ is within the noise of 1. But its batch
  frailty is too small for a tome: the tomes' overlaps fit a variance of 1.09, not 0.49, which makes the advice to
  mix drive models and batches across a group's drives stronger. Its 3-day rebuild scenario is
  about the measured window, but the fill time on top makes the realistic case closer to 4 days, about 2.4 times the
  losses; the window's growth in 2026 is the thing to watch.
- **The replacement policies** stand. A replacement into a failed drive's slot fails about 4 times as often as a fresh
  install, mostly in its first months; a pull carries less of it than a failure, but some. Repriced with the measured
  ratios, no clear comparison between triggers moves, and the life rule's threshold repriced for the replacement's
  risk is a small gain for the recalibrated rule, clear only at 5:1 and 10:1 in the 1-year test.
- **The fault tree** (README, figure 36) now uses the measured window plus a day's fill (4.0 days, against the
  assumed 7), the 17,461 tomes in service, κ, the tome frailty fitted to the overlaps and the pending-sector chance
  measured on tome-mates. Its top event is 4.6 × 10⁻⁶ per group-year (2.5 to 7.9): one event in about 12 years
  across the fleet. The window and the tome count alone took it from 2.9 × 10⁻⁶ to 1.2 × 10⁻⁶; the check put back
  more than that. The repair deadline for pending sectors, already the tree's highest-leverage action, matters more:
  30 days takes the tree to about 1 in a million, and the action plan now asks for 30 days, not 63.
- **The swap itself** is a repair on a repairable system. A slot that has failed twice is worth inspecting before a
  third drive goes in: 42 slots took 42 of the 165 failures of new replacement drives.

## Caveats

- 39 months, and only since Backblaze began reporting slots; slot histories from before July 2023 are unseen, so
  "after a failure" means a failure seen in the window.
- A failure is a removal. A slot fault recorded as a drive failure would look like slot memory too; the data can't
  tell them apart, and for the fleet both cost a drive swap. Which removals were proactive pulls is inferred from
  SMART and reporting, not recorded; Backblaze's own criteria for a pull are not in the data.
- Refresh installs, now almost all new pods, may be burned in before their pod reports, which would make that
  baseline too low. That is why the comparison with replacements after a drive left is given; it points the same way,
  on 8 failures.
- The repair window is when the new drive first reports, not when its shard is rebuilt; the fill time is a
  scenario. The same-day share jumps from under 1% in 2023-24 to 55% in 2025, which looks like a change in how the
  failure day is recorded; it moves the mean by under a day.
- The tree's check counts two and three down, not losses; the tome frailty is fitted to one count, 118, and
  three-down events, two of them, test it only loosely. The pending-sector chance is measured with one drive down,
  and the stripe branch needs it with three down, which the data can't show. A pending sector counts as an
  unreadable stripe; whether the sector holds live data, and whether a rebuild's retries read it, isn't in the data.
- The mixing study uses each model's rates over the whole window for drives of every age, prices only full tomes,
  and moves whole pods; it assumes the dependence kappa and the cluster weeks don't depend on the mix.
- The projection ages the drives in service at 2025-26's exits and installs, by age only, and pools ages 8 and over
  (drives of 9 years and over had under 20,000 drive-days). Its scaling assumes the durations of 2015-26 episodes,
  capped at the deadline, and that pending sectors on a failure's tome-mates grow with the fleet's onset rate.
- The deadline assumes a repair removes the pending sector for good and leaves onsets as they are, and that a
  deadline shortens every pending drive's episode alike. Pending sectors are counted on the study's data drives;
  the share of time pending is a steady-state figure, which the fleet's growth in pending sectors since 2015 isn't.
- Drive age at arrival comes from power-on hours on the first day in the slot; 1.7% of stints don't report it and get
  their model's median.
- The batching explanation for pod clusters rests on SMART warnings and reporting gaps, not on maintenance records,
  which Drive Stats doesn't have.

## Reproduce

```
conda activate bbrel
PYTHONPATH=src python -m bbrel.location                                    # about 20 minutes, 3 processes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/location_study.py   # a few minutes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/repair_window.py    # a few minutes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/slot_pull_split.py  # a few minutes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/slot_repricing.py   # after policy_paths.py; a few minutes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/tome_overlap.py     # after repair_window.py; a few minutes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/pending_deadline.py # after tome_overlap.py; a few minutes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/lse_projection.py   # after pending_deadline.py; ~10 minutes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/model_mixing.py     # after the fault tree; a few minutes
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/plan_pricing.py     # after model_mixing.py; a few minutes
PYTHONPATH=src python scripts/run_all.py --fault-tree    # the fault tree, the deadlines and the FMEA rescored; minutes
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/run_all.py --fault-tree
for s in location_study repair_window slot_pull_split slot_repricing tome_overlap pending_deadline lse_projection model_mixing plan_pricing; do
  PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/$s.py --figure
done
```

Needs the raw quarterly archives from Q3 2023 in `data/raw`, `data/history` (for the SMART checks), and the cached
alarm tables of `wait_memory_study.py` in `data/survival` (for the repricing).
