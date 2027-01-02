# Do the methods carry over to SSDs?

Every other study here is about data hard drives of 4 TB and up. Each Backblaze storage server also boots from a
small drive, and since 2018 the fleet has been replacing its 2.5-inch boot hard drives with 250 to 500 GB SSDs.
Both do the same job in the same servers, so the boot hard drives are a fair comparison for the SSDs. This study
asks three things: how often SSDs fail against hard drives, whether they wear out, and
whether the study's SMART alarms and life forecasts still work on them.

Code: `src/bbrel/ssd.py` (loading the boot drives from the raw archives), `scripts/ssd_study.py` (study and
figure 56), `scripts/boot_exits.py`, `scripts/ssd_wear_model.py` (figure 57) and `scripts/mx500_cluster.py`
(figure 59). Results: `reports/ssd*.json`, `reports/mx500_cluster.json`, `reports/tables/ssd_*.csv` and
`reports/tables/mx500_*.csv`. Environment: `environment.yml`.

![Boot SSDs against boot hard drives](../reports/figures/56_ssd.png)

## Short answer

SSDs fail about a tenth as often as boot hard drives. Through 2024 they showed no wear-out; with the failures of
2025 and 2026 counted (below), one model wears out, and its own wear counter, read right, says which drives. The
sector and flash-error alarms give no warning, except in that model's wear-out from December 2025, and the life
forecast built for data drives doesn't carry over.

- **Rate.** SSDs 1.13% a year (0.93 to 1.35), boot hard drives 10.6% (9.9 to 11.3), and about a tenth at every age
  from six months to five years. Models differ by a factor of twenty, from 0.57% for the Seagate BarraCuda 120 to
  11.8% for the 2.5-inch WD Blue SA510 (20 failures in 171 drives).
- **Failures went on after the flag stopped.** From 2025 Backblaze flags no boot-drive failure. In 2023 and 2024,
  188 of 189 flagged failures were swaps (the pod kept its data drives and got a new boot drive within 30 days), and
  3 of 628 unflagged exits were. Counting swaps, boot hard drives failed at 13.8% in 2025 and 13.5% in 2026, and
  SSDs at 1.2% and 3.2%.
- **Wear.** Through 2024 the pooled SSD Weibull shape is 0.85 (0.67 to 1.05). To August 2026 it is 1.17 (1.00 to
  1.35), and the Crucial MX500 wears out (1.97, 1.52 to 2.48). At the same age, an MX500 past 150% of its rated
  endurance fails 10 times as often as one under 50% (2.0 to 49), and 68 times in the flagged years before any swap
  is counted (12 to 380). The Seagate BarraCuda 120 runs past its rated endurance with no rise (p = 0.78).
- **The MX500 cluster is a drive variant, not a place.** 37 MX500s failed from December 2025 to August 2026, 20 in
  vaults 1163 to 1170. 28 of the 37 are among 60 drives whose power-on counter gains under 22 hours a day from their
  first months; in those vaults the 73 other MX500s had none. At the same age and wear the vaults add nothing and the
  variant fails 4.3 times as often (2.0 to 9.3). It began in December 2025: before then the variant failed no more
  than the rest at the same wear, and the age-and-wear model fitted to November 2025 expected 3.9 failures where 37
  came.
- **Warning.** The study's hard-drive sector rule catches 17.7% of boot hard drive failures within 30 days of the
  first alarm. On SSDs it catches 2 of 114 failures, and a rule on the SSDs' own flash-error counts catches 1. The
  wear counter is the one SSD reading that ranks risk, for the MX500, once its one-byte wrap past 255% is undone.
  The MX500 failures from December 2025 are the exception: 25 of 37 first showed reallocated blocks a median of 14
  days before they went, against 15 of 730 drives that didn't fail.
- **Forecast.** Fitted to 2022, the remaining-life model's shared age curve expected 98 SSD failures in 2023 and 2024,
  and 41 came (observed over expected 0.42). A constant rate per model does better: 0.70 for SSDs and 0.95 for boot
  hard drives, against 0.42 and 1.50 for the age curve.

So the life-data methods carry over and the alarms mostly don't. For SSDs, what protects the server is redundancy
(a mirror, a spare and a fast swap), plus, for a model like the MX500, replacing drives by their wear counter, and
the slow-counter variant first.

The sections up to Caveats are the study as first run, on flagged failures to December 2024. The two after it extend
it to August 2026.

## Method

**Data.** The history Parquet (`bbrel.history`) keeps only hard-drive SMART attributes, so `bbrel.ssd` reads every
quarterly archive from 2018 again. It keeps rows under 4 TB and adds the SSD attributes: wear and life left (173, 177,
202, 231, 233, raw and normalised) and flash errors (170, 171, 172, 181, 182, 183, 232). Output columns keep the
history's names where they overlap, so `bbrel.prep.build` builds the drive table unchanged with the boot-drive
scope (the new `scope` argument; its default is the data-drive filter, so the main study is untouched).

**Scope.** A boot drive is under 4 TB and from a model that never reports 4 TB or more, which removes data drives
logged with an odd capacity on a few days. SSDs are told apart by model name, which agrees with spin-up time
(SSDs report none). 5,835 drives, 1,069 failures and 19,588 drive-years.

| Group | Drives | Failures | Rate, % a year |
|---|---|---|---|
| SSD | 3,245 | 114 | 1.13 (0.93 to 1.35) |
| Boot hard drive | 2,045 | 844 | 10.6 (9.9 to 11.3) |
| HP S700 batch | 110 | 108 | 795 |
| Dell BOSS (mirrored SSDs) | 435 | 3 | 0.20 (0.04 to 0.60) |

Two groups are kept apart because they would swamp the comparison. The HP S700s are one batch, and 108 of its 110
drives failed after a median of about six weeks in service in 2021. The Dell BOSS cards put two M.2 SSDs behind one
RAID controller and report the pair as one device with no SMART, so their rate is for the mirror, not for an SSD.

**Window.** July 2019 to December 2024. On 17 and 18 June 2019 about 1,900 boot drives of 13 models report power-on
hours that jump by a median of 11,000 hours, inconsistently between models, so the window starts after the jump.
From January 2025 no boot drive is flagged as failed, though boot drives keep leaving the data and data drives are
still flagged (about 4,300 that year), so the window ends with 2024.

**Ages.** Ages come from power-on hours, used only for models whose counter advances at the calendar's rate (a median
of 0.9 to 1.1 hours per hour, `ssd_power_on_check.csv`). Three models fail this check and are left out of anything by age:
the 2.5-inch WD Blue SA510 (0.03) and the Seagate ST500LM012 and ST1000LM024 (0.81 and 0.83). 4,707 drives have
usable ages.

**Analyses.**

1. Failure rates by group, model and age band, with exact Poisson intervals (`bbrel.afr`).
2. Weibull fits on left-truncated and right-censored ages (`bbrel.weibull`), pooled and for each model with 10
   failures or more.
3. Wear, for the four models whose SMART carries the share of rated endurance used: 202 raw for the Crucial MX500
   (unwrapped past 255% with 173, below), 100 minus 231 raw for the BarraCuda 120 and IronWolf 110, and 100 minus
   202 normalised for the Micron 5100 PRO. The
   failure rate before and after a drive first reaches 100% uses an exact conditional rate-ratio test.
4. SMART alarms, first alarm per drive. The hard-drive rule is any pending, offline-uncorrectable or
   reported-uncorrectable sector, or growth in reallocated sectors within a week. The flash-error rule is any
   program-fail, erase-fail or runtime bad-block count. A failure is caught if it comes within 30 days of the first
   alarm (`policy_sim.params_from_alarms`), as in the main policy study.
5. Out of time. The remaining-life model's shared age curve with shrunk model scales (`bbrel.remaining_life`), and a
   constant rate per model shrunk the same way, both fitted to drive-days through 2022 and scored on 2023 and 2024.

## Results

**By age** (`ssd_age.csv`), % a year:

| Age, years | 0–0.5 | 0.5–1 | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 | 6–8 |
|---|---|---|---|---|---|---|---|---|
| SSD | 1.37 | 0.90 | 0.56 | 0.99 | 0.66 | 1.52 | 3.86* | — |
| Boot hard drive | 2.46* | 9.55 | 7.85 | 17.1 | 14.0 | 14.2 | 10.0 | 8.57 |

\* Under 100 drive-years: SSDs at 5 to 6 years rest on 78 drive-years and 3 failures (0.80 to 11.3), and boot hard
drives under six months on 81 drive-years and 2 failures.

**Weibull** (`ssd_weibull.csv`). Pooled SSD shape 0.85 (0.67 to 1.05), boot hard drives 1.00 (0.89 to 1.12): both
constant-rate within their intervals. By model, the BarraCuda 120 has a falling hazard (0.42, 0.31 to 0.71). The older
BarraCuda ZA250CM10002 has the only rising one among the SSDs (1.64, 1.12 to 2.31), with a scale of 28 years, so its
rise is slow. Among the boot hard drives, the Toshiba MQ01ABF050M wears out (1.74) and the MQ01ABF050 shows infant
mortality (0.46).

**Wear** (`ssd_wear.csv`):

| Model | Drives | Endurance used a year* | Median reaches 100% | Drives past 100% | Before: rate, failures | After: rate, failures |
|---|---|---|---|---|---|---|
| Crucial MX500 | 755 | 41% | ~2 years | 305 | 0.63%, 8 | 2.26%, 6 |
| Seagate BarraCuda 120 | 1,163 | 22% | ~3 years | 734 | 0.63%, 21 | 0.34%, 3 |
| Seagate IronWolf 110 | 139 | 10% | ~10 years at this pace | 0 | 0, 0 | — |
| Micron 5100 PRO | 97 | 2% | ~50 years at this pace | 0 | 2.80%, 10 | — |

\* A straight-line fit to the median by age; the counters stop at 100%, so it understates the early pace of the
first two models.

The MX500's rise (p = 0.02) is confounded with age: the drives past their rated life are also the oldest. The
BarraCuda 120's normalised counter stops at 0% life left, and those drives keep running at a lower rate. Reaching
100% is the end of the rated endurance, not of the drive.

**Alarms** (`ssd_alarms.csv`):

| Group | Rule | Drives alarmed | Caught within 30 days | False alarms a drive-year | Median lead, days |
|---|---|---|---|---|---|
| Boot hard drive | hard-drive rule | 678 | 17.7% of 844 | 0.060 | 9 |
| SSD | hard-drive rule | 357 | 1.8% of 114 | 0.035 | 4 |
| SSD | flash-error rule | 16 | 0.9% of 114 | 0.001 | 4 |
| HP S700 batch | hard-drive rule | 102 | 55.6% of 108 | 3.5 | 18.5 |

The S700 batch is the exception: the drives reported reallocated sectors before they failed, which is why it is
kept apart. The Dell BOSS cards report no SMART, so no rule can fire on them.

**Out of time** (`ssd_out_of_time.csv`), 2023 and 2024, fitted to 2022:

| Group | Model | Observed | Expected | Observed ÷ expected |
|---|---|---|---|---|
| SSD | shared age curve | 41 | 97.9 | 0.42 (0.30 to 0.57) |
| SSD | constant rate per model | 41 | 58.2 | 0.70 (0.51 to 0.96) |
| Boot hard drive | shared age curve | 181 | 121.0 | 1.50 (1.29 to 1.73) |
| Boot hard drive | constant rate per model | 181 | 191.3 | 0.95 (0.81 to 1.09) |

The SSD age curve rose past two years on 51 training failures, and the rise didn't repeat. With few failures and no
wear-out, the simpler model is the right one for boot drives. Even so, it still forecasts too many SSD failures.

## Caveats

- **The first run ends with 2024.** Backblaze stopped flagging boot-drive failures in 2025. The extension below
  counts pod swaps instead, a proxy checked against the flags of 2023 and 2024, not a record of failure.
- **Few failures.** 114 SSD failures in all, and as few as 3 to 14 for single models. SSD rates past five years rest
  on 78 drive-years.
- **The Dell BOSS rate is for a mirror.** A mirror can lose one of its SSDs without the device failing, and the card
  reports no SMART. Its 0.20% says how rarely the pair fails, not how rarely an SSD does.
- **A failure is still a removal.** As in the main study, a failure date is the date a technician acted. Boot drives
  may be pulled for reasons other than the drive itself, such as a server being retired.
- **Wear attributes differ by vendor.** Each model's endurance counter is read as that vendor documents it, and only
  four models report one usably.
- **Rated endurance is set by the maker.** The threshold is a warranty figure, so "past rated life" means past the
  maker's promise, not past a measured limit.

## 2025 and 2026: failures without the flag

![Boot drives to August 2026, and SSD wear against age](../reports/figures/57_ssd_wear.png)

From January 2025 no boot drive is flagged as failed, though data drives still are and boot drives keep leaving
the data. From Q2 2023 the archives say which pod each drive sits in (`vault_id`, `pod_id`), and a pod's boot drive
is the one with no slot number. `bbrel.ssd --pods` keeps, for every pod-day, its boot drives and its count of data
drives, and `scripts/boot_exits.py` classifies each boot drive that leaves from July 2023 by what its pod does in
the next 30 days:

| | Swapped (pod keeps ≥ half its data drives, gets a new boot drive) | Pod left | Other |
|---|---|---|---|
| Flagged failures, 2023-07 to 2024 | 188 | 0 | 1 |
| Unflagged exits, 2023-07 to 2024 | 3 | 137 | 488 |

So in the years both exist, a swap is a flagged failure: 99% of failures are swaps and 0.5% of other exits are.
"Other" is almost all (487 of 488) a pod that keeps its data drives but reports no boot drive at all for the
next 30 days. Counted the same way (`boot_exits.csv`, per drive-year,
with exposure through 31 August 2026, the last day with 30 days to follow):

| | 2023 (Jul–Dec) | 2024 | 2025 | 2026 (Jan–Aug) |
|---|---|---|---|---|
| SSDs, flagged | 1.48% | 0.76% | 0 | 0 |
| SSDs, swaps | 1.41% | 0.79% | 1.19% (0.83 to 1.65) | 3.19% (2.45 to 4.09) |
| Boot hard drives, flagged | 8.11% | 10.98% | 0 | 0 |
| Boot hard drives, swaps | 8.11% | 11.21% | 13.80% (11.0 to 17.1) | 13.48% (9.9 to 18.0) |

The failures went on; the flag stopped. `bbrel.ssd --extended` counts a swap from 2025 as a failure on the drive's
last day and builds the drive table to 31 August 2026, and `ssd_study.py --extended` reruns the study on it
(`ssd_ext_*.csv`, `reports/ssd_ext.json`): 5,999 drives, 1,301 failures and 26,168 drive-years; 3,406 SSDs with 212
failures (1.41% a year, 1.23 to 1.61) and 2,045 boot hard drives with 975 (10.9%, 10.2 to 11.6).

What changes is the SSDs past four years. The rate by age is 2.0% at four to five years (1.4 to 2.8) and 3.8% at six
to eight (2.1 to 6.4), on 1,851 and 368 drive-years, where the first run had 659 and under one. Two models now wear out:
the older Seagate BarraCuda ZA250CM10002 (shape 2.04, 1.57 to 2.60) and the Crucial MX500 (1.97, 1.52 to 2.48). The
alarms still catch 2% of SSD failures, and the constant rate per model still forecasts better than the shared age
curve (observed over expected for 2023 to August 2026, fitted to 2022: 1.18 against 0.68 for SSDs, 1.01 against
1.69 for boot hard drives).

The SSD rise in 2026 is mostly one cluster. MX500 failures run at about one every three months until November 2025,
then 37 from December 2025 to August 2026, 20 of them in the adjacent vaults 1163 to 1170. Their replacements are
of several models, mostly Seagate IronWolf 110s, which reads as failures in one cohort rather than a planned change
of model. What the cohort shares is the subject of [the MX500 cluster](#the-mx500-cluster-a-drive-variant-not-the-place)
below.

## Wear or age?

Drives past their rated endurance are also the oldest, so a higher rate after it could be age.
`scripts/ssd_wear_model.py` puts each drive-day of the two models with a usable wear counter into an age band
(0–1, 1–2, 2–3, 3–4, 4+ years) and a wear band (under 50, 50–100, 100–150, 150% and over), and fits a Poisson GLM
with both, with a drive-years offset (`ssd_wear_model.csv`, `reports/ssd_wear_model.json`). The window is the
extended one; two sensitivities leave out the swap years and the cluster vaults.

Age is fleet age: the power-on hours on the drive's first day here, plus the calendar days since. The MX500's wear is
SMART 202 raw with its wraps past 255% undone (below). Both are corrections. The first version of this section read
202 raw as it stands and took age from power-on hours, which run slow on one MX500 variant. It found the bands below
150% blurred, and the MX500 failing most at one to two years with no failure past four. All three came from those
two errors.

| Crucial MX500 | Failures | 50–100% | 100–150% | 150% and over | Wear, given age | Age, given wear |
|---|---|---|---|---|---|---|
| All, to 2026-08 | 56 | 1.4 (0.35 to 5.2) | 2.4 (0.46 to 11.9) | 9.9 (2.0 to 49) | p = 2 × 10⁻⁴ | p = 2 × 10⁻⁴ |
| Without vaults 1163–1170 | 36 | 1.6 (0.42 to 6.4) | 4.0 (0.77 to 21) | 11.5 (2.2 to 61) | p = 0.014 | p = 0.17 |
| Flagged years only, to 2024 | 14 | 3.3 (0.76 to 14) | 18 (2.5 to 131) | 68 (12 to 380) | p = 0.001 | p = 0.027 |

Rate ratios against under 50% used, at the same age. In every fit the rate climbs with wear, and most steeply in the
flagged years alone, before any swap is counted. Age adds less, and what it adds is mostly past four years: 24 of the
56 failures are there, all from December 2025, so for these drives age past four and the months of the cluster
can't be told apart. The cluster study below takes that up.

The Seagate BarraCuda 120 shows nothing of the kind (28 failures; p = 0.78 for wear given age): 965 of its 1,166
drives reach 0% life left, and they fail at 0.22% a year after it against 0.62% before.

The MX500 counter is SMART 202, percent of rated life used, which goes past 100 and, being one byte, wraps to 0 past
255. Neither model reports bytes written in a usable form (the MX500 has no SMART 241; the Seagates report it in
units that round to nothing), so the wear counter stands in for the writes.

## The MX500 cluster: a drive variant, not the place

![The MX500 cluster: wear and a drive variant, not the vaults](../reports/figures/59_mx500_cluster.png)

From December 2025 to August 2026, 37 MX500s failed, against about one every three months before. 20 of them were in
vaults 1163 to 1170. A cluster in one place usually means a cause outside the drives, such as power, cooling or a
batch of servers. `scripts/mx500_cluster.py` asks what the 37 share, whether wear explains them, and whether the
study would have seen them coming (`reports/mx500_cluster.json`, `reports/tables/mx500_*.csv`).

**Two readings had to be fixed first.**

- **The wear counter wraps.** SMART 202 raw is one byte, so past 255% it goes back to 0: a drive at 300% reads 44.
  SMART 173, the average erase count per block, keeps counting at about 13.4 erases per 1%, so it gives the number of
  wraps. Counting the drops in 202 instead gives the same answer on all 989,329 drive-days. 37 drives wrapped, and
  the most worn reached 1,361%.
- **Some power-on counters run slow.** 60 MX500s gained under 22 power-on hours a calendar day in their first 90 days
  here (5 to 22), and a median 9.5 over their whole time. The other 726 gained 23.9. These slow-counter drives
  are all 35 of lot 2128E5B7 (the first 8 characters of the serial) and 25 from 12 other lots. Their serials' date
  codes run from late 2020 to early 2022, and they entered the fleet from November 2021 to August 2022. Power-on
  hours make them look about 40% of their age, so ages here are fleet ages, as in the wear section above.

**What the failures share.**

| | Drives | Failed, Dec 2025 to Aug 2026 | Failed, ever | Median wear | Wear a year | Temperature |
|---|---|---|---|---|---|---|
| Vaults 1163–1170, slow counter | 35 | 20 | 20 | 288% | 68% | 45 °C |
| Vaults 1163–1170, normal counter | 73 | 0 | 0 | 171% | 37% | 39 °C |
| Elsewhere, slow counter | 25 | 8 | 11 | 168% | 53% | 40 °C |
| Elsewhere, normal counter | 653 | 9 | 25 | 134% | 35% | 36 °C |

- **Place.** Every failure in vaults 1163 to 1170 is a slow-counter drive. The 73 normal-counter MX500s in the same
  vaults, deployed in the same months and at a median 171% of rated endurance, have had no failure at all. The vaults
  are not one site, either: 1165 and 1167 are in sac0, and the other four in sac2. At the same age and wear, the
  vaults add nothing (rate ratio 0.74, 0.40 to 1.36; p = 0.33).
- **Deployment.** The cluster vaults got their MX500s twenty at a time from December 2021 to April 2022. That is
  where 35 of the 60 slow-counter drives went, among the earliest MX500s in the fleet.
- **Write load.** In the same vaults, doing the same job, the slow-counter drives use their rated endurance at 68% a
  year against 37%, and run 6 °C hotter. The extra wear comes from the drive, not from the job.
- **Firmware.** The archives don't record firmware. A slow power-on counter, faster wear on the same job, and heat
  all point to a firmware or hardware revision. The data can't name it.

**Wear explains some of it, not all.** A Poisson GLM on drive-days, by age band and unwrapped wear band
(`mx500_glm.csv`), gives drives past 200% about 30 times the failure rate of drives under 50% at the same age (6.5
to 149). With the variant added, the slow-counter drives fail 4.3 times as often as the rest at the same age and
wear (2.0 to 9.3; p = 2 × 10⁻⁴), and the wear effect past 200% stays at about 9 (1.4 to 58).

**It turned on in December 2025.** Before then the slow-counter drives failed no more often than the others at the
same wear (1.0, 0.25 to 4.1, on 19 failures). At the same age and wear, the window's rate is 5.9 times the years
before (2.7 to 12.9; 4.3 with wear and age as smooth terms). Time spent past 200% doesn't explain the jump. Drives
that had been past 200% for six months to two years had no failures in 21.5 drive-years before December 2025, and 18
in 11.8 after (`mx500_past_200.csv`). The age-and-wear model fitted to November 2025 gets the window badly wrong
(age capped at three years and over, since almost no drive-days came past four before the window):

| Drives | Observed | Expected | Observed ÷ expected |
|---|---|---|---|
| All MX500s | 37 | 3.9 | 9.5 (6.7 to 13.1) |
| Slow counter | 28 | 0.79 | 36 (24 to 52) |
| Normal counter | 9 | 3.1 | 2.9 (1.3 to 5.5) |

So the cause is in time and in a variant, not in a place. Two checks say it is a change in the drives, not in how
Backblaze handles them:

- **No other boot SSD model jumped in December 2025** (`mx500_other_ssds.csv`). The others failed at 1.6% a year in
  the last quarter of 2025 and 0.9% in the first of 2026, inside their range of 0.7 to 1.6% since mid-2024. They
  rise later and less, from April 2026 (2.5 to 3.4%), and about half of that is the older BarraCuda ZA250CM10002,
  which also wears out.
- **The drives carried media errors.** Of the 37, 25 first showed reallocated blocks (SMART 5) before they went, 22
  offline-uncorrectable sectors (198) and 21 reported-uncorrectable errors (187). Among the 730 MX500s that didn't
  fail, 15, 5 and 7 ever did, across seven years.

A replacement campaign would also have taken the most worn drives first, and three at over 500% are still in service.

**Would the study have seen it?**

- **The sector alarm.** The pending-sector count (197) flickers above zero on 635 of the 730 MX500s that never failed,
  so the study's hard-drive rule, which counts it, is no use on this model as it stands. Reallocated blocks alone work
  for this failure mode (`mx500_signals.csv`). They first rose on 25 of the 37: on 16 within 30 days of the failure
  and 21 within 90, a median of 14 days ahead. On drives that didn't fail, they rose on 15 of 730 across seven years.
  Reported and offline uncorrectables come later, a median 5 and 7 days ahead. Of the 19 failures before December
  2025, 4 ever showed reallocated blocks and none showed uncorrectables. This is a new failure mode for this model,
  not more of the old one.
- **CUSUM.** The main study's prospective CUSUM (rate ratio 2, threshold 3, trailing 52-week baseline), run on the
  MX500 alone, alarms in the week of 22 December 2025, after the first 5 failures. It gave one false alarm, in April
  2025. A version whose expected count comes from age and wear, refitted each quarter on the data before it, alarms
  the same week with no earlier false alarm (`mx500_cusum.csv`).
- **Ranking.** On 30 November 2025, 718 MX500s were in service. Ranked by unwrapped wear, the top 10% held 25 of the
  37 failures to come (ROC-AUC 0.82). Ranked by raw 202, the top 10% held 15 (0.59). The 50 slow-counter drives in
  service held 28. The 663 normal-counter drives under 200% held 9.

**The Weibull.** On fleet ages, the MX500 shape is 2.17 (1.69 to 2.74), against 1.97 (1.52 to 2.48) on power-on
ages: the same wear-out, a little steeper.

For whoever runs these drives, the order of replacement is the slow-counter MX500s first, then any MX500 past about
200%, read from 173 or from 202 unwrapped. 22 slow-counter drives were still in service at the end of August 2026,
at a median 276% used. A reallocated-block count above zero is a two-week warning on this failure mode.

**Caveats.**

- **The variant isn't identified.** "Slow counter" is a marker found in the data, not a firmware or part number. It
  could be several things that happen to travel together.
- **Four years of age.** The slow-counter drives entered the fleet from November 2021 to August 2022, so they reach
  four years of fleet age from November 2025 to August 2026. A change inside the drive at about four years can't be
  told apart from a change in December 2025. But the 73 normal-counter
  drives in the cluster vaults reached the same age at the same time and didn't fail.
- **Swaps, not flags.** From 2025 a failure is a pod swap (above), so the window's failures and the earlier ones are
  counted differently. The media errors on the swapped drives, and the flat rates of the other models, say the swaps
  are failures.
- **Few failures.** 56 MX500 failures in all, 37 of them in the window, so the intervals are wide.

## Reproduce

```
conda activate bbrel
PYTHONPATH=src python -m bbrel.ssd                  # load the boot drive-days from data/raw/ (archives from 2018)
PYTHONPATH=src python -m bbrel.ssd --combine        # data/ssd/drive_days.parquet and the drive table
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/ssd_study.py
PYTHONPATH=src python scripts/ssd_study.py --figure                                          # figure 56
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/ssd_study.py --figure

PYTHONPATH=src python -m bbrel.ssd --pods           # pod placement from Q2 2023, data/ssd/pods/
PYTHONPATH=src python scripts/boot_exits.py         # exits by what the pod did; data/ssd/boot_exits.parquet
PYTHONPATH=src python -m bbrel.ssd --extended       # drive table to 2026-08-31 with swaps as failures
PYTHONPATH=src python scripts/ssd_study.py --extended
PYTHONPATH=src python scripts/ssd_wear_model.py
PYTHONPATH=src python scripts/ssd_wear_model.py --figure                                     # figure 57
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/ssd_wear_model.py --figure
PYTHONPATH=src python scripts/mx500_cluster.py
PYTHONPATH=src python scripts/mx500_cluster.py --figure                                      # figure 59
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/mx500_cluster.py --figure
```

The boot drive-days (300 MB) stay in `data/ssd/`, which is not committed. The drive table also needs
`data/history/` to find the models that ever report 4 TB or more.
