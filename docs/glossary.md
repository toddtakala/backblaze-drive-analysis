# Glossary: what the report's words mean

Each definition was read from the code (`prep.py`, `alarms.py`, `retire.py`, `cohorts.py`, `weibull.py`, `afr.py`). The claim judge in
[`judge/`](../judge/README.md) works from this page.

| Term | Meaning in the report | Easy to get wrong |
|---|---|---|
| **Drive** | One serial number and one model. | Ten serial numbers appear under two models at different times; the data counts them as two drives each. |
| **Data drive** | A hard drive of 4 TB or more. | Boot drives and SSDs are left out. Backblaze's own figures use a slightly different cut. |
| **Current model** | A model still reporting in the latest quarter (Q3 2026). | The main results cover only these: 49 data-drive models. Models that left service are in the "survivorship" rerun only. |
| **Failure** | Backblaze set the drive's failure flag. | It means Backblaze took the drive as failed. It doesn't say why. |
| **First failure** | The end of a drive's life record. | 525 drives went on reporting after their first flag. Those later days are dropped from life results but kept in the daily counts. |
| **Retired** | The drive's last day comes with no failure flag and more than 30 days before the data ends. | Not a failure. Why it left isn't recorded. |
| **Age** | Power-on hours when first seen, then counted forward by the calendar. Up to a day below zero counts as new. | Not the time since it was made or bought. |
| **Trusted age** | The age can be used: hours were reported, the counter wasn't reset, and few drives of its model (1 % or less) had resets. | Drives without one still count toward failure rates, but not toward anything by age. |
| **AFR** | Failures per 100 drive-years. | A rate, not the chance that a drive fails within a year (close to it when small). It isn't adjusted for age unless the text says so. |
| **Wear-out / constant / infant mortality** | Failure rate rising, flat or falling with age, by a test on the model's Weibull shape. | "Constant" can also mean too little data to tell. |
| **Install cohort (batch)** | Same model, same datacenter, same estimated month of installation. | A stand-in. Backblaze publishes no batch numbers. |
| **Silent failure** | No media error (reallocated, pending or uncorrectable sectors) was reported on any day before the failure. | In the failure-cluster section it means none in the last 150 days. |
| **Alarm** | A drive meets a stated SMART rule. | The rule differs by section, so the text must say which. |
| **The alarm rule (rule in use)** | Alarm on a pending sector, an offline-uncorrectable sector or a reported uncorrectable error. | The action plan uses this one. |
| **The alarm rule plus growth** | The same, or reallocated sectors that grew in the last week. | It was recommended first, and dropped after the designed experiment. Older sections and the trigger comparisons use it. |
| **Pending sector** | A sector the drive failed to read and has not yet rewritten (SMART 197). | Reading it fails until it is rewritten. |
| **Catch** | The share of failures with an alarm beforehand. | It depends on the rule and on how far back an alarm counts: a year, or any time before. |
| **Planned swap** | A drive replaced on purpose while it still works. | It is the unit of cost: "62 % of the cost" means of the cost counted in planned swaps, not dollars. |
| **Cost ratio** | What an unplanned failure costs, in planned swaps (Cf/Cp). | Assumed, usually 10. Nobody has measured it for this fleet. |
| **Run to failure** | Replace a drive only when it fails. | The baseline that policies are compared with. |
| **B10 life** | The age by which 10 % of drives have failed. | Beyond the oldest drive seen, it is a projection. |
| **RED limit** | The 98th percentile of a model's own counter readings. | This study's limit, not the drive maker's threshold. |
| **Tome** | A group of 20 drives, one from each pod of a vault, that hold one set of data. | The unit that loses data. |
| **Pod, vault** | A pod is a chassis of drives; a vault is 20 pods. | |
| **17+3** | Data spread over 17 drives with 3 more for parity, so any 3 can be lost. | A fourth loss, or an unreadable sector with 3 down, loses data. |
| **Study year** | October to September, named for both years (2025–26). | Not a calendar year. |
