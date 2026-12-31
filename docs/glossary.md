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
| **Study year** | October to September, named for both years (2025–26). | Not a calendar year. |
