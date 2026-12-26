"""An AIAG-VDA FMEA for monitoring and system response (FMEA-MSR), scored from field data.

The AIAG & VDA FMEA Handbook (2019) and SAE J1739-2021, which follows it, add a supplemental FMEA-MSR to the design
FMEA for faults that occur in service and are caught by diagnostic monitoring, with a system response that replaces
the original effect by a milder one. A drive fleet is that case: SMART is the monitoring, a planned swap or an
erasure-coded rebuild is the response. The design FMEA's own detection rating (D) scores verification before
release, which Drive Stats says nothing about; FMEA-MSR's monitoring rating (M) scores detection and response in
service, which it measures. So the risk is rated on severity (S), frequency (F) and monitoring (M), and ranked with
the Action Priority (AP) instead of the RPN.

The handbook's rating tables leave a column for each company's own examples. The scales below are this project's,
written for a storage fleet:

* S, the effect on customers' data and on the group of drives that stores it.
* F, the probability per item (drive or erasure-coded group) over a 5-year service life; below 0.1 %, the
  expected number of occurrences across the fleet, as the handbook's lower frequency ratings do.
* M, the share of occurrences detected and responded to before the effect, within the fault-tolerant time:
  for a drive, an alarm at least 7 days before it fails, time to plan a swap; for a group that has used all its
  parity, the rebuild finishing before more data is lost.

The study ranked its rows with the sample AP table for FMEA-MSR (AIAG & VDA FMEA Handbook, 2019; reprinted in SAE
J1739-2021, Appendix K). That table is copyrighted, so it isn't in this repository. `action_priority` reads it from
`data/fmea_msr_ap.csv` (columns S, F, M, AP; one row per combination), which you fill in from your own copy; without
the file every AP is "n/a" and the ratings and RPN are unaffected. `rpn` is S x F x M, kept only to show where the RPN would rank the same rows differently.
"""
from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

AP_TABLE = Path(__file__).resolve().parents[2] / "data" / "fmea_msr_ap.csv"

LIFE_Y = 5.0

SEVERITY = {
    10: "Permanent loss of customer data",
    9: "Customer data unavailable beyond a service commitment",
    8: "Customer data temporarily unavailable, or reads fail",
    7: "Group running with no parity left: one more failure loses data",
    6: "Customer-visible slowdown (many groups rebuilding)",
    5: "Unplanned drive failure: the group runs on reduced parity until rebuilt",
    4: "Planned replacement before failure, full redundancy kept",
    3: "Healthy drive replaced on a false alarm (spare and labour)",
    2: "Alarm investigated, no action",
    1: "No discernible effect",
}

# (rating, lower bound of the per-item probability over the service life, wording)
FREQUENCY = [
    (10, 0.20, "20 % or more of items, or unknown"),
    (9, 0.10, "10-20 %: likely"),
    (8, 0.05, "5-10 %: often"),
    (7, 0.02, "2-5 %: frequently"),
    (6, 0.01, "1-2 %: somewhat frequently"),
    (5, 0.001, "0.1-1 %: occasionally"),
]
FREQUENCY_FLEET = [
    (4, 10.0, "under 0.1 %, but 10 or more expected across the fleet: rarely"),
    (3, 1.0, "1-10 expected across the fleet: isolated cases"),
    (2, 0.0, "fewer than 1 expected across the fleet"),
]

# (rating, lower bound of the share detected and responded to within the fault-tolerant time)
MONITORING = [
    (1, 0.999, "99.9 % or more, automatic: reliable"),
    (2, 0.99, "99-99.9 %: very high"),
    (3, 0.95, "95-99 %: high"),
    (4, 0.90, "90-95 %: moderately high"),
    (5, 0.80, "80-90 %: moderate"),
    (6, 0.65, "65-80 %: moderate"),
    (7, 0.45, "45-65 %: moderately low"),
    (8, 0.25, "25-45 %: low"),
    (9, 0.10, "10-25 %: very low"),
]
MONITORING_NONE = (10, "under 10 %, or no monitoring: not effective")


def life_probability(rate_per_year: float, years: float = LIFE_Y) -> float:
    """Probability of at least one occurrence over the service life, for a constant annual rate."""
    return 1.0 - math.exp(-rate_per_year * years)


def frequency_rating(p_item: float, fleet_items: float) -> int:
    """F from the per-item probability over the service life and the number of items in the fleet."""
    if p_item <= 0:
        return 1
    for r, lo, _ in FREQUENCY:
        if p_item >= lo:
            return r
    expected = p_item * fleet_items
    for r, lo, _ in FREQUENCY_FLEET:
        if expected >= lo:
            return r
    return 2


def monitoring_rating(share: float) -> int:
    """M from the share of occurrences detected and responded to within the fault-tolerant time."""
    share = round(share, 9)   # a share computed to sit on a band edge stays in that band
    for r, lo, _ in MONITORING:
        if share >= lo:
            return r
    return MONITORING_NONE[0]


@lru_cache(maxsize=1)
def _ap_table() -> dict[tuple[int, int, int], str] | None:
    if not AP_TABLE.exists():
        return None
    with AP_TABLE.open(newline="") as fh:
        return {(int(r["S"]), int(r["F"]), int(r["M"])): r["AP"] for r in csv.DictReader(fh)}


def action_priority(s: int, f: int, m: int) -> str:
    """H, M or L from your own copy of the handbook's FMEA-MSR table (see AP_TABLE), or "n/a" without one."""
    table = _ap_table()
    return "n/a" if table is None else table[(s, f, m)]


def rpn(s: int, f: int, m: int) -> int:
    return s * f * m


def score(rows: list[dict]) -> pd.DataFrame:
    """Rate each failure chain. Each row needs severity, p_item (probability per item over the service life),
    fleet_items and monitored (share detected and responded to in time); other keys are carried through."""
    t = pd.DataFrame(rows)
    t["expected_in_fleet"] = t.p_item * t.fleet_items
    t["F"] = [frequency_rating(p, n) for p, n in zip(t.p_item, t.fleet_items)]
    t["M"] = [monitoring_rating(x) for x in t.monitored]
    t["S"] = t.severity.astype(int)
    t["AP"] = [action_priority(s, f, m) for s, f, m in zip(t.S, t.F, t.M)]
    t["RPN"] = [rpn(s, f, m) for s, f, m in zip(t.S, t.F, t.M)]
    return t


def ure_rate_for(survive: float, read_bits: float) -> float:
    """Unrecoverable-read rate per bit at which a full read of read_bits succeeds with probability `survive`."""
    return -math.log(survive) / read_bits
