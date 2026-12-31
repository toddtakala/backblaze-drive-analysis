"""The A/B test's arithmetic and the factorial design, on made-up numbers."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbrel import abtest, doe

INF = math.inf


def test_cost_counts_a_swap_before_a_failure_and_nothing_for_a_quiet_drive():
    #          quiet  swapped  caught  unplanned  alarm on the failure day  alarm after the failure
    alarm = [INF, 5, 5, INF, 9, 12]
    fail = [INF, INF, 9, 9, 9, 9]
    assert abtest.cost(alarm, fail).tolist() == [0, 1, 1, 10, 10, 10]
    assert abtest.cost(alarm, fail, cost_ratio=20).tolist() == [0, 1, 1, 20, 20, 20]


def test_cost_by_an_earlier_day_only_counts_what_has_happened():
    alarm, fail = [5, 5, INF], [INF, 9, 9]
    assert abtest.cost(alarm, fail, through=4).tolist() == [0, 0, 0]
    assert abtest.cost(alarm, fail, through=5).tolist() == [1, 1, 0]
    assert abtest.cost(alarm, fail, through=9).tolist() == [1, 1, 10]


def test_arm_is_reproducible_and_close_to_half():
    arms = [abtest.arm(f"S{i}", "salt") for i in range(20000)]
    assert arms == [abtest.arm(f"S{i}", "salt") for i in range(20000)]
    assert abtest.srm(arms.count("A"), arms.count("B")) > 0.001
    assert arms != [abtest.arm(f"S{i}", "other salt") for i in range(20000)]


def test_assignment_hash_ignores_order_and_sees_one_changed_arm():
    serials, arms = ["b", "a", "c"], ["A", "B", "A"]
    assert abtest.assignment_hash(serials, arms) == abtest.assignment_hash(["a", "b", "c"], ["B", "A", "A"])
    assert abtest.assignment_hash(serials, arms) != abtest.assignment_hash(serials, ["A", "B", "B"])


def test_sample_ratio_check_flags_a_lopsided_split():
    assert abtest.srm(5000, 5000) == 1
    assert abtest.srm(5300, 4700) < 0.001


def test_boundaries_are_strict_early_and_spend_five_percent_over_all_looks():
    assert abtest.obrien_fleming(2) == pytest.approx([2.796, 1.977], abs=0.002)
    bounds = abtest.obrien_fleming(4)
    assert bounds == pytest.approx([4.048, 2.862, 2.337, 2.024], abs=0.002)
    rng = np.random.default_rng(1)
    z = np.cumsum(rng.standard_normal((400_000, 4)), axis=1) / np.sqrt(np.arange(1, 5))     # each look holds the earlier looks' data
    assert (np.abs(z) > bounds).any(axis=1).mean() == pytest.approx(0.05, abs=0.003)
    assert (np.abs(z) > 1.96).any(axis=1).mean() == pytest.approx(0.126, abs=0.005)


def test_power_and_detectable_difference_agree():
    se = 0.5
    assert abtest.power(abtest.detectable(se), se) == pytest.approx(0.80, abs=0.001)
    assert abtest.power(0, se) == pytest.approx(0.05, abs=0.001)
    n = abtest.drives_per_arm(0.1, 1.0, 1.2)
    assert abtest.power(0.1, math.sqrt(1.0 / n + 1.44 / n)) == pytest.approx(0.80, abs=0.001)


def test_drive_years_needed_grow_fourfold_when_the_effect_halves():
    assert abtest.drive_years_per_arm(0.0141, 0.2) == pytest.approx(25_050, rel=0.01)
    assert abtest.drive_years_per_arm(0.0141, 0.1) / abtest.drive_years_per_arm(0.0141, 0.2) == pytest.approx(4.2, abs=0.2)


def test_compare_finds_a_real_difference_and_paired_is_tighter():
    rng = np.random.default_rng(2)
    base = rng.exponential(1, 20_000)
    a, b = base + rng.normal(0, 0.1, 20_000), base - 0.05 + rng.normal(0, 0.1, 20_000)
    split = abtest.compare(a[:10_000], b[10_000:])
    both = abtest.paired(a, b)
    assert both["diff"] == pytest.approx(-0.05, abs=0.01)
    assert both["se"] < split["se"] / 5


def test_a_rule_is_the_earliest_of_its_signals():
    frame = pd.DataFrame({"first_pending1_1": [3, np.nan, np.nan], "first_pending8_1": [7, np.nan, np.nan], "first_uncorrectable_1": [np.nan, 4, np.nan],
                          "first_realloc_1": [2, np.nan, np.nan], "first_pending1_2": [4, np.nan, np.nan], "first_uncorrectable_2": [np.nan, 5, np.nan]})
    assert abtest.alarm_day(frame, abtest.RULE_A).tolist() == [3, 4, INF]
    assert abtest.alarm_day(frame, {**abtest.RULE_A, "realloc": True}).tolist() == [2, 4, INF]
    assert abtest.alarm_day(frame, {**abtest.RULE_A, "two_days": True}).tolist() == [4, 5, INF]
    assert abtest.alarm_day(frame, {**abtest.RULE_A, "pending_min": 8, "uncorrectable": False}).tolist() == [7, INF, INF]
    assert "two days" in abtest.describe_rule({**abtest.RULE_A, "two_days": True})


def test_aa_splits_hold_five_percent_at_one_look_and_not_when_days_are_drives():
    rng = np.random.default_rng(3)
    n = 4000
    fail = np.where(rng.random(n) < 0.05, rng.integers(1, 92, n), INF)
    alarm = np.where(rng.random(n) < 0.04, rng.integers(1, 92, n), INF)
    checkpoints = list(range(7, 91, 7)) + [45, 91]
    checkpoints.sort()
    costs = np.column_stack([abtest.cost(alarm, fail, t) for t in checkpoints])
    flagged = np.where(np.isfinite(alarm), 92 - np.minimum(alarm, 91), 0).astype(float)        # an alarm, once raised, stays up
    rates = abtest.rejection_rates(costs, flagged, np.full(n, 91.0), [checkpoints.index(45), checkpoints.index(91)], abtest.obrien_fleming(2), 1500, 4)
    assert rates["one look at the end"] == pytest.approx(0.05, abs=0.02)
    assert rates["the planned looks at their boundaries"] == pytest.approx(0.05, abs=0.02)
    assert rates["a look at every checkpoint"] > 0.12
    assert rates["drive-days treated as independent"] > 0.5


def test_factorial_finds_the_effects_it_was_given_and_no_others():
    design = doe.full_factorial(4)
    names = list("abcd")
    assert len(design) == 16 and sorted(map(tuple, design)) == sorted(set(map(tuple, design)))
    rng = np.random.default_rng(5)
    y = np.stack([20 + q + 3 * design[:, 0] - 2 * design[:, 1] * design[:, 2] + rng.normal(0, 0.2, 16) for q in range(8)])   # q: a block effect
    table = doe.effects(y, design, names)
    assert set(table[table.active].term) == {"a", "b × c"}
    assert table.set_index("term").effect["a"] == pytest.approx(6, abs=0.3)
    assert table.set_index("term").effect["b × c"] == pytest.approx(-4, abs=0.3)
    predicted = doe.predict(design, names, table, y.mean())
    best = design[predicted.argmin()]
    assert best[0] == -1 and best[1] * best[2] == 1


def test_a_half_fraction_keeps_half_the_runs_and_estimates_main_effects():
    design = doe.full_factorial(4)
    names = list("abcd")
    part = doe.fraction(design, names, {"d": ("a", "b", "c")})
    assert part.sum() == 8
    y = np.stack([10 + 2 * design[:, 0] + 0.5 * design[:, 3] for _ in range(3)]) + np.arange(3)[:, None]
    small = doe.effects(y[:, part], design[part], names, order=1).set_index("term").effect
    assert small["a"] == pytest.approx(4) and small["d"] == pytest.approx(1) and small["b"] == pytest.approx(0)


def test_outcomes_finds_each_signals_first_day_and_leaves_out_drives_with_a_recent_signal(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ab_test

    from datetime import date, timedelta

    freeze, days = date(2024, 9, 30), range(-40, 21)
    quiet = dict(failure=0, pending_sectors=0, offline_uncorrectable=0, reported_uncorrectable=0, reallocated_sectors=0, command_timeout=0, udma_crc_errors=0)

    def drive(serial, **changes):                           # changes: column -> {day: value from that day on}
        rows = []
        for d in days:
            row = {"date": freeze + timedelta(days=d), "day": d, "serial_number": serial, **quiet}
            for col, steps in changes.items():
                for start, value in steps.items():
                    if d >= start:
                        row[col] = value
            rows.append(row)
        return rows

    rows = (drive("quiet")
            + drive("pending", pending_sectors={5: 2, 9: 8})                      # a pending sector on day 5, eight of them on day 9
            + [r for r in drive("fails", reported_uncorrectable={7: 1}, failure={12: 1}) if r["day"] <= 12]
            + drive("grows", reallocated_sectors={3: 4})                          # grew once on day 3: a signal for 7 days, on its second day from day 4
            + drive("blip", udma_crc_errors={6: 1})
            + drive("already", pending_sectors={-10: 1})                          # a signal ten days before the freeze: not in the test
            + [r for r in drive("gone") if r["day"] < 0])   # left before the freeze
    dd, dr = tmp_path / "drive_days.parquet", tmp_path / "drives.parquet"
    pd.DataFrame(rows).drop(columns="day").to_parquet(dd)
    pd.DataFrame({"serial_number": ["quiet", "pending", "fails", "grows", "blip", "already", "gone"], "model": "M", "manufacturer": "X", "capacity_tb": 16.0,
                  "age_ok": True, "entry_age_d": 100, "first_date": freeze - timedelta(days=40)}).to_parquet(dr)

    o = ab_test.outcomes("2024-09-30", "2024-10-20", dd, dr).set_index("serial_number")
    assert sorted(o.index) == ["blip", "fails", "grows", "pending", "quiet"]
    assert o.age_d["quiet"] == 140
    assert (o.first_pending1_1["pending"], o.first_pending1_2["pending"], o.first_pending8_1["pending"]) == (5, 6, 9)
    assert (o.first_uncorrectable_1["fails"], o.fail["fails"], o.days["fails"]) == (7, 12, 12)
    assert (o.first_realloc_1["grows"], o.first_realloc_2["grows"]) == (3, 4)
    assert o.first_crc_1["blip"] == 6 and pd.isna(o.first_timeout_1["blip"])
    assert o.loc["quiet"].filter(like="first_").isna().all() and o.days["quiet"] == 20

    in_use, with_growth = abtest.RULE_A, {**abtest.RULE_A, "realloc": True}
    frame = o.reset_index()
    fail = ab_test.day(frame.fail)
    cost = dict(zip(frame.serial_number, abtest.cost(abtest.alarm_day(frame, in_use), fail)))
    assert cost == {"blip": 0, "fails": 1, "grows": 0, "pending": 1, "quiet": 0}
    assert dict(zip(frame.serial_number, abtest.cost(abtest.alarm_day(frame, with_growth), fail)))["grows"] == 1
    only = ab_test.outcomes("2024-09-30", "2024-10-20", dd, dr, only=pd.Series(["already", "quiet"]))
    assert sorted(only.serial_number) == ["already", "quiet"]
