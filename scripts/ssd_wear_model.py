"""SSD wear or age? Failures by age and by endurance used, as both change day by day (docs/ssd.md).

    PYTHONPATH=src python scripts/ssd_study.py --extended      # first: data/ssd/extended/
    PYTHONPATH=src python scripts/ssd_wear_model.py
    PYTHONPATH=src python scripts/ssd_wear_model.py --figure     # figure 57 from the tables

Drives past their rated endurance are also the oldest, so a higher rate after it could be age. Each drive-day goes
into an age band (fleet age: power-on hours on the first day here plus calendar days since, because one MX500 variant's
power-on counter runs slow) and a wear band (share of rated endurance used, the model's own counter, with the MX500's
one-byte counter unwrapped: ssd_study.WEAR), and a
Poisson GLM with a drive-years offset asks whether wear adds to age, and age to wear (likelihood-ratio tests).
Writes are not reported usably for these SSDs (the MX500 has no 241, the Seagates report it in units that round to
nothing), but the wear counter is a direct measure of the flash writes used.

Sensitivities: the flagged years only (to 2024); and without the vaults 1163 to 1170, where 20 of the 37 MX500
swaps from December 2025 to August 2026 happened.
Writes reports/tables/ssd_wear_model.csv and reports/ssd_wear_model.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).parent))

from bbrel import ssd  # noqa: E402
import ssd_study as st  # noqa: E402

AGE_EDGES = [0, 1, 2, 3, 4, 99]
WEAR_EDGES = [-1e9, 50, 100, 150, 1e9]
CLUSTER_VAULTS = tuple(range(1163, 1171))
MODELS = {k: v for k, v in st.WEAR.items() if k in ("CT250MX500SSD1", "Seagate BarraCuda 120 SSD ZA250CM10003")}


def cells(con, model: str, expr: str, ok: set) -> pd.DataFrame:
    con.register("ok", pd.DataFrame({"serial_number": sorted(ok)}))
    pods = f"read_parquet('{ssd.PODS}/data_*.parquet')"
    q = f"""
      WITH cl AS (SELECT DISTINCT b.serial_number
                  FROM (SELECT vault_id, unnest(boot) AS b FROM {pods}) WHERE vault_id IN {CLUSTER_VAULTS}),
           -- fleet age: the power-on hours of the drive's first day here, plus the calendar days since (one MX500
           -- variant's power-on counter gains about 9.5 hours a day; scripts/mx500_cluster.py)
           x AS (SELECT d.serial_number, d.date,
                        (first_value(d.power_on_hours IGNORE NULLS) OVER w / 24.0 + (d.date - min(d.date) OVER w))
                            / 365.25 AS age_y,
                        ({expr}) AS used, coalesce(d.failure, false) AS failure
                 FROM '{st.DAILY}' d SEMI JOIN ok USING (serial_number)
                 WHERE d.model = '{model}' AND d.date BETWEEN DATE '{ssd.START}' AND DATE '{st.END}'
                 WINDOW w AS (PARTITION BY d.serial_number ORDER BY d.date
                              ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)),
           -- carry the last wear reading over the odd missing day
           y AS (SELECT *, last_value(used IGNORE NULLS) OVER (PARTITION BY serial_number ORDER BY date) AS u FROM x)
      SELECT CASE {' '.join(f"WHEN age_y < {b} THEN '{a}-{b}'" for a, b in zip(AGE_EDGES[:-1], AGE_EDGES[1:]))} END
                 AS age,
             CASE WHEN u < 50 THEN 'under 50' WHEN u < 100 THEN '50-100' WHEN u < 150 THEN '100-150'
                  ELSE '150 and over' END AS wear,
             date >= DATE '{ssd.SWAP_FROM}' AS swap_era,
             serial_number IN (SELECT serial_number FROM cl) AS cluster,
             count(*) / 365.25 AS drive_years, sum(failure::INT) AS failures
      FROM y WHERE u IS NOT NULL AND age_y >= 0 GROUP BY ALL"""
    return con.execute(q).df()


def fit(c: pd.DataFrame) -> dict:
    c = c.groupby(["age", "wear"], as_index=False)[["drive_years", "failures"]].sum()
    c = c[c.drive_years > 0]
    off = np.log(c.drive_years)
    kw = dict(data=c, family=sm.families.Poisson(), offset=off)
    both = smf.glm("failures ~ C(age) + C(wear, Treatment('under 50'))", **kw).fit()
    age = smf.glm("failures ~ C(age)", **kw).fit()
    wear = smf.glm("failures ~ C(wear, Treatment('under 50'))", **kw).fit()
    p_wear = float(chi2.sf(2 * (both.llf - age.llf), both.df_model - age.df_model))
    p_age = float(chi2.sf(2 * (both.llf - wear.llf), both.df_model - wear.df_model))
    ci = both.conf_int()
    rr = {k.split("[T.")[1].rstrip("]"): [float(np.exp(both.params[k])), float(np.exp(ci.loc[k, 0])),
                                         float(np.exp(ci.loc[k, 1]))]
          for k in both.params.index if k.startswith("C(wear")}
    return {"failures": int(c.failures.sum()), "drive_years": float(c.drive_years.sum()),
            "p_wear_given_age": p_wear, "p_age_given_wear": p_age, "wear_rate_ratio_vs_under_50": rr}


def monthly(con) -> pd.DataFrame:
    """MX500 failures by month: flagged (to 2024) or swapped (from 2025), in the cluster vaults or elsewhere."""
    pods = f"read_parquet('{ssd.PODS}/data_*.parquet')"
    return con.execute(f"""
      WITH v AS (SELECT b.serial_number, any_value(vault_id) AS vault_id
                 FROM (SELECT date, vault_id, unnest(boot) AS b FROM {pods}) x
                 JOIN '{ssd.OUT / 'boot_exits.parquet'}' e ON e.serial_number = x.b.serial_number AND e.l = x.date
                 GROUP BY 1)
      SELECT date_trunc('month', e.l) AS month, v.vault_id IN {CLUSTER_VAULTS} AS cluster, count(*) AS failures
      FROM '{ssd.OUT / 'boot_exits.parquet'}' e JOIN v USING (serial_number)
      WHERE e.model = 'CT250MX500SSD1' AND (e.flagged OR (e.kind = 'swapped' AND e.l >= DATE '{ssd.SWAP_FROM}'))
      GROUP BY ALL ORDER BY 1""").df()


def main() -> None:
    st.DAILY, st.DRIVES, st.END = ssd.EXT / "drive_days.parquet", ssd.EXT / "drives.parquet", ssd.EXT_END
    con = st.connect()
    d, _ = st.drives(con)
    out, rows = {}, []
    for model, expr in MODELS.items():
        c = cells(con, model, expr, set(d[d.age_used].serial_number))
        tab = c.groupby(["age", "wear"], as_index=False)[["drive_years", "failures"]].sum()
        tab["afr_pct"] = 100 * tab.failures / tab.drive_years
        rows.append(tab.assign(model=model))
        print(model)
        print(tab.pivot_table(index="age", columns="wear", values=["failures", "drive_years"], aggfunc="sum")
              .round(0).to_string(), flush=True)
        out[model] = {"all": fit(c), "flagged years only": fit(c[~c.swap_era]),
                      "without vaults 1163-1170": fit(c[~c.cluster])}
        print(json.dumps(out[model], indent=1), flush=True)
    pd.concat(rows).to_csv(st.TABLES / "ssd_wear_model.csv", index=False)
    monthly(con).to_csv(st.TABLES / "ssd_mx500_monthly.csv", index=False)
    Path("reports/ssd_wear_model.json").write_text(json.dumps(
        {"window": [ssd.START, ssd.EXT_END], "age_edges_y": AGE_EDGES, "wear_edges_pct": [50, 100, 150],
         "cluster_vaults": list(CLUSTER_VAULTS), "models": out}, indent=1) + "\n")


def figure() -> None:
    """57: boot drives to August 2026, and SSD wear against age."""
    import json as _json
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    T = st.TABLES
    ex = pd.read_csv(T / "boot_exits.csv")
    ag, ag0 = pd.read_csv(T / "ssd_ext_age.csv"), pd.read_csv(T / "ssd_age.csv")
    wm = _json.loads(Path("reports/ssd_wear_model.json").read_text())["models"]
    mo = pd.read_csv(T / "ssd_mx500_monthly.csv", parse_dates=["month"])
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.6))
    (a1, a2), (a3, a4) = axs
    col = {"SSD": SERIES[0], "boot HDD": SERIES[1]}

    # a: flagged failures and pod swaps by year
    for j, g in enumerate(("SSD", "boot HDD")):
        for k, (name, mk, ls) in enumerate((("flagged failures", "o", "-"), ("swaps", "s", "--"))):
            t = ex[(ex.group == g) & (ex["count"] == name)].sort_values("year")
            x = t.year + (2 * j + k - 1.5) * 0.06
            a1.errorbar(x, t.rate_pct, yerr=[t.rate_pct - t.lo, t.hi - t.rate_pct], fmt=mk + ls, ms=6, lw=1.8,
                        capsize=3, color=col[g], mfc=col[g] if k == 0 else "none",
                        label=f"{'SSDs' if g == 'SSD' else 'boot HDDs'}, {name if k == 0 else 'pod swaps'}")
    a1.set_xticks([2023, 2024, 2025, 2026], ["2023\n(Jul–Dec)", "2024", "2025", "2026\n(Jan–Aug)"])
    a1.set_ylabel("Per drive-year, % (95% interval)")
    a1.set_ylim(-0.5, 19)
    a1.set_title("Flags stop in 2025; the swaps don't", fontsize=10)
    a1.legend(fontsize=7.5, loc="upper left", ncol=2)
    a1.text(0.98, 0.5, "a swap: the pod keeps its data drives\nand gets a new boot drive within 30 days",
            transform=a1.transAxes, ha="right", fontsize=7.5, color=TEXT_2)

    # b: SSD failure rate by age, published window and extended
    for k, (t, name, c) in enumerate(((ag0, "2019-07 to 2024 (flags)", NEUTRAL),
                                      (ag, "2019-07 to 2026-08 (swaps from 2025)", SERIES[0]))):
        t = t[(t.group == "SSD") & (t.drive_years >= 50)]
        x = (t.band_lo + t.band_hi) / 2 + (k - 0.5) * 0.1
        a2.errorbar(x, t.afr_pct, yerr=[t.afr_pct - t.afr_lo, t.afr_hi - t.afr_pct], fmt="o-", ms=6, lw=2,
                    capsize=3, color=c, label=name)
    a2.set_xlabel("Age, years (power-on hours)")
    a2.set_ylabel("SSD failures per drive-year, % (95% interval)")
    a2.set_ylim(0, 11.5)
    a2.set_title("SSDs by age: the rise past four years needed the later years", fontsize=10)
    a2.legend(fontsize=7.5, loc="upper left")
    a2.text(0.98, 0.04, "bands with 50 drive-years or more", transform=a2.transAxes, ha="right", fontsize=7.5,
            color=TEXT_2)

    # c: rate ratio by wear band at the same age
    bands = ["50-100", "100-150", "150 and over"]
    fits = [("CT250MX500SSD1", "all", "Crucial MX500", SERIES[4], "o"),
            ("CT250MX500SSD1", "without vaults 1163-1170", "MX500, without vaults 1163–1170", SERIES[4], "D"),
            ("CT250MX500SSD1", "flagged years only", "MX500, flagged years only (to 2024)", SERIES[4], "^"),
            ("Seagate BarraCuda 120 SSD ZA250CM10003", "all", "Seagate BarraCuda 120", SERIES[0], "s")]
    for k, (m, f, name, c, mk) in enumerate(fits):
        r = wm[m][f]["wear_rate_ratio_vs_under_50"]
        xs = [i + (k - 1.5) * 0.15 for i, b in enumerate(bands) if b in r]
        v = [r[b] for b in bands if b in r]
        a3.errorbar(xs, [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], fmt=mk,
                    ms=6, lw=1.6, capsize=3, color=c, mfc=c if k in (0, 3) else "none",
                    label=f"{name}: p = {wm[m][f]['p_wear_given_age']:.1g} ({wm[m][f]['failures']} failures)")
    a3.axhline(1, color=TEXT_2, lw=1, ls=":")
    a3.set_yscale("log")
    a3.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"])
    a3.set_xticks(range(3), ["50–100%", "100–150%", "150% and over"])
    a3.set_xlabel("Rated endurance used (the drive's own counter, that day; MX500 unwrapped)")
    a3.set_ylabel("Failure rate ÷ rate under 50%, same age (95% interval)")
    a3.set_title("The MX500 fails as it uses up its endurance", fontsize=10)
    a3.legend(fontsize=7, loc="upper left")

    # d: MX500 failures by month
    piv = mo.pivot_table(index="month", columns="cluster", values="failures", aggfunc="sum", fill_value=0)
    idx = pd.date_range(piv.index.min(), "2026-08-01", freq="MS")
    piv = piv.reindex(idx, fill_value=0)
    w = 25
    a4.bar(piv.index, piv.get(False, 0), width=w, color=SERIES[4], label="other vaults", zorder=3)
    a4.bar(piv.index, piv.get(True, 0), width=w, bottom=piv.get(False, 0), color=SERIES[3],
           label="vaults 1163–1170", zorder=3)
    a4.axvline(pd.Timestamp("2025-01-01"), color=TEXT_2, lw=1, ls=":")
    a4.text(pd.Timestamp("2024-12-15"), a4.get_ylim()[1] * 0.92, "flags ", ha="right", fontsize=7.5, color=TEXT_2)
    a4.text(pd.Timestamp("2025-01-15"), a4.get_ylim()[1] * 0.92, " pod swaps", ha="left", fontsize=7.5, color=TEXT_2)
    a4.set_ylabel("Crucial MX500 failures per month")
    a4.set_axisbelow(True)
    ticks = pd.date_range("2024-01-01", "2026-07-01", freq="6MS")
    a4.set_xticks(ticks, [f"{t.year}" if t.month == 1 else "Jul" for t in ticks])
    a4.set_title("MX500 failures cluster from December 2025", fontsize=10)
    a4.legend(fontsize=7.5, loc="center left")
    for ax, tag in zip((a1, a2, a3, a4), "abcd"):
        ax.text(-0.02, 1.02, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "57_ssd_wear")


if __name__ == "__main__":
    figure() if "--figure" in sys.argv else main()
