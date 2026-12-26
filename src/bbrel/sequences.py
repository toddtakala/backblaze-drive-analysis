"""Daily SMART histories for the sequence model.

A sample is a row of features_all.parquet: a drive on a day, with its 7-day failure label and its inverse-sampling
weight, so the sequence model trains and is scored on exactly the rows the logistic model is. Its input is the
drive's readings on that day and the L - 1 days before it:

  channels 0-9    the SMART values the model uses (SMART), signed log1p; 0 where missing or not reported
  channels 10-19  1 where that value is missing on a reported day, or the drive did not report that day
  channel 20      1 if the drive reported that day

The last position is the sample's own day. Days before the drive first appears are not reported. The drives
filtered here are the training pipeline's: data drives of at least 4 TB (prep.MIN_DATA_HDD_BYTES), canonical
model names. Rows after a drive's first failure never fall inside a window, because a sample is never later
than its drive's failure day.

Built in two passes so the 10 GB daily file is read once: `bucket_days` splits the readings needed by
hash(serial) into Parquet buckets; `build` loads one bucket at a time and fills every sample of its drives with
array lookups. The result is a float16 memory-mapped array, shape (samples, L, 21), and a Parquet table of the
samples in the same order.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .predict import SMART
from .prep import MIN_DATA_HDD_BYTES, connect

L_MAX = 90
N_BUCKETS = 64
CHANNELS = len(SMART) * 2 + 1
SAMPLE_COLS = ["date", "serial_number", "model", "manufacturer", "capacity_tb", "label", "fail_date", "weight"]


def bucket_of(serials: pd.Series, n: int = N_BUCKETS) -> np.ndarray:
    """The bucket bucket_days gives each serial: DuckDB's hash(serial) % n."""
    con = connect()
    con.register("s", pd.DataFrame({"i": np.arange(len(serials)), "serial_number": serials.to_numpy()}))
    # connect() turns off preserve_insertion_order, so the order has to be asked for
    return con.execute(f"SELECT (hash(serial_number) % {n})::INT AS b FROM s ORDER BY i").df().b.to_numpy()


def bucket_days(daily: Path, out: Path, start: str, end: str, n: int = N_BUCKETS) -> None:
    """Write the readings dated start..end of in-scope drives to out/bucket=<k>/, sorted by serial and date."""
    out.mkdir(parents=True, exist_ok=True)
    con = connect()
    con.execute(f"""
        COPY (
          SELECT (hash(serial_number) % {n})::INT AS bucket, serial_number,
                 (date - DATE '1970-01-01')::INT AS day, {", ".join(SMART)}
          FROM '{daily}'
          WHERE capacity_bytes >= {MIN_DATA_HDD_BYTES} AND date BETWEEN DATE '{start}' AND DATE '{end}'
          ORDER BY serial_number, date
        ) TO '{out}' (FORMAT parquet, PARTITION_BY (bucket), OVERWRITE_OR_IGNORE)""")


def transform(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def fill(samples_day: np.ndarray, samples_serial: np.ndarray, days: pd.DataFrame, L: int) -> np.ndarray:
    """Windows for samples (day numbers, serial codes) from one bucket's readings (serial codes, day, SMART),
    sorted by serial then day. Returns float32 (n, L, CHANNELS)."""
    n, k = len(samples_day), len(SMART)
    X = np.zeros((n, L, CHANNELS), dtype=np.float32)
    X[:, :, k:2 * k] = 1.0                                    # missing until a reading says otherwise
    key = days.serial.to_numpy(np.int64) * 100_000 + days.day.to_numpy(np.int64)
    vals = days[SMART].to_numpy(float)
    miss = np.isnan(vals)
    vals = np.where(miss, 0.0, transform(np.where(miss, 0.0, vals)))
    lo = np.searchsorted(key, samples_serial.astype(np.int64) * 100_000 + samples_day - L + 1, side="left")
    hi = np.searchsorted(key, samples_serial.astype(np.int64) * 100_000 + samples_day, side="right")
    counts = hi - lo
    rows = np.repeat(np.arange(n), counts)
    src = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if counts.sum() else np.zeros(0, np.int64)
    pos = days.day.to_numpy(np.int64)[src] - (samples_day[rows] - L + 1)
    X[rows, pos, :k] = vals[src]
    X[rows, pos, k:2 * k] = miss[src]
    X[rows, pos, 2 * k] = 1.0
    return X


def build(features: Path, buckets: Path, out: Path, windows: list[tuple[str, str]], L: int = L_MAX,
          n: int = N_BUCKETS) -> dict:
    """Sequences for the rows of features_all dated inside any of `windows` [(start, end), ...].

    Writes out/X.npy (float16 memmap, (samples, L, CHANNELS)), out/samples.parquet (SAMPLE_COLS plus the logistic model's
    inputs, in the same order) and out/meta.json."""
    from .service_model import BASE
    cols = list(dict.fromkeys(SAMPLE_COLS + BASE))
    f = pd.read_parquet(features, columns=cols)
    day = pd.to_datetime(f.date)
    keep = np.zeros(len(f), bool)
    for a, b in windows:
        keep |= ((day >= pd.Timestamp(a)) & (day <= pd.Timestamp(b))).to_numpy()
    s = f[keep].reset_index(drop=True)
    s["day"] = (pd.to_datetime(s.date) - pd.Timestamp("1970-01-01")).dt.days.astype(np.int64)
    s["bucket"] = bucket_of(s.serial_number, n)
    out.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype=np.float16, shape=(len(s), L, CHANNELS))
    filled = 0
    for b, g in s.groupby("bucket"):
        part = buckets / f"bucket={b}"
        days = pd.read_parquet(part, columns=["serial_number", "day"] + SMART) if part.exists() else \
            pd.DataFrame(columns=["serial_number", "day"] + SMART)
        codes = pd.Index(pd.unique(pd.concat([days.serial_number, g.serial_number])))
        days = days.assign(serial=codes.get_indexer(days.serial_number)).sort_values(["serial", "day"])
        X[g.index.to_numpy()] = fill(g.day.to_numpy(), codes.get_indexer(g.serial_number), days, L).astype(np.float16)
        filled += int(X[g.index.to_numpy(), -1, 2 * len(SMART)].astype(bool).sum())
    X.flush()
    s.drop(columns=["bucket"]).to_parquet(out / "samples.parquet")
    meta = {"samples": int(len(s)), "L": L, "channels": CHANNELS, "smart": SMART, "windows": windows,
            "own_day_reported": filled, "positives": int(s.label.sum())}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta
