"""Reliability analysis of Backblaze Drive Stats."""

import os as _os

# DuckDB limits for the large scans. The defaults suit the one-year study on a 32 GB machine; the
# full history needs more, e.g. BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16.
DUCKDB_MEMORY = _os.environ.get("BBREL_DUCKDB_MEMORY", "16GB")
DUCKDB_THREADS = int(_os.environ.get("BBREL_DUCKDB_THREADS", "6"))
