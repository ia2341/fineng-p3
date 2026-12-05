"""Hash-checked loaders for the raw files listed in config.toml under [data.raw.*].

Two rules from AGENTS.md are enforced here, so no script can break them by accident:
  * raw files are untouched: the SHA-256 of each file must match config.toml;
  * information cutoff: rows dated after the close of 19 Nov 2026 are dropped at load time,
    and the result is asserted to end on or before the cutoff.
Cleaning (split checks, gaps, outliers) belongs in later code, not here.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import pandas as pd

from src.config import CFG, CUTOFF, PATHS


class RawDataError(RuntimeError):
    pass


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def raw_names() -> list[str]:
    return list(CFG["data"]["raw"].keys())


def raw_spec(name: str) -> dict:
    try:
        return CFG["data"]["raw"][name]
    except KeyError:
        raise RawDataError(f"{name!r} is not listed under [data.raw] in config.toml") from None


def verify_raw(name: str) -> Path:
    """Path of a raw file after checking its hash against config.toml."""
    spec = raw_spec(name)
    path = PATHS["raw"] / spec["file"]
    if not path.exists():
        raise RawDataError(f"missing raw file {path}; see data/raw/SOURCES.md for how to get it")
    actual = sha256(path)
    if actual != spec["sha256"]:
        raise RawDataError(
            f"{path.name}: SHA-256 {actual} does not match config.toml ({spec['sha256']}). "
            "Raw files must stay untouched; if this is a new download, log it in DECISIONS.md "
            "and update the hash."
        )
    return path


def load_raw_csv(name: str, *, apply_cutoff: bool = True, record=None,
                 cutoff: dt.date | None = None) -> pd.DataFrame:
    """Read a raw CSV, parse its date column into 'date', and cut it at the cutoff.

    apply_cutoff=False is allowed only for data checks that look past the cutoff on purpose
    (none planned); the run record notes it. cutoff= sets an earlier date, as the
    past-contract test does when it refits at each trade date.
    """
    spec = raw_spec(name)
    path = verify_raw(name)
    df = pd.read_csv(path)
    date_col = spec["date_col"]
    df.insert(0, "date", pd.to_datetime(df.pop(date_col), format="%Y-%m-%d"))
    df = df.sort_values("date", kind="stable").reset_index(drop=True)

    rows_in_file = len(df)
    limit = cutoff or CUTOFF
    if apply_cutoff:
        if limit > CUTOFF:
            raise RawDataError(f"cutoff {limit} is after the information cutoff {CUTOFF}")
        df = df[df["date"] <= pd.Timestamp(limit)].reset_index(drop=True)
        assert df["date"].max() <= pd.Timestamp(limit), "cutoff not applied"

    if record is not None:
        note = (f"{rows_in_file - len(df)} rows after {limit} dropped" if apply_cutoff
                else "NO CUTOFF APPLIED")
        record.input(path, sha256=spec["sha256"],
                     start=df["date"].min().date() if len(df) else None,
                     end=df["date"].max().date() if len(df) else None,
                     rows=len(df), note=note)
    return df
