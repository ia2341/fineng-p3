"""Settings from config.toml, repository paths, and seeded random generators.

Usage:
    from src.config import CFG, PATHS, FUNDS, fund, rng, n_paths, quick_mode

Nothing in the code should hard-code a contract value, a seed or a path count; read it here.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config.toml"


@lru_cache(maxsize=1)
def load_config(path: str | Path = CONFIG_FILE) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def config_sha256(path: str | Path = CONFIG_FILE) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


CFG = load_config()

PATHS = {
    "root": ROOT,
    "raw": ROOT / CFG["data"]["raw_dir"],
    "processed": ROOT / CFG["data"]["processed_dir"],
    "tables": ROOT / "outputs" / "tables",
    "figures": ROOT / "outputs" / "figures",
    "numbers": ROOT / "outputs" / "numbers",
    "runs": ROOT / "outputs" / "runs",
    "cache": ROOT / "outputs" / "cache",
    "report": ROOT / "report",
    "slides": ROOT / "slides",
}

FUNDS: tuple[str, ...] = tuple(CFG["book"]["funds"])
CUTOFF: dt.date = CFG["data"]["cutoff"]
CONTRACT: dict = CFG["contract"]


def fund(name: str) -> dict:
    """Contract terms for one fund: S0, B, P, plus the shared K, r, c, gamma, N."""
    if name not in CFG["funds"]:
        raise KeyError(f"unknown fund {name!r}; expected one of {FUNDS}")
    return {**CONTRACT, **CFG["funds"][name], "name": name}


def quick_mode() -> bool:
    """True when run_all.py --quick set P3_QUICK=1. Quick results are never reported."""
    return os.environ.get("P3_QUICK", "0") == "1"


def n_paths(purpose: str) -> int:
    table = CFG["simulation"]["quick"]["n_paths"] if quick_mode() else CFG["simulation"]["n_paths"]
    return int(table[purpose])


def seed(purpose: str) -> int:
    return int(CFG["seeds"][purpose])


def rng(purpose: str, fund_name: str | None = None, extra: int = 0) -> np.random.Generator:
    """Generator for one path set.

    The stream depends only on (seed[purpose], fund, extra), so two calls with the same
    arguments give the same draws. Score every policy on paths from the same call: that is
    the common-random-numbers rule. Use fund_name=None for joint draws across funds.
    """
    fund_index = -1 if fund_name is None else FUNDS.index(fund_name)
    entropy = [seed(purpose), fund_index + 1, extra]
    return np.random.default_rng(np.random.SeedSequence(entropy))


for _p in PATHS.values():
    if isinstance(_p, Path) and _p != ROOT:
        _p.mkdir(parents=True, exist_ok=True)
