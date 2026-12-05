"""Run records and the number registry.

Every script wraps its work in one RunRecord:

    from src.runlog import RunRecord

    with RunRecord("05_baseline_gbm", "Constant-volatility baseline") as run:
        df = load_raw_csv("VTI_prices", record=run)        # logs file, hash, date range
        run.param(sigma=0.18, n_paths=n)
        run.seed_used("test", fund="VTI", n=n)
        run.save_table(results, "baseline_gbm_summary")    # outputs/tables/<name>.csv
        run.number("VTI.unhedged.Pstar", 4.12, se=0.03, unit="USD",
                   desc="P* of the unhedged book, VTI, GBM baseline",
                   source="outputs/tables/baseline_gbm_summary.csv")

On exit it writes outputs/runs/<name>_run.json (inputs with date ranges, parameters, seeds,
files written, git commit, package versions, run time, status) and, if the run succeeded,
outputs/numbers/<name>.csv. scripts/99_collect_numbers.py merges the registry into
outputs/numbers.csv and report/numbers.tex, and writes the number-to-script map in
DECISIONS.md. The report and the deck take every number from there, never by hand.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import pandas as pd

from src.config import PATHS, ROOT, config_sha256, quick_mode

NUMBER_COLUMNS = ["key", "value", "se", "unit", "fmt", "description", "script", "source_file"]
PACKAGES = ["numpy", "scipy", "pandas", "matplotlib"]


def rel(path: str | Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _git_state() -> dict:
    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""

    try:
        commit = git("rev-parse", "--short", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "", None
    return {"commit": commit or None, "uncommitted_changes": dirty}


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _jsonable(x):
    if isinstance(x, Path):
        return rel(x)
    if isinstance(x, (dt.date, dt.datetime, pd.Timestamp)):
        return x.isoformat()
    if hasattr(x, "item") and callable(x.item):  # numpy scalar
        return x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


class RunRecord:
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.inputs: list[dict] = []
        self.outputs: list[str] = []
        self.params: dict = {}
        self.seeds: list[dict] = []
        self.numbers: list[dict] = []
        self.notes: list[str] = []

    # context manager -------------------------------------------------------------------
    def __enter__(self) -> "RunRecord":
        self._t0 = time.time()
        self._started = dt.datetime.now().astimezone()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        ok = exc_type is None
        if ok and self.numbers:
            self._write_numbers()
        self._write_record("ok" if ok else f"failed: {exc_type.__name__}: {exc}")
        return False  # never swallow the error

    # logging ---------------------------------------------------------------------------
    def input(self, path: str | Path, *, sha256: str | None = None, start=None, end=None,
              rows: int | None = None, note: str = "") -> None:
        """Log a data file read, with the date range actually used after any cutoff."""
        self.inputs.append({"file": rel(path), "sha256": sha256, "first_date": start,
                            "last_date": end, "rows": rows, "note": note})

    def param(self, **kwargs) -> None:
        self.params.update(kwargs)

    def seed_used(self, purpose: str, fund: str | None = None, n: int | None = None) -> None:
        from src.config import seed
        self.seeds.append({"purpose": purpose, "seed": seed(purpose), "fund": fund, "n_paths": n})

    def note(self, text: str) -> None:
        self.notes.append(text)

    def output(self, path: str | Path) -> Path:
        self.outputs.append(rel(path))
        return Path(path)

    def save_table(self, df: pd.DataFrame, name: str, index: bool = False, **kwargs) -> Path:
        path = PATHS["tables"] / f"{name}.csv"
        df.to_csv(path, index=index, **kwargs)
        return self.output(path)

    def save_figure(self, fig, name: str, dpi: int = 200) -> Path:
        path = PATHS["figures"] / f"{name}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        return self.output(path)

    def number(self, key: str, value: float, *, unit: str = "", desc: str = "",
               se: float | None = None, fmt: str = ".2f", source: str | Path | None = None) -> None:
        """Register one number the report or deck may quote. Keys look like 'VTI.hedged.Pstar'."""
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"number {key!r} is not finite: {value}")
        if any(n["key"] == key for n in self.numbers):
            raise ValueError(f"number {key!r} registered twice in {self.name}")
        format(value, fmt)  # fail now on a bad format string
        self.numbers.append({
            "key": key, "value": value, "se": None if se is None else float(se), "unit": unit,
            "fmt": fmt, "description": desc, "script": self.name,
            "source_file": rel(source) if source is not None else "",
        })

    # writers ---------------------------------------------------------------------------
    def _suffix(self) -> str:
        return "_quick" if quick_mode() else ""

    def _write_numbers(self) -> None:
        path = PATHS["numbers"] / f"{self.name}{self._suffix()}.csv"
        pd.DataFrame(self.numbers, columns=NUMBER_COLUMNS).to_csv(path, index=False)
        self.outputs.append(rel(path))

    def _write_record(self, status: str) -> None:
        path = PATHS["runs"] / f"{self.name}{self._suffix()}_run.json"
        record = {
            "script": self.name,
            "description": self.description,
            "status": status,
            "quick_mode": quick_mode(),
            "started": self._started,
            "seconds": round(time.time() - self._t0, 2),
            "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
            "git": _git_state(),
            "config_sha256": config_sha256(),
            "versions": _versions(),
            "inputs": self.inputs,
            "params": self.params,
            "seeds": self.seeds,
            "outputs": self.outputs,
            "numbers": [n["key"] for n in self.numbers],
            "notes": self.notes,
        }
        path.write_text(json.dumps(_jsonable(record), indent=2) + "\n")
