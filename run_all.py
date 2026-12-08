"""Rebuild every output from data/raw with one command.

    python run_all.py                 tests, then every scripts/NN_*.py in order, full size
    python run_all.py --quick         same with the small path counts in config.toml (never reported)
    python run_all.py --only 00 99    just these scripts (by number prefix)
    python run_all.py --from 05       scripts 05 onward
    python run_all.py --no-tests      skip pytest
    python run_all.py --clean         delete generated outputs first (data/raw is never touched);
                                      tests then run after the scripts, since some read their outputs
    python run_all.py --list          show the scripts that would run

Each script runs in its own Python process from the repository root, so no state leaks from
one step to the next. The run stops at the first failure.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
GENERATED = [ROOT / "outputs" / d for d in ("tables", "figures", "numbers", "runs", "cache")]
GENERATED += [ROOT / "data" / "processed"]
GENERATED_FILES = [ROOT / "outputs" / "numbers.csv", ROOT / "outputs" / "numbers_quick.csv",
                   ROOT / "report" / "numbers.tex"]


def discover() -> list[Path]:
    return sorted(p for p in SCRIPTS.glob("*.py") if re.match(r"^\d{2}_", p.name))


def select(scripts: list[Path], only: list[str] | None, start: str | None) -> list[Path]:
    if only:
        scripts = [s for s in scripts if s.name[:2] in only]
    if start:
        scripts = [s for s in scripts if s.name[:2] >= start]
    return scripts


def clean() -> None:
    for d in GENERATED:
        if d.exists():
            for child in d.iterdir():
                if child.name == ".gitkeep":
                    continue
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    for f in GENERATED_FILES:
        f.unlink(missing_ok=True)
    print("cleaned generated outputs")


def run(cmd: list[str], env: dict) -> float:
    t0 = time.time()
    shown = ["python"] + [Path(c).relative_to(ROOT).as_posix() if Path(c).is_absolute() else c
                          for c in cmd[1:]]
    print(f"\n=== {' '.join(shown)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="+", metavar="NN")
    ap.add_argument("--from", dest="start", metavar="NN")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    scripts = select(discover(), args.only, args.start)
    if args.list:
        print("\n".join(s.relative_to(ROOT).as_posix() for s in scripts))
        return
    if args.clean:
        clean()

    env = {**os.environ, "P3_QUICK": "1" if args.quick else "0", "PYTHONHASHSEED": "0"}
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(var, "1")  # one-thread BLAS, as in the course kit, for repeatable sums

    # Some tests read files the scripts write (outputs/tables/garch_fits.csv from 03, the frozen
    # exercise rule from 06, hedge_choice.csv from 07). After --clean those files are gone, so the
    # tests run last; otherwise they run first, to stop a long run early on a code error.
    tests_last = args.clean
    timings = {}
    pytest_cmd = [sys.executable, "-m", "pytest", "-q", "tests"]
    if not args.no_tests and not tests_last:
        timings["pytest"] = run(pytest_cmd, env)
    for s in scripts:
        timings[s.name] = run([sys.executable, str(s)], env)
    if not args.no_tests and tests_last:
        timings["pytest"] = run(pytest_cmd, env)

    summary = {"quick": args.quick, "seconds": {k: round(v, 1) for k, v in timings.items()},
               "total_seconds": round(sum(timings.values()), 1)}
    out = ROOT / "outputs" / "runs" / ("run_all_quick.json" if args.quick else "run_all.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nall steps finished in {summary['total_seconds']} s; timings in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
