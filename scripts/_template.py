"""NN: <one line on what this step does>.

Copy to scripts/NN_<name>.py (two-digit prefix sets the run order; run_all.py skips files
without one). Fill in the docstring so DECISIONS.md and the report can point here.

Reads:  <raw or processed files, and the date range used>
Writes: outputs/tables/<...>.csv, outputs/figures/<...>.png,
        outputs/runs/NN_<name>_run.json, outputs/numbers/NN_<name>.csv
Seeds:  <purpose names from config.toml [seeds]>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FUNDS, fund, n_paths, rng  # noqa: E402,F401
from src.data_io import load_raw_csv  # noqa: E402,F401
from src.runlog import RunRecord  # noqa: E402

NAME = Path(__file__).stem


def main() -> None:
    with RunRecord(NAME, "<description>") as run:
        for f in FUNDS:
            terms = fund(f)  # noqa: F841  S0, B, P, K, r, c, gamma, N
            prices = load_raw_csv(f"{f}_prices", record=run)  # noqa: F841  cut at 19 Nov 2026
            n = n_paths("test")
            g = rng("test", f)  # noqa: F841  same paths for every policy scored on this set
            run.seed_used("test", fund=f, n=n)
            # ... work ...
            # run.save_table(df, f"{NAME}_{f}")
            # run.number(f"{f}.<policy>.<quantity>", value, se=se, unit="USD", desc="...",
            #            source=f"outputs/tables/{NAME}_{f}.csv")


if __name__ == "__main__":
    main()
