"""00: check every raw file against its hash and record what each one covers.

Reads:  data/raw/* (every entry under [data.raw] in config.toml)
Writes: outputs/tables/raw_inventory.csv, outputs/runs/00_verify_raw_run.json,
        outputs/numbers/00_verify_raw.csv
Fails if a file is missing or its SHA-256 differs from config.toml.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import CUTOFF  # noqa: E402
from src.data_io import load_raw_csv, raw_names, raw_spec  # noqa: E402
from src.runlog import RunRecord  # noqa: E402


def main() -> None:
    with RunRecord("00_verify_raw", "Hash check and coverage of the raw files") as run:
        rows = []
        for name in raw_names():
            spec = raw_spec(name)
            full = load_raw_csv(name, apply_cutoff=False)
            used = load_raw_csv(name, record=run)
            rows.append({
                "name": name,
                "file": spec["file"],
                "source": spec["source"],
                "retrieved": spec["retrieved"],
                "sha256_ok": True,
                "rows_in_file": len(full),
                "first_date": full["date"].min().date(),
                "last_date_in_file": full["date"].max().date(),
                "rows_used": len(used),
                "last_date_used": used["date"].max().date(),
                "rows_after_cutoff_dropped": len(full) - len(used),
            })
            run.number(f"data.{name}.rows_used", len(used), fmt=".0f", unit="rows",
                       desc=f"Rows of {spec['file']} dated on or before {CUTOFF}",
                       source="outputs/tables/raw_inventory.csv")
        inventory = pd.DataFrame(rows)
        run.save_table(inventory, "raw_inventory")
        run.param(cutoff=CUTOFF)
        print(inventory[["name", "rows_in_file", "first_date", "last_date_used",
                         "rows_after_cutoff_dropped"]].to_string(index=False))


if __name__ == "__main__":
    main()
