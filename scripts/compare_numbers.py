"""Compare a rebuilt outputs/numbers.csv with a reference copy (step 5 of the path to submission).

    python scripts/compare_numbers.py                      new = outputs/numbers.csv, old = the file on main
    python scripts/compare_numbers.py --base-ref origin/main
    python scripts/compare_numbers.py --base path/to/numbers.csv

Not a numbered step, so run_all.py never runs it. It reads only the two CSVs (and git for the
reference copy) and writes outputs/tables/rebuild_comparison.csv, one row per key.

Rules, per key present in both files:
  - with a standard error in either file: the move |new - old| is compared with the larger of the
    two SEs; a move above one SE is flagged "beyond_se";
  - without a standard error: the value is formatted with the key's own fmt, as the report prints
    it; a different printed value is flagged "printed_change", and a move below print precision is
    "below_print".
Keys in only one file are "added" or "removed". The script exits with status 1 if any key is
beyond_se, removed or added, so a rebuild with a problem cannot pass silently. It also prints the
per-script runtimes from outputs/runs/run_all.json, for "Expected runtime" in DECISIONS.md.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "outputs" / "numbers.csv"
OUT = ROOT / "outputs" / "tables" / "rebuild_comparison.csv"
RUN_ALL = ROOT / "outputs" / "runs" / "run_all.json"


def read_numbers(source) -> pd.DataFrame:
    df = pd.read_csv(source, dtype={"fmt": str, "key": str}, keep_default_na=False,
                     na_values={"se": [""], "value": [""]})
    if df["key"].duplicated().any():
        raise SystemExit(f"duplicate keys in {source}: {df.loc[df['key'].duplicated(), 'key'].tolist()}")
    return df.set_index("key")


def read_base(path: str | None, ref: str) -> tuple[pd.DataFrame, str]:
    if path:
        return read_numbers(path), path
    text = subprocess.run(["git", "show", f"{ref}:outputs/numbers.csv"], cwd=ROOT,
                          check=True, capture_output=True, text=True).stdout
    return read_numbers(io.StringIO(text)), f"{ref}:outputs/numbers.csv"


def printed(value: float, fmt: str) -> str:
    try:
        return format(value, fmt)
    except (ValueError, TypeError):
        return repr(value)


def compare(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key in sorted(set(old.index) | set(new.index)):
        o = old.loc[key] if key in old.index else None
        n = new.loc[key] if key in new.index else None
        base = {"key": key, "script": (n if n is not None else o)["script"],
                "fmt": (n if n is not None else o)["fmt"]}
        if o is None or n is None:
            rows.append({**base, "status": "added" if o is None else "removed",
                         "old": np.nan if o is None else o["value"],
                         "new": np.nan if n is None else n["value"]})
            continue
        fmt = n["fmt"]
        move = n["value"] - o["value"]
        ses = [s for s in (o["se"], n["se"]) if pd.notna(s)]
        se = max(ses) if ses else np.nan
        old_p, new_p = printed(o["value"], fmt), printed(n["value"], fmt)
        if move == 0:
            status = "identical"
        elif ses:
            status = "beyond_se" if abs(move) > se else "within_se"
        else:
            status = "printed_change" if old_p != new_p else "below_print"
        rows.append({**base, "status": status, "old": o["value"], "new": n["value"],
                     "move": move, "se": se,
                     "move_over_se": abs(move) / se if ses and se > 0 else np.nan,
                     "old_printed": old_p, "new_printed": new_p,
                     "printed_differs": old_p != new_p})
    return pd.DataFrame(rows)


def runtime_line() -> str | None:
    if not RUN_ALL.exists():
        return None
    rec = json.loads(RUN_ALL.read_text())
    if rec.get("quick"):
        return f"{RUN_ALL.relative_to(ROOT)} is from a --quick run; no full-size runtime"
    secs = rec["seconds"]
    top = sorted(secs.items(), key=lambda kv: -kv[1])[:4]
    parts = ", ".join(f"{k.removesuffix('.py')} {v / 60:.0f} min" for k, v in top)
    return (f"total {rec['total_seconds'] / 60:.0f} min over {len(secs)} steps; longest: {parts}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="reference numbers.csv (default: the file at --base-ref)")
    ap.add_argument("--base-ref", default="main", help="git ref for the reference copy (default main)")
    ap.add_argument("--new", default=str(NEW), help="rebuilt numbers.csv (default outputs/numbers.csv)")
    ap.add_argument("--show", type=int, default=25, help="rows to print per problem class")
    args = ap.parse_args()

    old, label = read_base(args.base, args.base_ref)
    new = read_numbers(args.new)
    table = compare(old, new)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)

    counts = table["status"].value_counts()
    print(f"old: {label} ({len(old)} keys)\nnew: {args.new} ({len(new)} keys)")
    print("status counts:\n" + counts.to_string())
    print(f"printed value differs for {int(table.get('printed_differs', pd.Series(dtype=bool)).fillna(False).sum())} keys")
    with_se = table[table["move_over_se"].notna()]
    if len(with_se):
        print(f"largest move / SE: {with_se['move_over_se'].max():.3f} ({with_se.loc[with_se['move_over_se'].idxmax(), 'key']})")

    cols = ["key", "old", "new", "move", "se", "move_over_se", "old_printed", "new_printed"]
    for status in ("beyond_se", "printed_change", "removed", "added"):
        part = table[table["status"] == status]
        if len(part):
            if "move_over_se" in part and part["move_over_se"].notna().any():
                part = part.sort_values("move_over_se", ascending=False)
            print(f"\n{status} ({len(part)}):")
            print(part[[c for c in cols if c in part]].head(args.show).to_string(index=False))

    line = runtime_line()
    if line:
        print(f"\nrun_all.json: {line}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    bad = sum(counts.get(s, 0) for s in ("beyond_se", "removed", "added"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
