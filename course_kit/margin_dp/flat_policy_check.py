"""
flat_policy_check.py  --  frame "Results: optimal policy", the caption on the 1-month curve
==========================================================================================
Why is the 1-month policy at W = 1 flat (zero position) near X = 0?  With one month
left the continuation value is the terminal utility -exp(-Gamma W), known exactly, but
the grid method evaluates it by linear interpolation between W-grid nodes.  W = 1 is a
node, so the interpolated utility has a kink there, and a small position, whose payoff
straddles the kink, looks worse than no position.  The kink, and with it the flat
stretch, shrinks as the W grid is refined.

This script solves only the last month (one Bellman step from the terminal utility)
for several W-grid sizes N_W on [0, 5] and prints, at W = 1:
    * the half-width of the stretch of X nodes around 0 where theta* = 0;
    * the slope of theta*(X) at X = 0 from the two nodes next to 0.
For comparison it prints the exact one-month CARA position without the grid in W,
    theta*(X) = (a - 1) X / (Gamma sigma^2),
whose slope is (a - 1) / (Gamma sigma^2).  The X grid and the control grid are the
slide's in every run.

Run (from this folder):
    python flat_policy_check.py              # N_W = 101 (the slide), 201, 501, 1001 (about 3 min)
    python flat_policy_check.py --quick      # N_W = 101 and 201 only (under a minute)
Output: --outdir (default ./output)/flat_policy_check.json (flat_policy_check_quick.json with
--quick), plus the printed table and a run record <name>_run.txt (run_outputs.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from solve_margin_dp import solve, w1_index, Gamma, a, sigma

N_W_LIST = [101, 201, 501, 1001]       # W spacing 0.05, 0.025, 0.01, 0.005
QUICK_LIST = [101, 201]


def flat_stretch(N_W):
    """One-month policy at W = 1 on a W grid of N_W points."""
    J, n_opt, X_grid, W_grid, n_grid = solve(N_W=N_W, months=1)
    iW1 = w1_index(W_grid)
    pol = n_opt[0][:, iW1]                         # theta* = n* at W = 1
    i0 = int(np.argmin(np.abs(X_grid)))            # X = 0 node
    lo = hi = i0
    while lo - 1 >= 0 and pol[lo - 1] == 0.0:
        lo -= 1
    while hi + 1 < len(pol) and pol[hi + 1] == 0.0:
        hi += 1
    zero = pol[i0] == 0.0
    half = float(max(abs(X_grid[lo]), abs(X_grid[hi]))) if zero else 0.0
    slope = float((pol[i0 + 1] - pol[i0 - 1]) / (X_grid[i0 + 1] - X_grid[i0 - 1]))
    return dict(N_W=N_W, dW=float(W_grid[1] - W_grid[0]), zero_at_0=bool(zero),
                zero_nodes=int(hi - lo + 1) if zero else 0, zero_half_width=half, slope_at_0=slope,
                Delta_X=float(X_grid[1] - X_grid[0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Refine the W grid for the 1-month policy at W = 1")
    ap.add_argument("--quick", action="store_true", help="N_W = 101 and 201 only")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun
    stem = "flat_policy_check" + ("_quick" if args.quick else "")
    with OutputRun(args.outdir, stem, (stem + ".json",)) as run:
        t0 = time.time()
        run.params = dict(N_W=QUICK_LIST if args.quick else N_W_LIST)
        rows = [flat_stretch(nw) for nw in (QUICK_LIST if args.quick else N_W_LIST)]
        exact = (a - 1) / (Gamma * sigma**2)
        print("One month left, W = 1: zero-position stretch around X = 0 and slope of theta*(X) at 0")
        print(f"  {'N_W':>5} {'W step':>7} {'zero nodes':>10} {'|X| <=':>8} {'slope':>8}")
        for r in rows:
            print(f"  {r['N_W']:>5} {r['dW']:>7.3f} {r['zero_nodes']:>10} {r['zero_half_width']:>8.4f} {r['slope_at_0']:>8.2f}")
        print(f"  exact one-month CARA slope (a-1)/(Gamma sigma^2) = {exact:.2f};  X spacing {rows[0]['Delta_X']:.4f}")
        with run.path(stem + ".json").open("w") as f:
            json.dump(dict(rows=rows, exact_slope=exact, seconds=round(time.time() - t0, 1)), f, indent=1)
        print(f"({time.time() - t0:.0f} s)")
