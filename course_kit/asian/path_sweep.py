"""
path_sweep.py  --  frame "Results: out-of-sample pricing": how the in-sample bias
depends on the number of paths
==============================================================================
The in-sample LSM price fits the exercise policy and values it on the same paths, so it
is biased up; the out-of-sample price applies the fitted policy to independent paths.
For each number of fitting paths N:
    * fit the policy on N paths (replication r uses seed FIT_SEEDS[r]), record the
      in-sample price;
    * apply that policy to one fixed evaluation set (seed 2, 100,000 paths), record the
      out-of-sample price;
    * report the mean in-sample price, the mean out-of-sample price, and their gap
      (in-sample minus out-of-sample), averaged over the replications, with the standard
      error of the mean gap across replications.
Fit seeds differ from the evaluation seed, so no fitted path is ever scored out of
sample.  Replications at one N are independent fits (distinct seeds), all scored on the
same evaluation set, so SE(gap) is the fit-to-fit standard error conditional on that common
evaluation bank: it leaves out the sampling error of the evaluation set itself, which is
shared by every replication and every N.  Across N the fit sets are nested: default_rng(seed)
with more paths extends the same sequence, so N = 3,000 contains the N = 1,000 paths of the
same replication.  This makes the comparison across N less noisy; it does not make the fits
at one N dependent.

Run (from this folder):
    python path_sweep.py           # N = 1,000 ... 100,000 (about 1.5 min)
    python path_sweep.py --quick   # two values of N, small evaluation set: under a minute
Output: --outdir (default ./output)/asian_path_sweep.json (asian_path_sweep_quick.json with
--quick), plus the printed table and a run record <name>_run.txt (run_outputs.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from asian_lsmc import simulate, lsm, evaluate_oos

# ----------------------------- parameters ---------------------------------- #
N_LIST = [1_000, 3_000, 10_000, 30_000, 100_000]
REPS = {1_000: 20, 3_000: 20, 10_000: 10, 30_000: 5, 100_000: 5}   # replications per N
FIT_SEEDS = list(range(10, 30))     # replication r fits on seed FIT_SEEDS[r]; never 2
SEED_EVAL, N_EVAL = 2, 100_000      # one fixed out-of-sample set for every fit
QUICK = dict(N_LIST=[1_000, 10_000], REPS={1_000: 6, 10_000: 3}, N_EVAL=10_000)
SPECS = [('avg', 'Spec 1 (average only)'), ('both', 'Spec 2 (price + average)')]


def sweep(n_list, reps, n_eval):
    So, Ao = simulate(n_eval, seed=SEED_EVAL)
    out = {}
    for spec, _ in SPECS:
        rows = []
        for N in n_list:
            ins, oos = [], []
            for r in range(reps[N]):
                S, A = simulate(N, seed=FIT_SEEDS[r])
                p_in, coeff, _ = lsm(S, A, spec)
                p_out, _ = evaluate_oos(So, Ao, spec, coeff)
                ins.append(p_in); oos.append(p_out)
            ins, oos = np.array(ins), np.array(oos); gap = ins - oos
            se = float(gap.std(ddof=1) / np.sqrt(len(gap))) if len(gap) > 1 else float("nan")
            rows.append(dict(N=N, reps=len(gap), in_sample=float(ins.mean()), out_of_sample=float(oos.mean()),
                             gap=float(gap.mean()), gap_se=se, gaps=gap.tolist()))
        out[spec] = rows
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="In-sample bias of the Asian LSM price vs number of paths")
    ap.add_argument("--quick", action="store_true", help="two values of N, small evaluation set")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()
    n_list, reps, n_eval = (QUICK["N_LIST"], QUICK["REPS"], QUICK["N_EVAL"]) if args.quick else (N_LIST, REPS, N_EVAL)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun
    stem = "asian_path_sweep" + ("_quick" if args.quick else "")
    with OutputRun(args.outdir, "path_sweep" + ("_quick" if args.quick else ""), (stem + ".json",)) as run:
        run.params = dict(N=n_list, reps=reps, seed_eval=SEED_EVAL, n_eval=n_eval)
        t0 = time.time()
        res = sweep(n_list, reps, n_eval)
        print(f"out-of-sample set: seed {SEED_EVAL}, {n_eval:,} paths")
        for spec, name in SPECS:
            print(f"\n{name}")
            print(f"  {'paths N':>9} {'reps':>4} {'in-sample':>10} {'out-of-sample':>14} {'gap':>8} {'SE(gap)':>8}")
            for row in res[spec]:
                print(f"  {row['N']:>9,} {row['reps']:>4} {row['in_sample']:>10.3f} {row['out_of_sample']:>14.3f} "
                      f"{row['gap']:>8.3f} {row['gap_se']:>8.3f}")
        print("  SE(gap): across independent fits, conditional on the common evaluation set")
        with run.path(stem + ".json").open("w") as f:
            json.dump(dict(seed_eval=SEED_EVAL, n_eval=n_eval, fit_seeds=FIT_SEEDS, results=res,
                           seconds=round(time.time() - t0, 1)), f, indent=1)
        print(f"({time.time() - t0:.0f} s)")
