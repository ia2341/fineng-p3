"""
run_table5.py  --  reproduce the Kritzman, Myrgren & Page (2009) Table 5 comparison.
Asset classes n=2..5 (exact inputs) and the Ken French large-n proxy n=10/25/50/99.
This is the script behind the frames "Reproduction: cost vs. asset count" and
"Why MvD wins: trading vs. sub-optimality".

MvD is the full-covariance convex QP, solved by OSQP called directly (simulate.eval_mvd_qp) at
tight tolerances (simulate.QP_EPS = 1e-9); its penalty is tuned with that same rule on a disjoint
stream, then the tuned rule is scored on the evaluation stream.

COST CONVENTION.  A path runs 24 months.  Each month it is charged the trading cost of that
month's rebalancing plus the ANNUALIZED mean-variance loss of the weights held entering the
month, (gamma/2)(phi-phi*)'Sigma_annual(phi-phi*), not divided by 12, and the weights bought by
the month-24 trade are charged once more (CHARGE_FINAL; one reading of KMP's eq. 4, in which
each month's loss is charged on the weights chosen that month; see simulate.py).  Without that last charge a
month-24 trade buys nothing: the DP, which knows the horizon, would skip it, while MvD, the
bands and the calendars, which do not, would pay for it.  The mean-variance CEC is
KMP's own Table 5 measure (CEC^MV in their eq. 12, KMP (June 2008 manuscript) p.11), with
gamma = 7.5 (eq. 10, p.9); annualizing it is the kit's choice, since KMP do not state its
horizon.  A strategy's cost is the
sum over the 24 months, averaged over paths, in bps (costs.cec_mv; the timing is described in
simulate.py).  The total is an index for comparing rules, not an ordinary cumulative economic
cost over two years.

PIPELINE OVERVIEW (same for asset-class and French cases):
  1. Build monthly covariance (data_assetclass / data_french) and Sig_an = Sig_mo * 12.
  2. Generate zero-mean monthly paths (mu=0). Two disjoint seeds: 12345 (evaluation,
     P_eval paths) and 999 (tuning, P_tune paths). Common random numbers: bands,
     calendars and DP use all P_eval paths; MvD uses the first mvd_paths of them
     (3,000 of 5,000 for the asset classes, 2,500 of 3,000 for the French proxy).
  3. Tune the penalty on the TUNING stream only: a grid search, each point scored with the full
     MvD rule (eval_mvd_qp; until 15 Nov 2026 a fast diagonal approximation, eval_mvd_diag, was
     used instead, which picked penalties that were too high).  The grid is
     geometric, 0.02-0.6 (asset classes) or 0.02-1.5 (French proxy); if the best penalty is an
     end of the grid, the grid is extended beyond it until the best penalty is inside
     (simulate.bracketed_search).  The grid, its costs and the
     position of the chosen penalty are saved as MvD_tuning in the JSON.
  4. Score MvD with the same QP on the EVALUATION stream; every solve's status and
     residuals are recorded (MvD_solver in the JSON).  --check-eps 1e-11 repeats the scoring
     on the same paths with an independent interior-point solver (Clarabel) at tolerance 1e-11
     (MvD_check in the JSON) and reports whether every plotted MvD number agrees to 2 decimals.
     The check goes through CVXPY (simulate.eval_mvd_cvxpy); Clarabel is used for every case
     because OSQP through CVXPY did not reach 1e-11 on the two-asset case that was tried.
  5. Bands / calendar: vectorized over all paths (eval_threshold).
  6. DP (n=2 only): backward induction on a 1-D grid; forward-simulate the policy.

The trading/sub-opt SPLIT is convention-sensitive near the cost-neutral optimum; the TOTAL
is what the penalty tuning optimises.  Each JSON row is [trading, sub-optimality, total] in
bps; MvD rows add [penalty, failed solves].  The "best band" (plotted as "best tolerance
band") is the best of the eight bands chosen on the same evaluation paths it is scored on;
that favours the bands, so "MvD below every band" is conservative.

The slide's 99-asset point is the 10x10 size x book-to-market file less ME9 BM10 (see
data_french.py).  --n100-history instead scores the earlier 100-portfolio construction
(complete trading days only, spread over two years), for comparison; it is not on the slide.

Run (from this folder; the first French run downloads two data files, see data_french.py):
    python run_table5.py                       # both parts, as on the slides
    python run_table5.py --part assetclass     # n = 2..5 only
    python run_table5.py --part french         # n = 10, 25, 50 (49 assets), 99 only
    python run_table5.py --quick               # small path counts, n = 2, 3 and 10, 25: under a minute
    python run_table5.py --check-eps 1e-11     # also re-score MvD with a tighter independent solve
    python run_table5.py --part french --n100-history   # the historical 100-portfolio case only
Outputs go to --outdir (default ./output; ./output_quick with --quick): results_assetclass.json
and results_french.json (results_french_n100_history.json with --n100-history), each with a run
record <script>_run.txt.  Each file is published whole or not at all (run_outputs.py).
"""
import argparse
import sys
import time
from pathlib import Path
import json
import numpy as np
from data_assetclass import case
import simulate, dp

# ----------------------------- parameters --------------------------------- #
# risk aversion gamma = 7.5 matches the paper's reverse-optimization (eq 10-11);
# it enters CEC as (gamma/2)(phi-phi*)'Sigma_annual(phi-phi*) and the MvD objective.
GAMMA = 7.5
BANDS = [(0.0025, "0.25%"), (0.005, "0.50%"), (0.0075, "0.75%"), (0.01, "1%"),
         (0.02, "2%"), (0.03, "3%"), (0.04, "4%"), (0.05, "5%")]
CAL = [(1, "Monthly"), (3, "Quarterly"), (6, "Semi-ann")]
SEED_EVAL, SEED_TUNE, SEED_DP = 12345, 999, 0
CHARGE_FINAL = True   # charge the weights bought by the month-24 trade, for every rule (simulate.py)

# Slide settings, and the --quick settings (a smaller run for experimenting)
FULL = dict(ac_n=(2, 3, 4, 5), ac_eval=5000, ac_tune=300, ac_mvd=3000, dp_G=5001, dp_M=500,
            fr_n=(10, 25, 50, 99), fr_eval=3000, fr_tune=400, fr_mvd=2500)
QUICK = dict(ac_n=(2, 3), ac_eval=400, ac_tune=100, ac_mvd=150, dp_G=1001, dp_M=100,
             fr_n=(10, 25), fr_eval=200, fr_tune=100, fr_mvd=100)


def tune_penalty(tune, phi_star, Sig_an, tau, lo=0.02, hi=0.6, k=40):
    """Penalty with the lowest cost of the full MvD rule on the tuning paths: a geometric grid
    (finer at small penalties, where the cost surface is steep), extended past an end if the
    best value lands there.  The failed QP solves of every grid point are recorded too
    (failed_solves, aligned with grid; a failed solve leaves that month untraded).
    Returns (penalty, tuning record)."""
    fails = {}

    def cost(penalty):
        tr, su, bad = simulate.eval_mvd_qp(tune, phi_star, Sig_an, GAMMA, tau, penalty,
                                           charge_final=CHARGE_FINAL)
        fails[float(penalty)] = int(bad)
        return tr + su

    best, info = simulate.bracketed_search(cost, np.geomspace(lo, hi, k))
    info["rule"] = "full MvD rule (simulate.eval_mvd_qp, OSQP direct), tuning paths seed 999"
    info["failed_solves"] = [fails.get(float(g)) for g in info["grid"]]
    info["failed_solves_total"] = int(sum(fails.values()))
    return best, info


def run_case(phi_star, Sig_mo, tau, P_eval, P_tune, with_dp=False, mvd_paths=None, dp_G=5001, dp_M=500,
             check_eps=None):
    n = len(phi_star); t0 = time.time()
    Sig_an = Sig_mo * 12.0    # annual covariance for CEC; drift uses Sig_mo
    # zero-mean paths (no implied drift)
    evalp = simulate.gen_paths(np.zeros(n), Sig_mo, 24, P_eval, seed=SEED_EVAL)
    tune = simulate.gen_paths(np.zeros(n), Sig_mo, 24, P_tune, seed=SEED_TUNE)
    res = {}
    if with_dp:                                  # n=2 only (curse of dimensionality)
        _, grid, J_list = dp.solve_dp(Sig_mo, Sig_an, phi_star, tau, GAMMA, G=dp_G, half_width=0.05,
                                      M=dp_M, seed=SEED_DP, charge_final=CHARGE_FINAL)
        tr, su = dp.simulate_policy(evalp, phi_star, Sig_mo, Sig_an, tau, GAMMA, J_list, grid,
                                    charge_final=CHARGE_FINAL)
        res["DP"] = [tr, su, tr + su]
    # tune and score with the full-covariance QP (OSQP called directly)
    penalty_star, tuning = tune_penalty(tune, phi_star, Sig_an, tau, hi=(0.6 if n <= 6 else 1.5))
    mp = evalp if mvd_paths is None else evalp[:mvd_paths]
    tr, su, bad, stats = simulate.eval_mvd_qp(mp, phi_star, Sig_an, GAMMA, tau, penalty_star, return_stats=True,
                                                 charge_final=CHARGE_FINAL)
    res["MvD"] = [tr, su, tr + su, penalty_star, bad]
    res["MvD_solver"] = stats
    res["MvD_tuning"] = tuning
    if check_eps:          # the same rule on the same paths, solved tighter by another solver
        trc, suc, badc, statsc = simulate.eval_mvd_cvxpy(mp, phi_star, Sig_an, GAMMA, tau, penalty_star,
                                                         solver=simulate.CHECK_SOLVER, eps=check_eps,
                                                         return_stats=True, charge_final=CHARGE_FINAL)
        agree = all(f"{a:.2f}" == f"{b:.2f}" for a, b in zip((tr, su, tr + su), (trc, suc, trc + suc)))
        res["MvD_check"] = dict(solver_name=simulate.CHECK_SOLVER, eps=check_eps,
                                MvD=[trc, suc, trc + suc, penalty_star, badc], solver=statsc,
                                agree_to_2_decimals=agree)
    for band, lab in BANDS:
        tr, su = simulate.eval_threshold(evalp, phi_star, Sig_an, GAMMA, tau, "band", band,
                                         charge_final=CHARGE_FINAL)
        res[lab] = [tr, su, tr + su]
    for kk, lab in CAL:
        tr, su = simulate.eval_threshold(evalp, phi_star, Sig_an, GAMMA, tau, "calendar", kk,
                                         charge_final=CHARGE_FINAL)
        res[lab] = [tr, su, tr + su]
    print(f"    (case done in {time.time() - t0:.0f} s)", flush=True)     # progress, console only
    return res


def report(r):
    m = r["MvD"]; bestband = min(r[l][2] for _, l in BANDS); s = r["MvD_solver"]; tu = r["MvD_tuning"]
    print(f"    tuned penalty: point {tu['argmin_position']} of {tu['n_points']} on the grid "
          f"{tu['grid'][0]:.3g}-{tu['grid'][-1]:.3g}" + (" (extended)" if tu["extensions"] else "")
          + f"; failed tuning solves {tu.get('failed_solves_total')}", flush=True)
    print(f"  MvD(penalty={m[3]:.3f}): {m[0]:.2f}/{m[1]:.2f}/{m[2]:.2f}   best band {bestband:.2f}"
          + (f"   DP: {r['DP'][2]:.2f}" if "DP" in r else "") + f"   MvD wins={m[2] < bestband}", flush=True)
    print(f"    QP solves: {s['statuses']}, failed {m[4]}, largest residuals primal {s['max_primal_residual']:.1e} "
          f"dual {s['max_dual_residual']:.1e}, iterations at most {s['max_iterations_used']}", flush=True)
    if "MvD_check" in r:
        c = r["MvD_check"]
        print(f"    check ({c['solver_name']}, tolerance {c['eps']:g}): {c['MvD'][0]:.4f}/{c['MvD'][1]:.4f}/"
              f"{c['MvD'][2]:.4f}, statuses {c['solver']['statuses']}, failed {c['MvD'][4]}; "
              f"agrees to 2 decimals: {c['agree_to_2_decimals']}", flush=True)


def run_assetclass(cfg, check_eps=None):
    """Asset classes: covariances and targets built from the paper's Tables 2-4; DP for n=2 only."""
    ac = {}
    for n in cfg["ac_n"]:
        c = case(n)
        print(f"asset class n={n} ...", flush=True)
        ac[n] = run_case(c.phi_star, c.Sigma, c.tau, P_eval=cfg["ac_eval"], P_tune=cfg["ac_tune"],
                         with_dp=(n == 2), mvd_paths=cfg["ac_mvd"], dp_G=cfg["dp_G"], dp_M=cfg["dp_M"],
                         check_eps=check_eps)
        report(ac[n])
    return ac


def run_french(cfg, ns, check_eps=None):
    """Ken French large-n proxy: diagonally shrunk daily covariance; equal-weight target;
    flat 45 bps cost.  DP is n/a for n >= 10 (curse of dimensionality)."""
    from data_french import french_case
    fr = {}
    for n in ns:
        fc = french_case(n)
        print(f"french n={n} ({len(fc.phi_star)} portfolios) ...", flush=True)
        fr[n] = run_case(fc.phi_star, fc.Sigma, fc.tau, P_eval=cfg["fr_eval"], P_tune=cfg["fr_tune"],
                         with_dp=False, mvd_paths=cfg["fr_mvd"], check_eps=check_eps)
        report(fr[n])
    return fr


def dump(path, obj):
    with path.open("w") as f:
        json.dump({str(k): v for k, v in obj.items()}, f, indent=1)


def check_summary(results, run):
    """With --check-eps: say whether every MvD number agrees with the tighter solve to 2 decimals."""
    if not any("MvD_check" in r for r in results.values()):
        return
    bad = [str(n) for n, r in results.items() if not r["MvD_check"]["agree_to_2_decimals"]]
    line = ("tighter-tolerance check: every MvD number agrees to 2 decimals" if not bad else
            "tighter-tolerance check: DISAGREES at 2 decimals for n = " + ", ".join(bad))
    print(line, flush=True)
    run.notes.append(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Kritzman, Myrgren & Page (2009) Table 5 reproduction")
    ap.add_argument("--part", choices=["all", "assetclass", "french"], default="all")
    ap.add_argument("--quick", action="store_true", help="small path counts (not the slide numbers)")
    ap.add_argument("--check-eps", type=float, default=None,
                    help="also re-score MvD with Clarabel at this tolerance (e.g. 1e-11); stored as MvD_check")
    ap.add_argument("--n100-history", action="store_true",
                    help="score only the earlier 100-portfolio construction (not on the slide)")
    ap.add_argument("--outdir", default=None, help="default: output (output_quick with --quick)")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    args.outdir = args.outdir or ("output_quick" if args.quick else "output")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun
    params = dict(gamma=GAMMA, charge_final=CHARGE_FINAL, seed_eval=SEED_EVAL, seed_tune=SEED_TUNE,
                  qp_eps=simulate.QP_EPS,
                  qp_max_iter=simulate.QP_MAX_ITER, check_eps=args.check_eps, **cfg)
    if args.n100_history:
        with OutputRun(args.outdir, "run_table5_n100_history", ("results_french_n100_history.json",)) as run:
            run.params = params
            run.notes.append("historical construction, not on the slide: all 100 portfolios, complete "
                             "trading days only (see data_french.py)")
            h = run_french(cfg, (100,), args.check_eps)
            dump(run.path("results_french_n100_history.json"), h)
            check_summary(h, run)
        sys.exit(0)
    if args.part in ("all", "assetclass"):
        with OutputRun(args.outdir, "run_table5_assetclass", ("results_assetclass.json",)) as run:
            run.params = params
            ac = run_assetclass(cfg, args.check_eps)
            dump(run.path("results_assetclass.json"), ac)
            check_summary(ac, run)
    if args.part in ("all", "french"):
        with OutputRun(args.outdir, "run_table5_french", ("results_french.json",)) as run:
            run.params = params
            fr = run_french(cfg, cfg["fr_n"], args.check_eps)
            dump(run.path("results_french.json"), fr)
            check_summary(fr, run)
