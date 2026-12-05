"""
factor_tilts.py  --  frame "Factor tilts: long-run cost vs. MvD"
================================================================
Long-run discounted rebalancing cost of MvD (one isotropic penalty) and of the policy of
the frame "Many assets: tune a few directions" (the isotropic floor plus a penalty on
each of the K leading directions v_k), on two Ken French universes:

    decile : 10 size-decile portfolios,          K = 1  (v_1 = size slope)
    bm25   : 25 size x book-to-market portfolios, K = 2

Steps for each universe (all costs in bps, monthly discount factor 0.98, equal-weight
target, flat 45 bps trading cost, mean-variance sub-optimality with risk aversion 7.5):
  1. MvD: tune its penalty on the TUNING paths (seed 999) over a 40-point grid.
  2. Tilted policy: starting from MvD, tune (penalty, p_1..p_K) on the same tuning paths by
     coordinate descent (vfa_floorrank.tune_fb).
  3. Score both policies on 8 EVALUATION banks (seeds 12345, 101, ..., 707), disjoint
     from the tuning seed.  Both policies see the same paths in each bank, so the gain
     (MvD cost minus tilted cost) is a paired difference; its standard error is taken
     across the 8 bank means.
The printed "gain" is the slide's "long-run cost vs. MvD" (with the opposite sign), and
"pct" is that gain as a share of MvD's own cost.  Nothing printed is in-sample: the
tuning paths are never scored.  The standard error is across the 8 evaluation banks for
ONE tuning draw (seed 999); it leaves out the variation from re-tuning.  In the June 2026
research run (Legacy/research_vfa/results_vfa_floorrank_*.json), tuning on seeds 999, 998
and 997 gave gains of 0.248-0.259 bps for the deciles (K=1) and 0.468-0.475 bps for FF25
(a 13-direction search that kept two or three penalties).  Each JSON row's gain is a
mean over the bank's paths of discounted costs over 200 months (a truncation of the infinite
horizon; 0.98^200 = 0.018 of the weight is left out); tuning uses 120-month paths.

COST CONVENTION.  Each month charges the trading cost of that month's trade and the
ANNUALIZED mean-variance loss (gamma/2)(phi-phi*)'Sigma_annual(phi-phi*) of the weights held
entering the month, both discounted by 0.98 per month (vfa_routeB_lsmc.eval_Jinf).
GAMMA below is passed explicitly to every tuning and scoring call.

Run (from this folder; the first run downloads two Ken French files, see data_french.py):
    python factor_tilts.py                 # both universes, as on the slide
    python factor_tilts.py --case decile   # one universe
    python factor_tilts.py --quick         # small path counts: about 30 s, NOT the slide numbers
Output: --outdir (default ./output)/factor_tilts.json, plus the printed table.  A one-universe
run writes factor_tilts_<case>.json and a quick run adds _quick, so neither replaces the full
results; each file has a run record <name>_run.txt beside it (run_outputs.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import simulate
import vfa_factor as F
import vfa_lsmc as V
import vfa_routeB_lsmc as L
import vfa_floorrank as FR

# ----------------------------- parameters (the slide's runs) ----------------------------- #
GAMMA = F.GAMMA                      # risk aversion 7.5
DISCOUNT = 0.98                  # monthly discount factor
SEED_TUNE = 999
SEEDS_EVAL = [12345, 101, 202, 303, 404, 505, 606, 707]
CASES = {
    #          tilt directions | tuning paths      | scoring banks
    "decile": dict(K=1, months_tune=120, n_tune=200, months_eval=200, n_eval=500),
    "bm25":   dict(K=2, months_tune=120, n_tune=200, months_eval=200, n_eval=400),
}
KM_GRID = (0.35, 2.8, 40)        # MvD penalty grid: d0 * geomspace(0.35, 2.8, 40)
QUICK = dict(months_tune=40, n_tune=30, months_eval=60, n_eval=60, n_banks=2, km_points=8)


def loadings_note(name, names, v):
    """Correlation of a direction v (in weight space) with the size rank and, for bm25,
    with the book-to-market rank; used to label the directions."""
    n = len(v)
    if name == "decile":
        size = np.arange(n)                      # Lo 10 (small) ... Hi 10 (large)
        return {"corr_with_size_rank": float(np.corrcoef(v, size)[0, 1])}
    size, bm = np.arange(n) // 5, np.arange(n) % 5   # French order: ME1 BM1..BM5, ME2 BM1, ...
    return {"corr_with_size_rank": float(np.corrcoef(v, size)[0, 1]),
            "corr_with_bm_rank": float(np.corrcoef(v, bm)[0, 1])}


def run_case(name, quick=False):
    cfg = dict(CASES[name]); km_points = KM_GRID[2]; seeds = SEEDS_EVAL
    if quick:
        cfg.update({k: QUICK[k] for k in ("months_tune", "n_tune", "months_eval", "n_eval")})
        km_points = QUICK["km_points"]; seeds = SEEDS_EVAL[:QUICK["n_banks"]]
    K = cfg["K"]
    t0 = time.time()
    names, Sig_mo, phi_star, tau = F.load_universe(name)
    n = len(phi_star); Sig_an = Sig_mo * 12.0; tangent = V.tangent_basis(n)
    U_all, shares = F.tangent_factors(tangent, Sig_an, n - 1)
    U = U_all[:, :K]

    tp = simulate.gen_paths(np.zeros(n), Sig_mo, cfg["months_tune"], cfg["n_tune"], seed=SEED_TUNE)
    banks = [simulate.gen_paths(np.zeros(n), Sig_mo, cfg["months_eval"], cfg["n_eval"], seed=s)
             for s in seeds]

    # 1. MvD: tune the isotropic penalty on the tuning paths
    penalty0 = V.tune_diag_penalty(phi_star, Sig_mo, Sig_an, GAMMA, tau)
    penalty_mvd, tuning = simulate.bracketed_search(
        lambda dd: FR.Jinf(2 * dd * np.eye(n - 1), tp, phi_star, Sig_an, tau, tangent, DISCOUNT, gamma=GAMMA),
        penalty0 * np.geomspace(KM_GRID[0], KM_GRID[1], km_points), label="MvD penalty")
    i, km_points = tuning["argmin_position"] - 1, tuning["n_points"]
    HzKM = 2 * penalty_mvd * np.eye(n - 1)

    # 2. tilted policy: floor penalty plus K per-direction penalties, tuned from MvD
    penalty, p, _ = FR.tune_fb(U, K, penalty_mvd, np.zeros(K), tp, phi_star, Sig_an, tau, tangent,
                               discount=DISCOUNT, gamma=GAMMA)
    Hz = FR.Hz_fb(penalty, p, U)

    # 3. score both on the evaluation banks (shared paths within a bank)
    rows = []
    print(f"  tuned ({time.time() - t0:.0f} s); scoring {len(seeds)} evaluation banks", flush=True)
    for ib, (s, bank) in enumerate(zip(seeds, banks), 1):
        if ib > 1:
            print(f"  ... bank {ib - 1} of {len(seeds)} scored ({time.time() - t0:.0f} s)", flush=True)
        trK, suK = L.eval_Jinf(bank, phi_star, Sig_an, GAMMA, tau, tangent, HzKM, DISCOUNT)
        trT, suT = L.eval_Jinf(bank, phi_star, Sig_an, GAMMA, tau, tangent, Hz, DISCOUNT)
        rows.append(dict(seed=s, mvd=[trK, suK, trK + suK], tilt=[trT, suT, trT + suT],
                         gain=(trK + suK) - (trT + suT)))
    g = np.array([r["gain"] for r in rows])
    tcrit = FR.T975.get(len(g) - 1, float("nan"))
    gm, gse, glo = FR.summarize(g, tcrit) if len(g) > 1 else (float(g[0]), float("nan"), float("nan"))
    mvd = np.array([r["mvd"] for r in rows]).mean(axis=0)
    tilt = np.array([r["tilt"] for r in rows]).mean(axis=0)

    v = [tangent @ U[:, k] for k in range(K)]
    out = dict(case=name, n=n, K=K, config=cfg, gamma=GAMMA, discount=DISCOUNT, seed_tune=SEED_TUNE,
               seeds_eval=seeds, km_grid_index=i, km_grid_points=km_points, penalty_mvd=penalty_mvd, penalty_floor=penalty,
               p=list(map(float, p)), penalty_k=[float(x) / 2 for x in p],
               tangent_variance_shares=shares[:max(K, 3)].tolist(),
               directions=[dict(k=k + 1, loadings=dict(zip(names, map(float, v[k]))),
                                **loadings_note(name, names, v[k])) for k in range(K)],
               banks=rows, mvd_mean=mvd.tolist(), tilt_mean=tilt.tolist(),
               gain_mean=gm, gain_se=gse, gain_t_lo=glo, t_crit=tcrit,
               pct_of_mvd=100.0 * gm / mvd[2],
               d_trading=float(mvd[0] - tilt[0]), d_subopt=float(mvd[1] - tilt[1]),
               quick=quick, seconds=round(time.time() - t0, 1))
    return out


def report(o):
    print(f"\n[{o['case']}] n={o['n']}  K={o['K']}  {'QUICK (not the slide)' if o['quick'] else 'slide configuration'}")
    print(f"  MvD penalty = {o['penalty_mvd']:.4f} (grid point {o['km_grid_index'] + 1} of {o['km_grid_points']})")
    print(f"  tilted policy: floor penalty = {o['penalty_floor']:.4f}, p = {np.round(o['p'], 4).tolist()} "
          f"(slide penalty_k = p_k/2 = {np.round(o['penalty_k'], 4).tolist()})")
    for dct in o["directions"]:
        extra = "  ".join(f"{k} {v:+.2f}" for k, v in dct.items() if k.startswith("corr"))
        print(f"  v_{dct['k']}: {extra}")
    m, t = o["mvd_mean"], o["tilt_mean"]
    print(f"  long-run cost, mean of {len(o['banks'])} banks (trading / sub-opt / total, bps):")
    print(f"    MvD     {m[0]:7.3f} / {m[1]:7.3f} / {m[2]:7.3f}")
    print(f"    tilted  {t[0]:7.3f} / {t[1]:7.3f} / {t[2]:7.3f}")
    print(f"  gain (MvD - tilted) = {o['gain_mean']:.4f} bps, SE {o['gain_se']:.4f} across banks, "
          f"= {o['pct_of_mvd']:.2f}% of MvD's cost")
    print(f"    of which lower trading {o['d_trading']:+.4f}, lower sub-optimality {o['d_subopt']:+.4f}")
    print(f"  ({o['seconds']} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Factor tilts vs. MvD (frame 'Factor tilts')")
    ap.add_argument("--case", choices=["all", "decile", "bm25"], default="all")
    ap.add_argument("--quick", action="store_true", help="small path counts (not the slide numbers)")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun
    names = ["decile", "bm25"] if args.case == "all" else [args.case]
    stem = "factor_tilts" + ("" if args.case == "all" else "_" + args.case) + ("_quick" if args.quick else "")
    with OutputRun(args.outdir, stem, (stem + ".json",)) as run:
        run.params = dict(gamma=GAMMA, discount=DISCOUNT, seed_tune=SEED_TUNE, cases=names, quick=args.quick)
        res = {}
        for nm in names:
            res[nm] = run_case(nm, args.quick)
            report(res[nm])
        with run.path(stem + ".json").open("w") as f:
            json.dump(res, f, indent=1)
