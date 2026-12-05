"""
notrade3.py  --  frame "Three assets: the no-trade region"
==========================================================
Three correlated equities from KMP's asset-class inputs (domestic, foreign-developed and
emerging equity), equal-weight target phi* = (1/3, 1/3, 1/3), the assets' own trading
costs, monthly discount factor 0.98, mean-variance sub-optimality with risk aversion 7.5.

Two cost-tuned penalty policies, both greedy one-period QPs (no DP is solved):
    MvD           : one isotropic penalty, penalty Hessian H_z = q I with q = 2 penalty
    two penalties : H_z = q1 u_1 u_1' + q2 u_2 u_2' in tangent coordinates, where the
                    directions v_k = tangent u_k are the two eigenvectors of the tangent
                    covariance: v_1 (emerging minus developed, costly) and v_2 (domestic
                    minus foreign-developed, the cheap substitution)
Steps (all tuning on the TUNING paths, seed 999, 300 paths x 120 months, scored with the
discounted cost of the actual greedy QP; the fresh paths of step 4 select nothing):
  1. tune MvD's penalty over a 30-point geometric grid placed around a preliminary value;
     if the best penalty is an end of the grid, the grid is extended beyond it until the best
     penalty is inside (simulate.bracketed_search).  On the slide's settings the first grid's
     best value is its upper end, so the grid is extended;
  2. tune (q1, q2) over a 13 x 13 geometric grid around MvD (each axis 0.2-5 times MvD's
     q = 2 penalty), starting from MvD itself.  If step 1 extended its grid, the 13 x 13 grid
     around the first grid's best MvD value is searched as well (it is searched first), so
     re-centring never drops a candidate the first search would have tried.  If the best
     pair is an end of the combined axes, that axis is extended by 4 points at the same
     spacing and the new cells are searched;
  3. the no-trade region of each policy: the drifted weights (on a 121 x 121 grid in the
     (v_1, v_2) plane) at which the QP does not trade; the figure draws its convex hull,
     in percentage points of weight.
     The plotted regions are convex hulls of the no-trade points found on a 121 x 121 mesh of
     drifted weights in the (v_1, v_2) plane, spaced 0.27 percentage points; a hull drawn this way
     lies inside the exact region (up to the 1e-4 no-trade tolerance), whose edges an independent audit (Astra, 14 Nov 2026) computed to
     lie up to about 0.25 percentage points further out.  The figure shows the shapes, not precise
     boundaries;
  4. the gain of the two-penalty policy over MvD, in-sample (on the tuning paths) and on
     fresh paths (seed 12345, 1,000 paths x 120 months), with a paired standard error.
     The gain as a percentage of MvD's cost is a ratio of two path means; its standard error
     (pct_se) is the delta-method one, which includes the variation of the denominator.
The slide quotes the fresh-path gain.

COST CONVENTION.  Each month charges the trading cost of that month's trade and the
ANNUALIZED mean-variance loss (gamma/2)(phi-phi*)'Sigma_annual(phi-phi*) of the weights held
entering the month, both discounted by 0.98 per month and summed over the 120 months of a
path (a truncation of the infinite horizon; 0.98^120 = 0.09 of the weight is left out).

Run (from this folder):
    python notrade3.py            # the slide's settings (about 33 min; 1,992 s on 11 Nov 2026)
    python notrade3.py --quick    # coarse grids, few paths: about 70 s, NOT the slide
Output: --outdir (default ./output)/notrade3.json (notrade3_quick.json with --quick): penalties,
hull vertices, gains, and under "tuning" every grid searched, its costs and the position of the
chosen values; with a run record <name>_run.txt beside it (run_outputs.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
import simulate
import data_assetclass as D
import vfa_factor as F
import vfa_lsmc as V
import vfa_routeB_lsmc as L

# ----------------------------- parameters ---------------------------------- #
GAMMA = F.GAMMA                    # risk aversion 7.5
DISCOUNT = 0.98                # monthly discount factor
IDX = [0, 2, 4]                # DomEq, ForDevEq, ForEmEq in data_assetclass.NAMES
SEED_TUNE, SEED_EVAL = 999, 12345
FULL = dict(n_tune=300, months=120, km_points=30, q_points=13, hull_G=121, n_eval=1000)
QUICK = dict(n_tune=40, months=60, km_points=10, q_points=9, hull_G=41, n_eval=100)


def setup():
    """Inputs of the three-equity case: (phi_star, Sig_mo, Sig_an, tau, tangent, U)."""
    s = D.SIGMA_ANN[IDX]; R = D.CORR[np.ix_(IDX, IDX)]; tau = D.TAU[IDX]
    Sig_an = np.outer(s, s) * R; Sig_mo = Sig_an / 12.0
    phi_star = np.full(3, 1 / 3); tangent = V.tangent_basis(3); U, _ = F.tangent_factors(tangent, Sig_an, 2)
    return phi_star, Sig_mo, Sig_an, tau, tangent, U


def Hz2(q1, q2, U):
    """Penalty Hessian with weight q1 on direction u_1 and q2 on u_2 (tangent coordinates)."""
    return q1 * np.outer(U[:, 0], U[:, 0]) + q2 * np.outer(U[:, 1], U[:, 1])


def tune(cfg, q_extend=4, max_extensions=4):
    """Steps 1-2.  Returns (base, q1, q2, tuning paths, tuning record) with base = 2 x the
    tuned MvD penalty."""
    phi_star, Sig_mo, Sig_an, tau, tangent, U = setup()

    def Jinf(paths, Hz):
        tr, su = L.eval_Jinf(paths, phi_star, Sig_an, GAMMA, tau, tangent, Hz, DISCOUNT); return tr + su
    tp = simulate.gen_paths(np.zeros(3), Sig_mo, cfg["months"], cfg["n_tune"], seed=SEED_TUNE)
    penalty0 = V.tune_diag_penalty(phi_star, Sig_mo, Sig_an, GAMMA, tau)
    penalty_mvd, mvd_tuning = simulate.bracketed_search(
        lambda dd: Jinf(tp, 2 * dd * np.eye(2)), penalty0 * np.geomspace(0.35, 2.8, cfg["km_points"]),
        label="MvD penalty")
    base = 2 * penalty_mvd
    # the best value on the FIRST MvD grid (before any extension): if the search moved on,
    # the (q1, q2) grid around it is searched too, so no candidate of that grid is lost
    first_grid = [float(x) for x in penalty0 * np.geomspace(0.35, 2.8, cfg["km_points"])]
    mvd_cost_of = dict(zip(mvd_tuning["grid"], mvd_tuning["costs"]))
    first_best = min(first_grid, key=lambda x: mvd_cost_of[x])
    bases = ([2 * first_best] if first_best != penalty_mvd else []) + [base]

    # (q1, q2): MvD itself is the starting incumbent; a grid point replaces it only if it is
    # better by more than 1e-4 bps.  Each grid is searched q1-major, as in a double loop.
    ratio = (5.0 / 0.2) ** (1.0 / (cfg["q_points"] - 1))
    axes = [[float(x) for x in b * np.geomspace(0.2, 5.0, cfg["q_points"])] for b in bases]
    g = [sorted(set().union(*axes)) for _ in range(2)]      # the combined axis values
    cost = {}
    mvd_cost = Jinf(tp, Hz2(base, base, U))
    best = [mvd_cost, base, base, False]           # cost, q1, q2, chosen from the grid?

    t0 = time.time()

    def search(cells):
        todo = [c for c in dict.fromkeys(cells) if c not in cost]
        for i, (q1, q2) in enumerate(todo, 1):
            cost[(q1, q2)] = Jinf(tp, Hz2(q1, q2, U))
            if cost[(q1, q2)] < best[0] - 1e-4:
                best[:] = [cost[(q1, q2)], q1, q2, True]
            if i % 26 == 0 or i == len(todo):          # progress, console only
                print(f"  ... (q1, q2) search: {i} of {len(todo)} cells ({time.time() - t0:.0f} s)", flush=True)
    for ax in axes:
        search([(a, b) for a in ax for b in ax])
    extensions = []
    for _ in range(max_extensions):
        moved = False
        for k in (0, 1):
            if not best[3]:
                break                                    # MvD itself is best: no grid edge
            v = best[1 + k]
            if v == g[k][-1]:
                added = [v * ratio ** j for j in range(1, q_extend + 1)]
                g[k] = g[k] + added
                direction = "up"
            elif v == g[k][0]:
                added = [v / ratio ** j for j in range(q_extend, 0, -1)]
                g[k] = added + g[k]
                direction = "down"
            else:
                continue
            print(f"  note: q{k + 1} = {v:.4g} is an end of its search grid; extending that axis by "
                  f"{q_extend} points ({direction}) and searching the new cells", flush=True)
            extensions.append([f"q{k + 1}", direction])
            search([(a, b) for a in (added if k == 0 else g[0]) for b in (g[1] if k == 0 else added)])
            moved = True
        if not moved:
            break
    _, q1, q2, from_grid = best
    pos = [g[0].index(q1) + 1, g[1].index(q2) + 1] if from_grid else None
    at_edge = bool(pos) and (pos[0] in (1, len(g[0])) or pos[1] in (1, len(g[1])))
    if at_edge:
        print(f"  WARNING: (q1, q2) = ({q1:.4g}, {q2:.4g}) is still at an end of its search grid", flush=True)
    record = dict(preliminary_penalty=penalty0, mvd=mvd_tuning,
                  q_grid=dict(centres=bases, axes=axes, q1=g[0], q2=g[1], mvd_cost=mvd_cost,
                              chosen_position=pos, chosen_is_mvd=not from_grid,
                              extensions=extensions, at_edge=at_edge,
                              costs=[[a, b, c] for (a, b), c in cost.items()]))
    return base, q1, q2, tp, record


def region_hull(Hz, rng=0.16, G=121):
    """Step 3: convex hull (closed polygon, percentage points) of the no-trade set in the
    (v_1, v_2) plane of drifted weights."""
    phi_star, Sig_mo, Sig_an, tau, tangent, U = setup()
    m, nn = F._make_osqp(phi_star, Sig_an, GAMMA, tau, tangent, Hz)
    v1f, v2f = tangent @ U[:, 0], tangent @ U[:, 1]
    ax = np.linspace(-rng, rng, G); pts = []
    for a in ax:
        for b in ax:
            phi_minus = phi_star + a * v1f + b * v2f
            if phi_minus.min() < -0.05:
                continue
            m.update(u=np.concatenate([phi_minus, -phi_minus, [1.0]])); r = m.solve()
            phi_new = r.x[:nn] if (r.x is not None and r.info.status_val in (1, 2)) else phi_minus
            if np.max(np.abs(phi_new - phi_minus)) < 1e-4:
                pts.append((a, b))
    P = np.array(pts); h = ConvexHull(P); v = P[h.vertices]
    return np.vstack([v, v[:1]]) * 100.0          # close polygon; percentage points


def gain(paths, base, q1, q2):
    """Step 4: per-path costs of both policies on `paths`; paired gain and its SE."""
    phi_star, Sig_mo, Sig_an, tau, tangent, U = setup()
    trm, sum_ = L.eval_Jinf(paths, phi_star, Sig_an, GAMMA, tau, tangent, Hz2(base, base, U), DISCOUNT, per_path=True)
    tr2, su2 = L.eval_Jinf(paths, phi_star, Sig_an, GAMMA, tau, tangent, Hz2(q1, q2, U), DISCOUNT, per_path=True)
    jm, j2 = trm + sum_, tr2 + su2
    g = jm - j2
    N = len(g); ratio = g.mean() / jm.mean()
    # delta method for the ratio mean(g)/mean(jm): the SE of mean(g - ratio*jm), over mean(jm)
    pct_se = 100 * (g - ratio * jm).std(ddof=1) / np.sqrt(N) / jm.mean()
    return dict(n_paths=N, mvd=[float(trm.mean()), float(sum_.mean()), float(jm.mean())],
                two=[float(tr2.mean()), float(su2.mean()), float(j2.mean())],
                gain=float(g.mean()), gain_se=float(g.std(ddof=1) / np.sqrt(N)),
                pct=float(100 * g.mean() / jm.mean()), pct_se=float(pct_se))


def run(quick=False):
    cfg = QUICK if quick else FULL
    t0 = time.time()
    base, q1, q2, tp, tuning = tune(cfg)
    phi_star, Sig_mo, Sig_an, tau, tangent, U = setup()
    hull_mvd = region_hull(Hz2(base, base, U), G=cfg["hull_G"])
    hull_2p = region_hull(Hz2(q1, q2, U), G=cfg["hull_G"])
    fresh = simulate.gen_paths(np.zeros(3), Sig_mo, cfg["months"], cfg["n_eval"], seed=SEED_EVAL)
    return dict(config=cfg, quick=quick, base=base, q1=q1, q2=q2, anisotropy=q1 / q2,
                hull_mvd=hull_mvd.tolist(), hull_two=hull_2p.tolist(),
                gain_insample=gain(tp, base, q1, q2), gain_fresh=gain(fresh, base, q1, q2),
                tuning=tuning, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Three-asset no-trade region (frame 'Three assets')")
    ap.add_argument("--quick", action="store_true", help="coarse grids, few paths (not the slide)")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun
    stem = "notrade3" + ("_quick" if args.quick else "")
    with OutputRun(args.outdir, stem, (stem + ".json",)) as out:
        out.params = dict(gamma=GAMMA, discount=DISCOUNT, seed_tune=SEED_TUNE, seed_eval=SEED_EVAL,
                          **(QUICK if args.quick else FULL))
        o = run(args.quick)
        tm, tq = o["tuning"]["mvd"], o["tuning"]["q_grid"]
        print(f"[n3] MvD penalty {o['base'] / 2:.4f}: point {tm['argmin_position']} of {tm['n_points']} on the grid "
              f"{tm['grid'][0]:.4g}-{tm['grid'][-1]:.4g}" + (" (extended)" if tm["extensions"] else ""))
        print(f"[n3] (q1, q2): point {tq['chosen_position']} of {len(tq['q1'])} x {len(tq['q2'])}"
              + (" (extended)" if tq["extensions"] else ""))
        print(f"[n3] MvD base={o['base']:.3f}  2-param q1(v1)={o['q1']:.3f} q2(v2)={o['q2']:.3f}  anis={o['anisotropy']:.2f}")
        for lab, gg in (("in-sample (tuning paths, seed 999)", o["gain_insample"]),
                        ("fresh paths (seed 12345)", o["gain_fresh"])):
            print(f"[n3] {lab}, {gg['n_paths']} paths: MvD {gg['mvd'][2]:.4f} bps, two penalties "
                  f"{gg['two'][2]:.4f} bps; gain {gg['gain']:.4f} (SE {gg['gain_se']:.4f}) = "
                  f"{gg['pct']:.2f}% (SE {gg['pct_se']:.2f}) of MvD's cost")
        with out.path(stem + ".json").open("w") as f:
            json.dump(o, f, indent=1)
        print(f"({o['seconds']} s)")
