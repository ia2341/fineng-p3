"""dp2_discounted.py -- frame "Two assets: the no-trade region".
2-asset Kritzman rebalancing (60/40 domestic equity / bonds, KMP's inputs), INFINITE-HORIZON
DISCOUNTED (monthly discount factor 0.98).  Value iteration on the 1-D state (the
equity weight) gives the stationary no-trade band of the DP; it is compared with the
no-trade band of the MvD penalty policy.

    J(phi) = CEC(phi) + E_r[ min_phi_new ( tau_tot|phi_new - drift(phi,r)| + 0.98 J(phi_new) ) ]   (fixed point)

CEC(phi) is the annualized mean-variance loss of the weights phi held during the month.  The
trade made at the end of that month, after the returns, is charged at the same date (not
discounted once more), as in the scorer vfa_routeB_lsmc.eval_Jinf that tunes the MvD penalty.
That scorer sums the discounted costs over 120 months of simulated paths, a truncation of the
infinite horizon (0.98^120 = 0.09 of the weight is left out).

Reuses dp.py's erosion (the O(G) inner min) and drift/CEC grids.  Seeds: DP return draws 0,
MvD tuning paths 999, evaluation paths 12345.

Run (from this folder):
    python dp2_discounted.py           # the slide's settings (about 3.5 min)
    python dp2_discounted.py --quick   # coarse grids, few paths: under a minute, NOT the slide
Output: --outdir (default ./output)/results_dp2.npz (results_dp2_quick.npz with --quick) with
dp_band, mvd_band, target, penalty_mvd, the value function J on its grid; both bands are printed.
A run record dp2_discounted_run.txt (dp2_discounted_quick_run.txt) goes beside it (run_outputs.py).
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import dp, simulate, vfa_lsmc as V, vfa_factor as F, vfa_routeB_lsmc as L
from data_assetclass import case

GAMMA = 7.5; DISCOUNT = 0.98
SEED_DP, SEED_TUNE, SEED_EVAL = 0, 999, 12345
FULL = dict(G=4001, M=1500, n_eval=3000, n_tune=400, km_points=40, band_G=4001)
QUICK = dict(G=801, M=300, n_eval=300, n_tune=60, km_points=12, band_G=801)


def solve_dp_inf(Sig_mo, Sig_an, phi_star, tau, gamma=GAMMA, discount=DISCOUNT, half_width=0.07, G=4001,
                 M=1500, seed=SEED_DP, maxit=600):
    """Value iteration to a STATIONARY J.  Stop when the no-trade band (the policy)
    stops moving -- it converges long before the value reaches machine tol."""
    grid = dp._grid(phi_star, half_width, G); h = grid[1] - grid[0]
    tau_tot = tau[0] + tau[1]
    cec = dp._cec_grid(grid, phi_star, Sig_an, gamma)
    rng = np.random.default_rng(seed)
    R = rng.multivariate_normal(np.zeros(2), Sig_mo, size=M)
    wd = np.clip(dp._drift_grid(grid, R), grid[0], grid[-1])     # (G, M) drift targets, fixed
    J = np.zeros(G); prev = None; stable = 0
    for it in range(maxit):
        f = dp._erode(discount * J, tau_tot * h)     # min over phi_new of trade cost + 0.98 J(phi_new)
        J = cec + np.interp(wd.ravel(), grid, f).reshape(G, M).mean(axis=1)
        if it % 10 == 0:
            print(f"  ... value iteration {it}", flush=True)       # progress, console only
            b = notrade_band(J, grid, tau_tot, discount)
            if prev is not None and abs(b[0]-prev[0]) < h and abs(b[1]-prev[1]) < h:
                stable += 1
                if stable >= 2: break
            else:
                stable = 0
            prev = b
    return J, grid, h, it


def notrade_band(J, grid, tau_tot, discount=DISCOUNT):
    """{wd : argmin_wn[ ctot|wn-wd| + discount*J(wn) ] == wd} -- the stationary no-trade band."""
    h = grid[1] - grid[0]; lo = hi = None
    for wd in grid:
        wn = grid[int(np.argmin(tau_tot * np.abs(grid - wd) + discount * J))]
        if abs(wn - wd) <= 1.5 * h:
            lo = wd if lo is None else lo; hi = wd
    return lo, hi


def mvd_band(phi_star, Sig_an, tau, penalty, lo=0.50, hi=0.70, G=4001):
    """No-trade band of the MvD greedy QP (CEC + isotropic penalty), n=2, by scanning the drifted weight."""
    tangent = V.tangent_basis(2); Hz = 2 * penalty * np.eye(1)
    m, n = F._make_osqp(phi_star, Sig_an, GAMMA, tau, tangent, Hz)
    ws = np.linspace(lo, hi, G); blo = bhi = None
    for w in ws:
        phi_minus = np.array([w, 1.0 - w])
        m.update(u=np.concatenate([phi_minus, -phi_minus, [1.0]])); r = m.solve()
        phi_new = r.x[:n] if (r.x is not None and r.info.status_val in (1, 2)) else phi_minus
        if abs(phi_new[0] - w) < 1e-5:
            blo = w if blo is None else blo; bhi = w
    return blo, bhi


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Two-asset discounted DP band vs MvD band")
    ap.add_argument("--quick", action="store_true", help="coarse grids, few paths (not the slide)")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun, require_finite
    name = "results_dp2" + ("_quick" if args.quick else "") + ".npz"
    with OutputRun(args.outdir, "dp2_discounted" + ("_quick" if args.quick else ""), (name,)) as run:
        run.params = dict(gamma=GAMMA, discount=DISCOUNT, seed_dp=SEED_DP, seed_tune=SEED_TUNE,
                          seed_eval=SEED_EVAL, tuning_months=120, **cfg)
        c = case(2); phi_star, Sig_mo, tau = c.phi_star, c.Sigma, c.tau
        Sig_an = Sig_mo * 12.0; tau_tot = tau[0] + tau[1]
        print(f"case(2) {list(c.names)} target {phi_star}  tau {tau}  discount={DISCOUNT}")
        J, grid, h, it = solve_dp_inf(Sig_mo, Sig_an, phi_star, tau, G=cfg["G"], M=cfg["M"])
        lo, hi = notrade_band(J, grid, tau_tot)
        # DP cost: simulate the stationary policy; its decision minimises tau_tot|phi_new - phi^-|
        # + 0.98 J(phi_new), so the value passed for every next month is 0.98 J
        paths = simulate.gen_paths(np.zeros(2), Sig_mo, 200, cfg["n_eval"], seed=SEED_EVAL)
        Jlist = [None] + [DISCOUNT * J] * (paths.shape[1] + 2)
        tr, su = dp.simulate_policy(paths, phi_star, Sig_mo, Sig_an, tau, GAMMA, Jlist, grid)
        print(f"DP converged in {it} iters.  cost(undisc, stationary policy) {tr:.2f}/{su:.2f}/{tr+su:.2f} bps")
        print(f"DP no-trade band: equity weight [{100*lo:.2f}%, {100*hi:.2f}%]  "
              f"(target {100*phi_star[0]:.0f}%, +/-{100*max(hi-phi_star[0],phi_star[0]-lo):.2f}%)")

        # tune the MvD penalty on the discounted objective, truncated at 120 months
        tangent = V.tangent_basis(2)
        tp = simulate.gen_paths(np.zeros(2), Sig_mo, 120, cfg["n_tune"], seed=SEED_TUNE)
        penalty0 = V.tune_diag_penalty(phi_star, Sig_mo, Sig_an, GAMMA, tau)
        def Jinf(penalty):
            trd, sud = L.eval_Jinf(tp, phi_star, Sig_an, GAMMA, tau, tangent, 2*penalty*np.eye(1), DISCOUNT); return trd+sud
        penalty_mvd, tuning = simulate.bracketed_search(Jinf, penalty0 * np.geomspace(0.35, 2.8, cfg["km_points"]),
                                                        label="MvD penalty")
        mlo, mhi = mvd_band(phi_star, Sig_an, tau, penalty_mvd, G=cfg["band_G"])
        print(f"MvD penalty={penalty_mvd:.3f}  no-trade band: [{100*mlo:.2f}%, {100*mhi:.2f}%]  "
              f"(+/-{100*max(mhi-phi_star[0],phi_star[0]-mlo):.2f}%)")
        require_finite("the two bands", lo, hi, mlo, mhi)
        np.savez(run.path(name), grid=grid, J=J, dp_band=[lo, hi], mvd_band=[mlo, mhi],
                 penalty_mvd=penalty_mvd, phi_star=phi_star, target=phi_star[0])
        run.notes.append(f"DP band [{100*lo:.3f}%, {100*hi:.3f}%] after {it} iterations; "
                         f"MvD band [{100*mlo:.3f}%, {100*mhi:.3f}%], penalty {penalty_mvd:.4f}")
        run.notes.append(f"MvD penalty: point {tuning['argmin_position']} of {tuning['n_points']} on the grid "
                         f"{tuning['grid'][0]:.4g}-{tuning['grid'][-1]:.4g} (extensions: {tuning['extensions'] or 'none'})")
