"""
dp.py  --  backward-induction dynamic programming for the 2-asset Kritzman case.
================================================================================
The 2-asset simplex is 1-D (state = the first weight phi_1 in [0,1]). We discretize
phi_1 on a fine grid around the target (KMP search +/-5% around the target in 5,000 units for
two assets: KMP (June 2008 manuscript) p.12 and Table 6, p.19) and solve the Bellman recursion
(eq. 4, p.5, which has no discount factor; KMP's implementation estimates the future cost as a
discounted average over 50 sampled allocations, p.6; the kit's 24-month recursion is
undiscounted)

    J_t(phi) = CEC(phi) + E_r[ min_{phi_new}  ( TC(phi_new, drift(phi,r)) + J_{t+1}(phi_new) ) ],
    J_{T+1} = CEC (charge_final=True, as run_table5.py uses) or 0 (the default),

with the sub-optimality charged on the weight HELD entering the period (convention
H) using the ANNUAL covariance, and the drift using monthly returns. The inner
min_{phi_new}[ tau_tot|phi_new - phi^-| + J_{t+1}(phi_new) ] is an L1 "erosion" of
J_{t+1}, computed in O(G) per period by two sweeps -- so the whole backward pass is fast
despite the fine grid.  Drifted weights outside the grid (+/- half_width around the
target) are clipped to its edge.

solve_dp() returns the optimal expected cost; simulate_policy() follows the
optimal policy on evaluation paths to split the cost into trading vs sub-optimality.
"""
import numpy as np
import costs


def _erode(J, step):
    """The Bellman inner minimization, done cheaply.  At a drifted weight phi^- the DP
    must pick the best post-trade node phi_new:  min [ tau_tot|phi_new - phi^-| + J(phi_new) ].  Done naively
    that is O(G) work for EACH of G drifted points -> O(G^2) per period.  But because the
    trading cost tau_tot|.| is a fixed-slope cone, the lower envelope
        f[i] = min_j ( J[j] + step*|i - j| ),   step = tau_tot * grid_spacing
    is an L1 "erosion" of J computable in O(G) by two sweeps (forward then backward):
    each node either keeps its own value or pays one extra `step` to borrow its
    neighbour's.  This is what makes the fine 5001-node grid tractable on a laptop
    (KMP ran their DP on a 28-processor grid computing platform, manuscript p.6)."""
    f = J.copy()
    for i in range(1, len(f)):                 # forward sweep: borrow from the left
        f[i] = min(f[i], f[i - 1] + step)
    for i in range(len(f) - 2, -1, -1):        # backward sweep: borrow from the right
        f[i] = min(f[i], f[i + 1] + step)
    return f


def _grid(phi_star, half_width, G):
    return np.linspace(phi_star[0] - half_width, phi_star[0] + half_width, G)


def _cec_grid(grid, phi_star, Sigma_an, gamma):
    d0 = grid - phi_star[0]
    d1 = (1.0 - grid) - phi_star[1]
    S = Sigma_an
    return 0.5 * gamma * (d0 * d0 * S[0, 0] + 2 * d0 * d1 * S[0, 1] + d1 * d1 * S[1, 1])


def _drift_grid(grid, R):
    """Drifted X_1 for every grid node (rows) and return draw (cols).  (G, M)."""
    w = grid[:, None]
    num = w * (1.0 + R[:, 0])
    den = num + (1.0 - w) * (1.0 + R[:, 1])
    return num / den


def solve_dp(Sigma_mo, Sigma_an, phi_star, tau, gamma, T=24, half_width=0.05, G=5001,
             M=50, seed=0, charge_final=False):
    """Backward induction. Returns (J_start_bps, grid, J_list) where J_list[t] is
    the value of entering period t with each grid weight (t = 1..T+1)."""
    grid = _grid(phi_star, half_width, G)
    h = grid[1] - grid[0]
    tau_tot = tau[0] + tau[1]                      # TC = ctot*|wn - wd| (n=2)
    cec = _cec_grid(grid, phi_star, Sigma_an, gamma)
    rng = np.random.default_rng(seed)
    R = rng.multivariate_normal(np.zeros(2), Sigma_mo, size=M)

    # Backward induction (Bellman, eq 4).  J_t(phi) = expected remaining cost if you
    # ENTER period t holding weight phi and act optimally thereafter:
    #     J_t(phi) = CEC(phi)                     # sub-optimality of holding phi this period
    #            + E_r[ min_phi_new ( TC(phi_new, drift(phi,r)) + J_{t+1}(phi_new) ) ]   # trade, then continue
    # with J_{T+1} = CEC or 0 (see below).  The expectation over next-period
    # returns r is a Monte-Carlo average over M draws; the inner min is the erosion.
    J_list = [None] * (T + 2)
    # terminal value: nothing after the horizon (J_{T+1} = 0), or, with charge_final=True, the
    # CEC of the weights bought by the month-T trade (one reading of KMP eq. 4; see simulate.py)
    J_list[T + 1] = cec.copy() if charge_final else np.zeros(G)
    for t in range(T, 0, -1):
        f = _erode(J_list[t + 1], tau_tot * h)       # min[ tau_tot|phi_new-phi^-| + J_{t+1}(phi_new) ]
        wd = np.clip(_drift_grid(grid, R), grid[0], grid[-1])   # where each node drifts to
        f_wd = np.interp(wd.ravel(), grid, f).reshape(G, M)     # continuation value there
        J_list[t] = cec + f_wd.mean(axis=1)       # CEC(phi) + E_r[continuation]
    # Cost of starting the 2-year program ON the target -- the number the table reports.
    J_start = float(np.interp(phi_star[0], grid, J_list[1]))
    return 1e4 * J_start, grid, J_list


def simulate_policy(paths, phi_star, Sigma_mo, Sigma_an, tau, gamma, J_list, grid,
                    chunk=512, charge_final=False):
    """Follow the optimal DP policy on `paths` (monthly, zero-mean) and return
    (trading_bps, suboptimality_bps).  Policy at period t given the drifted weight phi^-:
    phi_new* = argmin over grid nodes of  tau_tot|phi_new - phi^-| + J_{t+1}(phi_new)."""
    P, T, n = paths.shape
    tau_tot = tau[0] + tau[1]
    phi = np.tile(phi_star, (P, 1)).astype(float)
    trading = np.zeros(P)
    subopt = np.zeros(P)
    S = Sigma_an
    for t in range(1, T + 1):
        d0 = phi[:, 0] - phi_star[0]; d1 = phi[:, 1] - phi_star[1]
        subopt += 0.5 * gamma * (d0*d0*S[0, 0] + 2*d0*d1*S[0, 1] + d1*d1*S[1, 1])
        g = phi * (1.0 + paths[:, t - 1])
        phi_minus_1 = (g[:, 0] / g.sum(axis=1))                       # drifted X_1, (P,)
        Jn = J_list[t + 1]                                    # value entering t+1
        # argmin over grid nodes, in chunks to bound memory
        wn = np.empty(P)
        for s in range(0, P, chunk):
            wdc = phi_minus_1[s:s + chunk][:, None]
            tot = tau_tot * np.abs(grid[None, :] - wdc) + Jn[None, :]
            wn[s:s + chunk] = grid[np.argmin(tot, axis=1)]
        trading += tau_tot * np.abs(wn - phi_minus_1)
        phi = np.column_stack([wn, 1.0 - wn])
    if charge_final:                                # the weights bought by the last trade
        d0 = phi[:, 0] - phi_star[0]; d1 = phi[:, 1] - phi_star[1]
        subopt += 0.5 * gamma * (d0*d0*S[0, 0] + 2*d0*d1*S[0, 1] + d1*d1*S[1, 1])
    return 1e4 * trading.mean(), 1e4 * subopt.mean()


if __name__ == "__main__":
    from data_assetclass import case
    import simulate
    c = case(2); gamma = 7.5
    Sig_mo, Sig_an, phi_star, tau = c.Sigma, c.Sigma * 12.0, c.phi_star, c.tau
    paths = simulate.gen_paths(np.zeros(2), Sig_mo, 24, 5000, seed=12345)
    print("  (G, hw,   M) :  DP value |  policy trading/sub-opt/total   (KMP 4.87/1.44/6.31, Exhibit A2)")
    for G, hw, M in [(5001, 0.05, 50), (5001, 0.05, 500), (5001, 0.08, 500),
                     (8001, 0.08, 2000)]:
        Js, grid, J_list = solve_dp(Sig_mo, Sig_an, phi_star, tau, gamma, G=G, half_width=hw, M=M, seed=0,
                                    charge_final=True)
        tr, su = simulate_policy(paths, phi_star, Sig_mo, Sig_an, tau, gamma, J_list, grid, charge_final=True)
        print(f"  ({G},{hw:.2f},{M:>4}) :  {Js:6.2f}  |  {tr:.2f} / {su:.2f} / {tr+su:.2f}")
