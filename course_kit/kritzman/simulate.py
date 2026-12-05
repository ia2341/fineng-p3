"""
simulate.py  --  Monte-Carlo evaluation for the Kritzman reproduction (15.456).

THE EXPERIMENT.  Start a portfolio on its target weights and simulate 24 months of
returns.  Each month the weights drift (passive buy-and-hold); a rebalancing RULE
decides whether/how to trade back toward the target.  We accumulate two costs and
report their average over many paths, in basis points:
    trading cost          -- paid when the rule trades (proportional, eq 3);
    sub-optimality cost   -- the certainty-equivalent penalty of holding off-target
                             weights (CEC, costs.cec_mv).
The whole point of the paper is the TRADE-OFF between them: trade often and you bleed
transaction costs; trade rarely and you bleed sub-optimality.  Each rule lies somewhere
on that frontier; the MvD heuristic and the DP aim for its minimum.

THE RULES (all evaluated here under the same paths = common random numbers):
    eval_threshold   -- tolerance bands (trade fully to target on a breach) and
                        calendar (trade fully every k months);
    eval_mvd2        -- MvD for n=2, closed-form soft-threshold (no-trade band);
    eval_mvd_diag    -- MvD via a fast separable approximation (Table 5 tuning until 15 Nov 2026;
                        now only vfa_lsmc's starting penalty);
    eval_mvd_qp      -- MvD via the exact full-covariance convex QP, OSQP called directly;
    eval_mvd_cvxpy   -- the same QP through CVXPY (OSQP or Clarabel; the --check-eps cross-check).

TIMING CONVENTION ("convention H" in the comments below): the sub-optimality of a period
is the CEC of the weights HELD ENTERING that period (after the previous period's trade,
before this period's drift); returns then drift the weights, and the rule may rebalance
at period-end, paying the trading cost.  This convention is consistent with KMP's appendix
exhibits (e.g. the monthly calendar's sub-optimality is 0.00 in Exhibits A2-A9, KMP (June 2008
manuscript) pp.21-24, since you re-enter every period on target); KMP do not spell out their
timing.  The sub-optimality charged is the mean-variance CEC, KMP's Table 5 measure (eq. 12,
p.11), with the annual covariance (the kit's choice).  Start on target (phi_0 = phi*); the runners pass zero-mean returns.

THE LAST TRADE (charge_final; 15 Nov 2026).  Under convention H the weights bought by the
month-T trade are never charged: a path ends right after that trade.  A stationary rule (MvD,
a band, a calendar) still trades in month T and pays for nothing, while a finite-horizon DP
solved with J_{T+1} = 0 sees this and does not trade then -- so the scored problem is in effect
T-1 months long (the month-1 charge is zero because every path starts on target).  With
charge_final=True every evaluator also charges the CEC of the weights held after the last
trade.  Since paths start on target, this is one reading of KMP's eq. (4) (KMP (June 2008
manuscript) p.5), in which each month's CEC is charged on the weights chosen that month and
the first decision follows a month of drift; KMP do not state the first-period order, and
their appendix exhibits do not settle it.  All T trades and all T holdings then count, for
every rule; dp.solve_dp(charge_final=True) uses J_{T+1} = CEC to match.  run_table5.py uses
charge_final=True.  With the charge, the month-T trade buys one month of lower loss; the DP,
which knows the horizon, still mostly declines it, while a stationary rule trades as usual
(at n = 2 this is worth about 0.12 bps to the DP against MvD) -- the end-of-horizon advantage
of a finite-horizon DP over stationary rules (KMP do not state their DP's terminal rule).  The default (False) is
kept for dp2_discounted.py (a stationary DP policy) and vfa_lsmc.tune_diag_penalty (a
preliminary penalty that only places a later grid).

Notation as on the slides: weights phi held, phi_minus = phi^- after the month's drift,
phi_new after trading, target phi_star = phi*, per-asset costs tau, risk aversion gamma,
MvD penalty `penalty`.  Threshold strategies are vectorized over paths (fast); the exact
MvD is looped (one QP solve per period per path).  `paths` carry the MONTHLY drift;
`Sigma_cec` is the ANNUAL covariance used by the sub-optimality charge.  All costs
returned in basis points.
"""
import numpy as np
from scipy.optimize import minimize
import costs


def gen_paths(mu, Sigma, T, n_paths, seed):
    """(n_paths, T, n) monthly returns ~ N(mu, Sigma).  Disjoint seeds give the
    independent tuning/evaluation streams.  The same seed with more paths or periods
    extends the same draw sequence (the first draws are shared)."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mu, Sigma, size=(n_paths, T))


def bracketed_search(cost, grid, label="penalty", factor=8.0, points=25, max_extensions=4):
    """Grid search for the minimiser of cost(x) over a positive, increasing grid, extended
    until the minimiser is not at either end of the grid.

    The first minimum on the grid wins (as with min() and np.argmin).  If it is the last
    grid point, the grid is extended beyond it by np.geomspace(last, factor * last, points)
    (24 more points, spanning a factor of 8) and the search continues; if it is the first
    point, by np.geomspace(first / factor, first, points) below it.  Each extension is
    printed, and a warning is printed if the minimiser is still at an end after
    max_extensions extensions.  A grid search can only find the best grid point: the result
    is the best penalty on the final grid, not an exact optimum.
    Returns (best, info) with info = dict(grid, costs, argmin_position (1-based),
    n_points, initial_range, extensions, at_edge)."""
    xs = [float(x) for x in grid]
    cs = [float(cost(x)) for x in xs]
    initial = [xs[0], xs[-1]]
    extensions = []
    while True:
        i = int(np.argmin(cs))
        if 0 < i < len(xs) - 1 or len(extensions) == max_extensions:
            break
        if i == len(xs) - 1:
            new = [float(x) for x in np.geomspace(xs[-1], factor * xs[-1], points)[1:]]
            print(f"  note: the best {label} {xs[i]:.4g} is the upper end of its search grid; "
                  f"extending the grid to {new[-1]:.4g} and searching again", flush=True)
            xs, cs = xs + new, cs + [float(cost(x)) for x in new]
            extensions.append(["up", new[-1]])
        else:
            new = [float(x) for x in np.geomspace(xs[0] / factor, xs[0], points)[:-1]]
            print(f"  note: the best {label} {xs[i]:.4g} is the lower end of its search grid; "
                  f"extending the grid down to {new[0]:.4g} and searching again", flush=True)
            xs, cs = new + xs, [float(cost(x)) for x in new] + cs
            extensions.append(["down", new[0]])
    i = int(np.argmin(cs))
    at_edge = i in (0, len(xs) - 1)
    if at_edge:
        print(f"  WARNING: the best {label} {xs[i]:.4g} is still an end of the search grid after "
              f"{len(extensions)} extensions", flush=True)
    elif extensions:
        print(f"  the best {label} is now {xs[i]:.4g}, point {i + 1} of {len(xs)}", flush=True)
    return xs[i], dict(grid=xs, costs=cs, argmin_position=i + 1, n_points=len(xs),
                       initial_range=initial, extensions=extensions, at_edge=at_edge)


# ---- vectorized primitives (phi has shape (P, n)) -------------------------- #
def _drift_vec(phi, r):
    g = phi * (1.0 + r)
    return g / g.sum(axis=1, keepdims=True)


def _cec_mv_vec(phi, phi_star, Sigma, gamma):
    dev = phi - phi_star
    return 0.5 * gamma * np.einsum("pi,ij,pj->p", dev, Sigma, dev)


def _tc_vec(phi_new, phi_old, tau):
    return np.abs(phi_new - phi_old) @ tau


def eval_threshold(paths, phi_star, Sigma_cec, gamma, tau, kind, param, charge_cec=True, charge_final=False):
    """Vectorized evaluation of a band / calendar strategy.
      kind='band'     : full rebalance to phi* when max_j |phi^-_j - phi*_j| > param
      kind='calendar' : full rebalance every `param` months
    `paths` carry the MONTHLY drift; `Sigma_cec` is the ANNUAL covariance used for
    the sub-optimality charge (the annualized certainty-equivalent penalty, charged
    at each monthly monitoring date).
    Returns (trading_bps, suboptimality_bps), averaged over paths."""
    P, T, n = paths.shape
    phi = np.tile(phi_star, (P, 1)).astype(float)
    trading = np.zeros(P)
    subopt = np.zeros(P)
    for t in range(1, T + 1):
        if charge_cec:
            subopt += _cec_mv_vec(phi, phi_star, Sigma_cec, gamma)  # held during period t
        phi_minus = _drift_vec(phi, paths[:, t - 1])
        if kind == "band":
            mask = np.max(np.abs(phi_minus - phi_star), axis=1) > param
        elif kind == "calendar":
            mask = np.full(P, (t % param) == 0)
        else:
            raise ValueError(kind)
        phi_new = np.where(mask[:, None], phi_star, phi_minus)
        trading += _tc_vec(phi_new, phi_minus, tau)
        phi = phi_new
    if charge_cec and charge_final:                 # the weights bought by the last trade
        subopt += _cec_mv_vec(phi, phi_star, Sigma_cec, gamma)
    return 1e4 * trading.mean(), 1e4 * subopt.mean()


def eval_mvd(paths, phi_star, mu, Sigma_cec, gamma, tau, penalty, long_only=False,
             ftol=1e-9, maxiter=100, charge_final=False):
    """Looped evaluation of the MvD heuristic with the FULL-covariance inner solve:
    each period  argmin_phi  CEC_mv(phi) + TC(phi, phi^-) + penalty * sum_i (phi_i - phi*_i)^2
    s.t. sum phi = 1  (and phi >= 0 iff long_only).  Exact but expensive (n-dim SLSQP
    per period per path); the slides' runs use eval_mvd_qp (eval_mvd_cvxpy supplies the
    independent solver check).  `paths` carry
    monthly drift; `Sigma_cec` is the annual covariance.
    Returns (trading_bps, suboptimality_bps, n_solver_failures)."""
    P, T, n = paths.shape
    cons = ({"type": "eq", "fun": lambda phi_next: phi_next.sum() - 1.0},)
    bounds = [(0.0, 1.0)] * n if long_only else None
    trading = subopt = 0.0
    fails = 0
    for p in range(P):
        phi = phi_star.copy()
        for t in range(1, T + 1):
            subopt += costs.cec_mv(phi, phi_star, mu, Sigma_cec, gamma)
            phi_minus = costs.drift(phi, paths[p, t - 1])

            def obj(phi_next, phi_minus=phi_minus):
                return (costs.cec_mv(phi_next, phi_star, mu, Sigma_cec, gamma)
                        + costs.tc(phi_next, phi_minus, tau)
                        + penalty * np.sum((phi_next - phi_star) ** 2))

            res = minimize(obj, phi_minus, method="SLSQP", bounds=bounds,
                           constraints=cons, options={"ftol": ftol, "maxiter": maxiter})
            if not res.success:
                fails += 1
            phi_new = res.x
            trading += costs.tc(phi_new, phi_minus, tau)
            phi = phi_new
        if charge_final:                            # the weights bought by the last trade
            subopt += costs.cec_mv(phi, phi_star, mu, Sigma_cec, gamma)
    return 1e4 * trading / P, 1e4 * subopt / P, fails


def eval_mvd2(paths, phi_star, Sigma_cec, gamma, tau, penalty, charge_final=False):
    """Analytic, vectorized MvD for the 2-asset case. The per-period problem
        min_x  (gamma/2)(x-xo)^2 (S11-2S12+S22) + (tau1+tau2)|x - wd| + 2 penalty (x-xo)^2
    (x = the first asset's weight, xo its target, wd its drifted weight) has the
    closed-form soft-threshold solution
        x* = xo + clip(wd - xo, -delta, delta),  delta = (tau1+tau2) / (2A),
        A   = (gamma/2)(S11 - 2 S12 + S22) + 2 penalty
    (partial rebalance to the edge of a no-trade band of half-width delta around
    the target). Convention H. Returns (trading_bps, suboptimality_bps)."""
    P, T, n = paths.shape
    assert n == 2
    tau_tot = tau[0] + tau[1]
    S = Sigma_cec
    A = 0.5 * gamma * (S[0, 0] - 2 * S[0, 1] + S[1, 1]) + 2.0 * penalty
    delta = tau_tot / (2.0 * A)
    xo = phi_star[0]
    phi = np.tile(phi_star, (P, 1)).astype(float)
    trading = np.zeros(P); subopt = np.zeros(P)
    for t in range(1, T + 1):
        subopt += _cec_mv_vec(phi, phi_star, S, gamma)
        phi_minus = _drift_vec(phi, paths[:, t - 1])
        x1 = xo + np.clip(phi_minus[:, 0] - xo, -delta, delta)
        phi_new = np.column_stack([x1, 1.0 - x1])
        trading += _tc_vec(phi_new, phi_minus, tau)
        phi = phi_new
    if charge_final:                                # the weights bought by the last trade
        subopt += _cec_mv_vec(phi, phi_star, S, gamma)
    return 1e4 * trading.mean(), 1e4 * subopt.mean()


QP_EPS = 1e-9          # OSQP absolute and relative tolerance for the MvD QP (eval_mvd_qp, eval_mvd_cvxpy)
QP_MAX_ITER = 100_000  # OSQP iteration limit
CHECK_SOLVER = "CLARABEL"   # the independent solver of run_table5.py --check-eps (interior point)


def eval_mvd_cvxpy(paths, phi_star, Sigma_cec, gamma, tau, penalty, long_only=False, solver="OSQP",
                   eps=QP_EPS, max_iter=QP_MAX_ITER, return_stats=False, charge_final=False):
    """MvD via a PARAMETERIZED convex QP (CVXPY). The per-period problem
        min_phi (gamma/2)(phi-phi*)'Sigma(phi-phi*) + sum_j tau_j|phi_j - phi^-_j| + penalty||phi-phi*||^2
        s.t. 1'phi = 1  (phi>=0 iff long_only)
    is convex.  Its first term is the mean-variance loss; KMP's rule (eq. 7, KMP (June 2008
    manuscript) p.7) and the slide "Approximate DP" write the CEC of eq. (2) there.  We build it
    ONCE with the drifted weight phi^- as a cp.Parameter and
    re-solve (warm-started OSQP) each period.  OSQP is a first-order method: its answer is
    only as accurate as its tolerances.  At its default tolerance the historical 100-portfolio
    total (run_table5.py --n100-history, penalty 1.5) was 9.77 bps in the 9 Nov 2026 run, against 9.52 at
    1e-9, so the tolerance is set explicitly (eps_abs = eps_rel = eps, default 1e-9) with an
    iteration limit, and every solve's status and residuals are recorded.  Called this way at
    1e-11, OSQP stopped at the iteration limit on most solves of the two-asset case (tried on
    30 paths), with primal residuals near 5e-10, so the tighter check uses solver="CLARABEL",
    an interior-point solver, with its gap and feasibility tolerances set to eps, for every
    case (run_table5.py --check-eps 1e-11).
    A solve that does not end "optimal" counts as failed and the period is left untraded.
    Returns (trading_bps, subopt_bps, n_failed), plus a dict of solver statistics
    (status counts, largest primal and dual residuals for OSQP, largest iteration count)
    when return_stats=True."""
    import cvxpy as cp
    P, T, n = paths.shape
    phi_next = cp.Variable(n)
    phi_minus = cp.Parameter(n)
    cons = [cp.sum(phi_next) == 1]
    if long_only:
        cons.append(phi_next >= 0)
    obj = (0.5 * gamma * cp.quad_form(phi_next - phi_star, cp.psd_wrap(Sigma_cec))
           + tau @ cp.abs(phi_next - phi_minus) + penalty * cp.sum_squares(phi_next - phi_star))
    prob = cp.Problem(cp.Minimize(obj), cons)
    sol = getattr(cp, solver)
    if solver == "OSQP":
        opts = dict(eps_abs=eps, eps_rel=eps, max_iter=max_iter)
    elif solver == "CLARABEL":
        opts = dict(tol_gap_abs=eps, tol_gap_rel=eps, tol_feas=eps, tol_ktratio=1e-9, max_iter=400)
    else:
        opts = {}
    trading = subopt = 0.0
    bad = 0
    status_counts, max_prim, max_dual, max_iters = {}, 0.0, 0.0, 0
    Sc = Sigma_cec
    for p in range(P):
        phi = phi_star.copy()
        for t in range(1, T + 1):
            dv = phi - phi_star
            subopt += 0.5 * gamma * (dv @ Sc @ dv)
            g = phi * (1.0 + paths[p, t - 1]); phi_minus_v = g / g.sum()
            phi_minus.value = phi_minus_v
            prob.solve(solver=sol, warm_start=True, **opts)
            status_counts[prob.status] = status_counts.get(prob.status, 0) + 1
            max_iters = max(max_iters, int(prob.solver_stats.num_iters or 0))
            info = getattr(prob.solver_stats.extra_stats, "info", None)   # OSQP only
            if info is not None:
                max_prim = max(max_prim, float(info.prim_res))
                max_dual = max(max_dual, float(info.dual_res))
            if phi_next.value is None or prob.status != "optimal":
                bad += 1; phi_new = phi_minus_v                    # fall back to no-trade
            else:
                phi_new = np.asarray(phi_next.value)
            trading += float(tau @ np.abs(phi_new - phi_minus_v))
            phi = phi_new
        if charge_final:                            # the weights bought by the last trade
            dv = phi - phi_star
            subopt += 0.5 * gamma * (dv @ Sc @ dv)
    out = (1e4 * trading / P, 1e4 * subopt / P, bad)
    if return_stats:
        st = dict(solver=solver, eps=eps, statuses=status_counts, max_iterations_used=max_iters)
        if solver == "OSQP":
            st.update(max_iter=max_iter, max_primal_residual=max_prim, max_dual_residual=max_dual)
        return out + (st,)
    return out


def eval_mvd_qp(paths, phi_star, Sigma_cec, gamma, tau, penalty, eps=QP_EPS, max_iter=QP_MAX_ITER,
                return_stats=False, charge_final=False):
    """MvD via OSQP called DIRECTLY (no CVXPY): the same per-period convex QP as eval_mvd_cvxpy,
        min_phi (gamma/2)(phi-phi*)'Sigma(phi-phi*) + sum_j tau_j|phi_j - phi^-_j| + penalty||phi-phi*||^2
        s.t. 1'phi = 1,
    written with auxiliary u_j >= |phi_j - phi^-_j| (variables (phi, u); constraints phi - u <= phi^-,
    -phi - u <= -phi^-, 1'phi = 1).  The problem is set up once; each period only the drifted
    weight phi^- changes, through the constraint bounds, and OSQP is warm-started from the last
    solution, with polishing.  Same solver and tolerances as eval_mvd_cvxpy (eps_abs = eps_rel = eps,
    default 1e-9, at most max_iter iterations), without CVXPY's per-solve overhead, which made the
    CVXPY call 9-40 times slower (benchmark of 15 Nov 2026).  A solve that does not end "solved"
    counts as failed and the period is left untraded.  Returns (trading_bps, subopt_bps, n_failed),
    plus a dict of solver statistics when return_stats=True.  charge_final: see the module docstring."""
    import osqp
    import scipy.sparse as sp
    P_, T, n = paths.shape
    H = gamma * Sigma_cec + 2.0 * penalty * np.eye(n)
    Pm = sp.block_diag([sp.csc_matrix(H), sp.csc_matrix((n, n))], format="csc")
    q = np.concatenate([-H @ phi_star, tau])
    I = sp.eye(n, format="csc")
    A = sp.vstack([sp.hstack([I, -I]), sp.hstack([-I, -I]),
                   sp.hstack([sp.csc_matrix(np.ones((1, n))), sp.csc_matrix((1, n))])], format="csc")
    lo = np.concatenate([np.full(2 * n, -np.inf), [1.0]])
    m = osqp.OSQP()
    m.setup(P=Pm, q=q, A=A, l=lo, u=np.concatenate([phi_star, -phi_star, [1.0]]), verbose=False,
            warm_start=True, eps_abs=eps, eps_rel=eps, max_iter=max_iter, polish=True)
    trading = subopt = 0.0
    bad = 0
    status_counts, max_prim, max_dual, max_iters = {}, 0.0, 0.0, 0
    Sc = Sigma_cec
    for p in range(P_):
        phi = phi_star.copy()
        for t in range(1, T + 1):
            dv = phi - phi_star
            subopt += 0.5 * gamma * (dv @ Sc @ dv)
            g = phi * (1.0 + paths[p, t - 1]); phi_minus_v = g / g.sum()
            m.update(u=np.concatenate([phi_minus_v, -phi_minus_v, [1.0]]))
            r = m.solve()
            st = r.info.status
            status_counts[st] = status_counts.get(st, 0) + 1
            max_iters = max(max_iters, int(r.info.iter))
            if r.info.prim_res is not None:
                max_prim = max(max_prim, float(r.info.prim_res))
                max_dual = max(max_dual, float(r.info.dual_res))
            if st != "solved" or r.x is None:
                bad += 1; phi_new = phi_minus_v                    # fall back to no-trade
            else:
                phi_new = np.asarray(r.x[:n])
            trading += float(tau @ np.abs(phi_new - phi_minus_v))
            phi = phi_new
        if charge_final:                            # the weights bought by the last trade
            dv = phi - phi_star
            subopt += 0.5 * gamma * (dv @ Sc @ dv)
    out = (1e4 * trading / P_, 1e4 * subopt / P_, bad)
    if return_stats:
        st = dict(solver="OSQP (direct)", eps=eps, max_iter=max_iter, statuses=status_counts,
                  max_iterations_used=max_iters, max_primal_residual=max_prim, max_dual_residual=max_dual)
        return out + (st,)
    return out


def eval_mvd_diag(paths, phi_star, Sigma_cec, gamma, tau, penalty, charge_final=False):
    """Fast, vectorized MvD via a DIAGONAL (separable) approximation of the CEC
    curvature: each asset gets a soft-threshold around its target with no-trade
    half-width delta_j = tau_j / (gamma*Sigma_jj + 2 penalty), then the weights are
    renormalized back onto the budget simplex. Until 15 Nov 2026 run_table5.py used it to
    TUNE the penalty (it picked penalties that were too high); run_table5.py now tunes with the
    full rule, eval_mvd_qp.  vfa_lsmc.tune_diag_penalty still uses it to centre a later grid.
    Sub-optimality still uses the FULL Sigma."""
    P, T, n = paths.shape
    a = gamma * np.diag(Sigma_cec) + 2.0 * penalty            # per-asset curvature
    delta = tau / a                                  # per-asset no-trade half-width
    phi = np.tile(phi_star, (P, 1)).astype(float)
    trading = np.zeros(P); subopt = np.zeros(P)
    for t in range(1, T + 1):
        subopt += _cec_mv_vec(phi, phi_star, Sigma_cec, gamma)
        phi_minus = _drift_vec(phi, paths[:, t - 1])
        phi_new = phi_star + np.clip(phi_minus - phi_star, -delta, delta)
        phi_new = phi_new / phi_new.sum(axis=1, keepdims=True)       # project back to the simplex
        trading += _tc_vec(phi_new, phi_minus, tau)
        phi = phi_new
    if charge_final:                                # the weights bought by the last trade
        subopt += _cec_mv_vec(phi, phi_star, Sigma_cec, gamma)
    return 1e4 * trading.mean(), 1e4 * subopt.mean()


def tune_penalty(paths, phi_star, mu, Sigma_cec, gamma, tau, penalty_grid, long_only=False):
    """Grid-search the MvD penalty minimizing the mean total cost over the (tuning) paths."""
    best = None
    table = []
    for penalty in penalty_grid:
        tr, su, _ = eval_mvd(paths, phi_star, mu, Sigma_cec, gamma, tau, penalty, long_only)
        table.append((penalty, tr + su))
        if best is None or tr + su < best[1]:
            best = (penalty, tr + su)
    return best[0], table
