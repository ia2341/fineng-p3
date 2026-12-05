"""
vfa_routeB_lsmc.py  --  the long-run (discounted) cost of a penalty policy.
==========================================================================
Two helpers used by the no-trade-region and factor-tilt frames:

    osqp_greedy(...)  the per-period greedy QP  min_phi TC(phi, phi^-) + CEC(phi) + 1/2 z'H_z z,
                      z = tangent'(phi - phi*), solved by warm-started OSQP;
    eval_Jinf(...)    long-run discounted (factor `discount` per month) trading and
                      sub-optimality cost of that policy, in bps, averaged over paths.

The research experiment that used to be this file's __main__ (fitted policy iteration
with a long-horizon Monte Carlo cost-to-go, to test whether a fitted value-function
policy beats MvD) is in Legacy/research_vfa/kit_research_code_20261108/.
"""
import numpy as np
import scipy.sparse as sp
import osqp
import vfa_lsmc as V


def osqp_greedy(phi_star, Sig_an, gamma, tau, tangent, H_z):
    """Return (decide, solver): decide(phi_minus_batch) solves the greedy QP for each row."""
    n = len(phi_star)
    Hc = V._psd_floor(gamma * Sig_an + tangent @ H_z @ tangent.T)
    P = sp.block_diag([sp.csc_matrix(Hc), 1e-9 * sp.eye(n)], format="csc")
    q = np.concatenate([-Hc @ phi_star, np.asarray(tau, float)])
    I = sp.eye(n, format="csc")
    A = sp.vstack([sp.hstack([I, -I]), sp.hstack([-I, -I]),
                   sp.hstack([sp.csc_matrix(np.ones((1, n))), sp.csc_matrix((1, n))])], format="csc")
    INF = 1e10
    m = osqp.OSQP()
    m.setup(P=P, q=q, A=A, l=np.concatenate([-INF * np.ones(2 * n), [1.0]]),
            u=np.concatenate([np.zeros(2 * n), [1.0]]), verbose=False, warm_start=True,
            eps_abs=1e-7, eps_rel=1e-7, polish=True)

    def decide(phi_minus_batch):
        out = np.empty_like(phi_minus_batch)
        for i in range(len(phi_minus_batch)):
            phi_minus = phi_minus_batch[i]; m.update(u=np.concatenate([phi_minus, -phi_minus, [1.0]])); r = m.solve()
            out[i] = r.x[:n] if (r.x is not None and r.info.status_val in (1, 2)) else phi_minus
        return out
    return decide, m


def eval_Jinf(paths, phi_star, Sig_an, gamma, tau, tangent, H_z, discount, per_path=False):
    """Discounted trading and sub-optimality cost (bps) of the greedy policy with
    penalty H_z, summed over the months of `paths` (n_paths, months, n) with factor
    `discount` per month, starting on target.  Sub-optimality is charged on the weights held
    entering each month.  Returns the path averages (trading, subopt); with
    per_path=True returns the two per-path arrays instead (for paired standard errors)."""
    Pn, Tn, n = paths.shape
    decide, _ = osqp_greedy(phi_star, Sig_an, gamma, tau, tangent, H_z)
    tr = su = 0.0
    tr_p, su_p = np.zeros(Pn), np.zeros(Pn)
    for p in range(Pn):
        phi = phi_star.copy(); disc = 1.0
        for t in range(Tn):
            dv = phi - phi_star; c_su = disc * 0.5 * gamma * (dv @ Sig_an @ dv)
            su += c_su; su_p[p] += c_su
            gd = phi * (1.0 + paths[p, t]); phi_minus = gd / gd.sum()
            phi_new = decide(phi_minus[None, :])[0]
            c_tr = disc * float(tau @ np.abs(phi_new - phi_minus))
            tr += c_tr; tr_p[p] += c_tr
            phi = phi_new; disc *= discount
    if per_path:
        return 1e4 * tr_p, 1e4 * su_p
    return 1e4 * tr / Pn, 1e4 * su / Pn
