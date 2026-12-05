"""
vfa_factor.py  --  Ken French universes, the greedy rebalancing QP, and tangent factors.
=======================================================================================
Helpers used by the no-trade-region and factor-tilt frames:

    load_universe(name)   'decile' (10 size deciles) or 'bm25' (25 size x B/M portfolios):
                          monthly covariance (last 252 complete days on or before data_french.END_DATE,
                          shrunk toward its diagonal), equal-weight target phi*, flat 45 bps cost
    _make_osqp(...)       the per-period greedy QP of the penalty policy,
                              min_phi  tau'|phi - phi^-| + (gamma/2)(phi - phi*)'Sig_an(phi - phi*) + 1/2 z'H_z z,
                              z = tangent'(phi - phi*),  s.t. 1'phi = 1,
                          set up once in OSQP; each period only the bounds change
    tangent_factors(...)  the leading directions v_k of the frame "Many assets: tune a few
                          directions": eigenvectors of the tangent covariance tangent'Sig_an tangent,
                          largest first, each signed so that its largest weight is positive

Reverse optimization (mu = gamma * Sigma * phi*) makes the equal-weight target the
mean-variance optimum, so it is the frictionless optimum by construction.

The research experiment that used to be this file's __main__ (24-month tuning of
per-factor penalties without an isotropic floor) is in
Legacy/research_vfa/kit_research_code_20261108/.
"""
import numpy as np
import scipy.sparse as sp
import osqp
import data_french as D
import vfa_lsmc as V

GAMMA = 7.5                        # risk aversion of the mean-variance loss (slides: 7.5)
_URL_5x5 = D._URL_5x5                # 25_Portfolios_5x5_Daily_CSV.zip (see data_french.py)


def load_universe(name):
    """Return (names, Sig_mo, phi_star, tau) for name in {'decile', 'bm25'}."""
    if name == "decile":
        c = D.decile_case(); return list(c.names), c.Sigma, c.phi_star, c.tau
    if name == "bm25":
        raw = D._fetch_zip(_URL_5x5)
        names, dates, data = D._parse_french_csv(raw)
        ok = ~np.any(np.isnan(data), axis=1)
        wdates, R = D._window(dates[ok], data[ok])        # last 252 complete days on or before D.END_DATE
        print(f"  [bm25]  window={R.shape[0]}d ({wdates[0]}-{wdates[-1]})")
        Sig_mo = D._diagonal_shrink(R)[0] * 21.0
        m = len(names)
        return names, Sig_mo, np.full(m, 1.0 / m), np.full(m, 0.0045)
    raise ValueError(name)


def _make_osqp(phi_star, Sig_an, gamma, tau, tangent, H_z):
    """Set up the greedy QP once (variables phi and the trade size |phi - phi^-|).
    Returns (solver, n); call solver.update(u=[phi^-, -phi^-, 1]) then solver.solve()."""
    n = len(phi_star)
    Hc = V._psd_floor(gamma * Sig_an + tangent @ H_z @ tangent.T)
    P = sp.block_diag([sp.csc_matrix(Hc), 1e-9 * sp.eye(n)], format="csc")
    q = np.concatenate([-Hc @ phi_star, np.asarray(tau, float)])
    I = sp.eye(n, format="csc")
    A = sp.vstack([sp.hstack([I, -I]), sp.hstack([-I, -I]),
                   sp.hstack([sp.csc_matrix(np.ones((1, n))), sp.csc_matrix((1, n))])], format="csc")
    INF = 1e10
    l = np.concatenate([-INF * np.ones(2 * n), [1.0]])
    u = np.concatenate([np.zeros(2 * n), [1.0]])
    m = osqp.OSQP()
    m.setup(P=P, q=q, A=A, l=l, u=u, verbose=False, warm_start=True, eps_abs=1e-7, eps_rel=1e-7, polish=True)
    return m, n


def tangent_factors(tangent, Sig_an, k):
    """Top-k eigenvectors (in tangent coordinates) of tangent'Sig_an tangent and the variance
    shares of all n-1 eigenvalues.  The direction in weight space is v_k = tangent @ U[:, k]."""
    w, Vv = np.linalg.eigh(tangent.T @ Sig_an @ tangent)
    o = np.argsort(w)[::-1]; w, Vv = w[o], Vv[:, o]
    U = Vv[:, :k].copy()
    for j in range(k):
        v = tangent @ U[:, j]
        if v[np.argmax(np.abs(v))] < 0:
            U[:, j] = -U[:, j]
    return U, w / w.sum()
