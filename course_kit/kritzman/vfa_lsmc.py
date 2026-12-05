"""
vfa_lsmc.py  --  simplex-tangent geometry and the fast MvD baseline (Kritzman section)
=====================================================================================
Three helpers used by the no-trade-region and factor-tilt frames:

    tangent_basis(n)   orthonormal basis `tangent` (n, n-1) of the budget-simplex tangent
                       {v : sum_i v_i = 0}; deviations are phi - phi* = tangent z
    _psd_floor(M)      symmetrize a matrix and floor its eigenvalues (keeps the QP solvable)
    tune_diag_penalty(...)  tune the penalty of the fast diagonal-MvD rule (a starting value
                       for the full-QP tuning)

The weights live on the budget simplex 1'phi = 1, so a penalty matrix is defined on the
(n-1)-dimensional tangent, in reduced coordinates z = tangent'(phi - phi*).  A penalty
1/2 z'H_z z with H_z = 2 penalty I is exactly MvD's penalty*||phi - phi*||^2 (the basis
is orthonormal).

The value-function-approximation research that used to live here (fitted continuation
values, rollouts, policy iteration) is in Legacy/research_vfa/kit_research_code_20261108/.
"""
import numpy as np
import simulate


# ----------------------------------------------------------------------------- #
#  Simplex tangent geometry                                                     #
# ----------------------------------------------------------------------------- #
def tangent_basis(n):
    """Orthonormal basis (shape (n, n-1)) for the budget-simplex tangent
    {v in R^n : sum_i v_i = 0}.  Columns are orthonormal and sum to zero, so
    z = tangent'(phi - phi*) are the identifiable reduced coordinates and phi - phi* = tangent z."""
    _, _, vt = np.linalg.svd(np.ones((1, n)))   # vt[0] ~ 1-direction; vt[1:] span the null space
    return vt[1:].T


def _psd_floor(M, eps=1e-9):
    """Symmetrize and floor eigenvalues at eps (only to keep the QP solvable; the
    CEC term already makes the combined Hessian strictly PD in practice)."""
    M = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M)
    if w.min() < eps:
        M = (V * np.maximum(w, eps)) @ V.T
        M = 0.5 * (M + M.T)
    return M


# ----------------------------------------------------------------------------- #
#  Fast baseline: tune the diagonal-MvD penalty                                  #
# ----------------------------------------------------------------------------- #
def tune_diag_penalty(phi_star, Sig_mo, Sig_an, gamma, tau, seed=999, n_paths=2000):
    """Tune the diagonal-MvD penalty by total cost on n_paths 24-month tuning paths (seed 999).
    This is a preliminary value: the callers use it only to place the grid of their final
    search, which is extended past an end if its best value lands there.  A note is printed
    if this preliminary value is an end of its own grid (0.05-1.2)."""
    paths = simulate.gen_paths(np.zeros(len(phi_star)), Sig_mo, 24, n_paths, seed)
    grid = np.geomspace(0.05, 1.2, 40)
    best = float(min(grid, key=lambda penalty: sum(simulate.eval_mvd_diag(paths, phi_star, Sig_an, gamma, tau, penalty))))
    if best in (float(grid[0]), float(grid[-1])):
        print(f"  note: the preliminary penalty {best:.4g} is an end of its grid (0.05-1.2); it only "
              f"places the final search, whose grid is extended if needed", flush=True)
    return best
