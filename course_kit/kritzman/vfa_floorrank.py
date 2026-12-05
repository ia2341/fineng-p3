"""
vfa_floorrank.py  --  isotropic floor plus per-direction penalties, long-run cost.
================================================================================
The policy of the frame "Many assets: tune a few directions".  In tangent coordinates
z = tangent'(phi - phi*) its penalty Hessian is

    H_z = 2 penalty I + sum_{k<=K} p_k u_k u_k'

  * penalty: the isotropic floor, the slide's penalty (MvD = all p_k = 0);
  * u_k    : top-k eigenvectors of the tangent covariance tangent'Sig_an tangent (the
             slide's v_k is tangent u_k: size slope, curvature, ...);
  * p_k>=0 : cost-tuned per-direction penalties.  SCALE: p_k here is TWICE the slide's
             penalty_k (the slide's term penalty_k (v_k'(phi - phi*))^2 has Hessian
             2 penalty_k v_k v_k').

Functions (used by factor_tilts.py):
    Hz_fb(penalty, p, U)      the penalty Hessian above
    Jinf(Hz, paths, ...)      long-run discounted total cost (bps) of that policy, summed over
                              the months of `paths` (a truncation of the infinite horizon)
    tune_fb(...)              coordinate descent over (penalty, p_1..p_K) on tuning paths
    gain_vec(...)             per-bank cost of MvD minus cost of the tilted policy,
                              on shared paths (common random numbers)
    summarize(g, tcrit)       mean, standard error and t-interval lower bound

The risk aversion gamma is a required keyword argument of Jinf, tune_fb and gain_vec, so the
caller's value is used both to tune and to score (there is no module-level default here).

The research protocol that used to be this file's __main__ (three tuning seeds, a
24-month positive control, pre-registered ranks) is in
Legacy/research_vfa/kit_research_code_20261108/.
"""
import numpy as np
import vfa_routeB_lsmc as L

DISCOUNT = 0.98            # monthly discount factor (slides: "monthly discount factor 0.98")
# two-sided t_{dof}(.975); dof = n_banks - 1.  (n=6 banks -> 2.571, NOT 2.)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201}


def Hz_fb(penalty, p, U):
    """H_z = 2 penalty I + sum_k p_k u_k u_k'  (floor + low-rank PCA bumps)."""
    H = 2.0 * penalty * np.eye(U.shape[0])
    for k in range(len(p)):
        H = H + p[k] * np.outer(U[:, k], U[:, k])
    return H


def Jinf(Hz, paths, phi_star, Sig_an, tau, tangent, discount=DISCOUNT, *, gamma):
    """Long-run discounted total cost (trading + sub-optimality, bps) of the policy Hz."""
    tr, su = L.eval_Jinf(paths, phi_star, Sig_an, gamma, tau, tangent, Hz, discount)
    return tr + su


def tune_fb(U, r, penalty0, p0, paths, phi_star, Sig_an, tau, tangent, allow_neg=False, rounds=2, discount=DISCOUNT,
            *, gamma):
    """Joint coordinate descent over (penalty, p_1..p_r), seeded at p0 (MvD if p0=0).
    ADDITIVE p-grid so p=0 is not a fixed point.  Primary: p_k>=0; allow_neg adds
    negatives (PSD via 2 penalty + p_k >= eps).  Returns (penalty, p, J_tune).
    A note is printed if a value kept in the last round is an end of its sweep's candidates
    (either end for the floor, the top for p_k; the bottom of a p_k sweep is the constraint
    p_k >= 0, or the PSD limit with allow_neg, not a grid cap)."""
    penalty = float(penalty0); p = np.array(p0, float)
    def J(penalty_, p_):
        return Jinf(Hz_fb(penalty_, p_, U), paths, phi_star, Sig_an, tau, tangent, discount, gamma=gamma)
    best = J(penalty, p)
    last_sweeps = []
    for _ in range(rounds):
        last_sweeps = []                       # (name, kept value, candidates) of this round
        cands = penalty * np.geomspace(0.7, 1.5, 6)
        for dd in cands:
            j = J(dd, p)
            if j < best - 1e-4:
                best, penalty = j, dd
        last_sweeps.append(("floor penalty", penalty, cands, True))
        for k in range(r):
            if allow_neg:
                base = penalty * np.array([-1.8, -1., -.5, -.2, 0., .3, .7, 1.5, 3., 6.])
                base = np.clip(base, -2 * penalty + 1e-3, None)
            else:
                base = penalty * np.array([0., .25, .5, 1., 2., 4., 8.])
            for pp in base:
                q = p.copy(); q[k] = pp
                j = J(penalty, q)
                if j < best - 1e-4:
                    best, p = j, q
            last_sweeps.append((f"p_{k + 1}", p[k], base, False))
    for name, v, cands, both_ends in last_sweeps:
        if v == cands[-1] or (both_ends and v == cands[0]):
            print(f"  note: tune_fb: {name} = {v:.4g} is an end of its last coordinate sweep "
                  f"({cands[0]:.4g} to {cands[-1]:.4g}); a further sweep could move it", flush=True)
    return penalty, p, best


def gain_vec(Hz, HzKM, banks, phi_star, Sig_an, tau, tangent, discount=DISCOUNT, *, gamma):
    """CRN-differenced per-bank gain  J_inf(MvD, bank) - J_inf(Hz, bank)  (shared paths)."""
    return np.array([Jinf(HzKM, ep, phi_star, Sig_an, tau, tangent, discount, gamma=gamma)
                     - Jinf(Hz, ep, phi_star, Sig_an, tau, tangent, discount, gamma=gamma)
                     for ep in banks])


def summarize(g, tcrit):
    m = float(g.mean()); se = float(g.std(ddof=1) / np.sqrt(len(g)))
    return m, se, m - tcrit * se          # mean, se, t-CI lower bound
