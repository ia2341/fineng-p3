"""
costs.py  --  Kritzman, Myrgren & Page (2009) reproduction (15.456 DP_Numerical)
================================================================================
Core cost primitives. Pure functions -- no data is hard-coded here;
portfolios/covariances come from data_assetclass.py / data_french.py.
Notation as on the slides: weights phi (target phi*, written phi_star), per-asset
proportional trading costs tau, risk aversion gamma (7.5 in the reproductions).

Two sub-optimality-cost definitions are provided:
  cec_log   exp(E_U(phi*)) - exp(E_U(phi))   -- the log-utility CEC of the frame
            "Portfolio choice with trading costs" (Appendix A4), KMP's general definition
            (eq. 2, p.4); valid (>=0) only when phi* is the growth optimum of the scenarios.
  cec_mv    CE(phi*) - CE(phi) with CE = phi.mu - (gamma/2) phi'Sigma phi
            -- mean-variance certainty-equivalent loss; >=0 since
            mu = gamma*Sigma*phi* makes phi* the MV optimum by construction.
The reproductions use cec_mv.  That is KMP's own Table 5 measure: their figure of merit
averages CEC^MV + TC, "the certainty equivalent cost ... under mean-variance utility"
(eq. 12, p.11), with risk aversion 7.5 (eq. 10, p.9) and mean-variance optimal targets
(Table 4, eqs. 10-11).  The log CEC (eq. 2) is their general definition and the per-period
objective of their rule (eq. 7), not the measure behind Table 5.  The kit charges the loss
with the ANNUAL covariance; KMP do not state the horizon of their CEC^MV.
Equation and page numbers here refer to KMP (June 2008 manuscript), the version dated June 9,
2008; the typeset JOIM article was not checked.
"""
import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------------------- #
#  Reverse optimization (implied returns) and the optimal portfolios            #
# ----------------------------------------------------------------------------- #
def implied_mu(Sigma, phi_star, gamma):
    """Reverse optimization (a la Black-Litterman): given that the investor's
    *target* holding is phi*, what expected returns make phi* mean-variance
    optimal?  Invert the first-order condition of  max_w  w'mu - (gamma/2) w'Sigma w:
        mu = gamma * Sigma @ phi*        ("implied" or "equilibrium" returns).
    Intuition: assets that covary with the held portfolio (large (Sigma phi*)_i)
    must offer higher expected return to justify their weight; gamma scales how much.
    This is a chosen normalization: with the budget constraint 1'phi = 1, adding any constant
    times the vector of ones to mu leaves phi* optimal (see mv_optimal), and gamma*Sigma*phi*
    is the member of that family without the constant.
    gamma = 7.5 is KMP's lambda (eq. 10, p.9).  Their eq. (11) adds a multiple of the vector of
    ones (the budget constraint); the kit drops it, as above.  gamma ~ 1 is the growth-optimal
    level."""
    return gamma * (Sigma @ phi_star)


def mv_optimal(mu, Sigma, gamma):
    """Budget-constrained mean-variance optimum
        argmax_phi  phi.mu - (gamma/2) phi'Sigma phi   s.t.  1'phi = 1.
    FOC: mu - gamma Sigma phi = g 1, so  phi = (1/gamma) Sigma^{-1}(mu - g 1) with g set
    by the budget.  This is gamma-dependent.  With mu = gamma*Sigma*phi* it returns phi*
    exactly (and is invariant to adding any constant g0*1 to mu) -- the reverse-
    optimization round-trip check."""
    Si = np.linalg.inv(Sigma)
    ones = np.ones(len(mu))
    g = (ones @ Si @ mu - gamma) / (ones @ Si @ ones)   # Lagrange multiplier
    return (Si @ (mu - g * ones)) / gamma


def growth_optimal(scen, long_only=False):
    """Numerically maximise E[ln(1 + phi.r)] over the simplex 1'phi = 1
    (optionally phi >= 0). Used to check whether phi* is the growth optimum (cec_log)."""
    n = scen.shape[1]
    cons = [{"type": "eq", "fun": lambda phi: phi.sum() - 1.0}]
    bounds = [(0.0, 1.0)] * n if long_only else [(-2.0, 3.0)] * n
    obj = lambda phi: -expected_log_utility(phi, scen)
    res = minimize(obj, np.full(n, 1.0 / n), method="SLSQP",
                   bounds=bounds, constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 500})
    return res.x


# ----------------------------------------------------------------------------- #
#  Weight dynamics and transaction cost                                          #
# ----------------------------------------------------------------------------- #
def drift(phi, r):
    """Buy-and-hold weight drift over one period: if you do NOT trade, each asset's
    value grows by (1+r_j), so its weight becomes its share of the new total wealth,
        phi_j (1 + r_j) / sum_k phi_k (1 + r_k)     (the slide's phi^-).
    This passive drift away from phi* is exactly what forces costly rebalancing."""
    g = phi * (1.0 + r)
    return g / g.sum()


def tc(phi_new, phi_old, tau):
    """Proportional transaction cost of moving the portfolio from phi_old to phi_new:
        sum_j tau_j * |phi_new_j - phi_old_j|   (eq 3; the slide writes one tau).
    Linear in turnover -- this is the L1 term that, traded off against the quadratic
    sub-optimality cost, creates an optimal NO-TRADE region (the band) around phi*."""
    return float(np.dot(tau, np.abs(phi_new - phi_old)))


# ----------------------------------------------------------------------------- #
#  Sub-optimality cost                                                           #
# ----------------------------------------------------------------------------- #
def make_scenarios(mu, Sigma, m=50_000, seed=0):
    """Fixed equal-probability scenario set ~ N(mu, Sigma) for the CEC integral
    (eq 1). Held fixed so CEC is a smooth deterministic function of phi."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mu, Sigma, size=m)


def expected_log_utility(phi, scen):
    """E_U(phi) = mean_i ln(1 + phi.r_i) over scenario rows (eq 1), equal probability.
    Ruinous scenarios (1 + phi.r <= 0) are floored to avoid -inf (rare, monthly)."""
    g = np.maximum(1.0 + scen @ phi, 1e-12)
    return float(np.mean(np.log(g)))


def cec_log(phi, phi_star, scen):
    """KMP's general log/growth certainty-equivalent cost (eq. 2, p.4; log-wealth utility, eq. 1):
        exp(E_U(phi*)) - exp(E_U(phi)),   exp(E[ln(1+wr)]) = certainty-equiv gross return.
    It is not the measure behind KMP's Table 5, which averages the mean-variance CEC (eq. 12,
    p.11; cec_mv below), and the kit does not use it.  Kept to show why it does not fit these
    targets: it is >= 0 only when phi* maximizes the log utility, but the targets are
    mean-variance optimal at gamma = 7.5 (implied returns, eqs. 10-11), which is not the log
    optimum, so this CEC can go NEGATIVE for some drifts."""
    return float(np.exp(expected_log_utility(phi_star, scen))
                 - np.exp(expected_log_utility(phi, scen)))


def ce_mv(phi, mu, Sigma, gamma):
    """Mean-variance certainty equivalent  phi.mu - (gamma/2) phi'Sigma phi."""
    return float(phi @ mu - 0.5 * gamma * (phi @ Sigma @ phi))


def cec_mv(phi, phi_star, mu, Sigma, gamma):
    """The sub-optimality cost the kit uses, KMP's Table 5 measure (CEC^MV in eq. 12, p.11):
    the mean-variance certainty-equivalent loss
        CE(phi*) - CE(phi).
    When mu = gamma*Sigma*phi* (the implied returns from implied_mu), phi* is the MV
    optimum, so this is >= 0 by construction, and it simplifies to the clean quadratic
        (gamma/2) (phi - phi*)' Sigma (phi - phi*)
    -- the mu terms cancel.  That is exactly the form used by the vectorized
    _cec_mv_vec in simulate.py and by the QP objectives of eval_mvd_qp and eval_mvd_cvxpy; they agree because
    mu is the implied vector.  Reads as: the more you drift from the target (weighted by
    the covariance and risk aversion gamma), the more risk-adjusted return you give up.
    NOTE: charged with the ANNUAL Sigma in this study -- the
    sub-optimality is an annualized penalty sampled at each monthly monitoring date.  This is
    the kit's choice: KMP do not state the horizon of their CEC^MV."""
    return ce_mv(phi_star, mu, Sigma, gamma) - ce_mv(phi, mu, Sigma, gamma)
