"""
data_assetclass.py  --  Kritzman, Myrgren & Page (2009) reproduction (15.456)
=============================================================================
The asset-class cases (n = 2..5) reproduced EXACTLY from the paper's own tables (checked
against KMP (June 2008 manuscript), pp.15-17):
  Table 2  standard deviations + per-unit transaction costs (KMP do not state the unit of the
           standard deviations; the values, e.g. 12.74% for the S&P 500, are annual-scale and
           the kit treats them as annual; KMP estimated them from monthly returns,
           October 2001 - September 2006, p.9)
  Table 3  correlations
  Table 4  assumed-optimal portfolio weights (the static rebalancing target), mean-variance
           optimal under KMP's eq. (10), p.9

Asset order (Table 2/3/4): Domestic Equities, Domestic Fixed Income,
Foreign Developed Equity, Foreign Bonds, Foreign Emerging Equity. The n-asset
case uses the first n of these (Table 4 columns are nested this way).  Notation as
on the slides: target weights phi* (PHI_STAR, field phi_star), trading costs tau (TAU).

Covariance convention: Sigma_annual = D R D with D = diag(sigma);
Sigma_monthly = Sigma_annual / 12 (all later computations are monthly).

These numbers are the EXACT inputs from the paper (no estimation or calibration);
the asset-class cases are fully self-contained -- no external data needed.
"""
from collections import namedtuple
import numpy as np

NAMES = ["DomEq", "DomFI", "ForDevEq", "ForBonds", "ForEmEq"]

# --- Table 2: annual standard deviations and per-unit (one-way) trading costs ---
# Sigma is annual here. Variance scales linearly with time (i.i.d. returns), so
# Sigma_monthly = Sigma_annual / 12. Equivalently, sigma_monthly = sigma_annual / sqrt(12).
# Trading costs tau_j are in decimal (0.0040 = 40 bps); charged as sum_j tau_j |delta_j|.
SIGMA_ANN = np.array([0.1274, 0.0396, 0.1341, 0.0820, 0.1851])
TAU       = np.array([0.0040, 0.0045, 0.0050, 0.0075, 0.0075])

# --- Table 3: correlation matrix (symmetric; lower triangle from the paper) ---
# Note the strong positive correlations within equities (DomEq-ForDevEq 0.84,
# DomEq-ForEmEq 0.77) and positive DomFI-ForBonds (0.53): diversification is
# primarily across the equity/fixed-income divide, not across regions.
CORR = np.array([
    [ 1.00, -0.31,  0.84, -0.14,  0.77],
    [-0.31,  1.00, -0.19,  0.53, -0.17],
    [ 0.84, -0.19,  1.00,  0.16,  0.83],
    [-0.14,  0.53,  0.16,  1.00, -0.05],
    [ 0.77, -0.17,  0.83, -0.05,  1.00],
])

# --- Table 4: assumed-optimal weights for each case (columns), first-n nested ---
# The paper organises Table 4 so that each n-asset column uses the FIRST n assets
# from the Table 2/3 order; this nesting means case(2) = {DomEq, DomFI},
# case(3) adds ForDevEq, etc. The target weights are exogenously given (assumed
# optimal by the institution), not solved from the covariance -- the paper's
# reverse-optimization (eq 10-11) recovers the implied mu consistent with them.
PHI_STAR = {
    2: np.array([0.60, 0.40]),
    3: np.array([0.40, 0.40, 0.20]),
    4: np.array([0.40, 0.25, 0.20, 0.15]),
    5: np.array([0.40, 0.25, 0.15, 0.15, 0.05]),
}

Case = namedtuple("Case", "n names sigma_ann corr Sigma phi_star tau")


def case(n):
    """Return the n-asset asset-class Case (monthly covariance).

    Sigma in the returned Case is MONTHLY (Sigma_annual / 12).  The CEC
    sub-optimality function in costs.py and simulate.py uses the ANNUAL
    covariance (Sigma * 12) so that the per-period penalty is the annualised
    certainty-equivalent loss sampled monthly.
    """
    if n not in PHI_STAR:
        raise ValueError(f"asset-class cases are n=2..5, got {n}")
    s   = SIGMA_ANN[:n]
    R   = CORR[:n, :n]
    Sig_ann = np.outer(s, s) * R              # D R D  (annual)
    Sig_mo  = Sig_ann / 12.0                  # variance scales with time
    x = PHI_STAR[n]
    assert abs(x.sum() - 1.0) < 1e-12, "Table-4 weights must sum to 1"
    return Case(n, NAMES[:n], s, R, Sig_mo, x, TAU[:n])


if __name__ == "__main__":
    for n in (2, 3, 4, 5):
        c = case(n)
        ev = np.linalg.eigvalsh(c.corr)
        print(f"n={n}  {c.names}")
        print(f"   phi*={c.phi_star}  sum={c.phi_star.sum():.3f}")
        print(f"   corr eigenvalues={np.round(ev, 3)}  (PD: {bool(ev.min() > 0)})")
        print(f"   monthly vols (%)={np.round(100*np.sqrt(np.diag(c.Sigma)), 3)}")
