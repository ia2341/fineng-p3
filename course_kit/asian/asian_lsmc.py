"""
asian_lsmc.py  --  15.456 Numerical DP lecture
===============================================
Longstaff-Schwartz pricing of a Bermudan-Asian put: a put with strike K = 95 on
the 10-week moving average of a stock, exercisable weekly over two years.
Clean, student-readable rewrite of the original AsianOption.py.

Stock:  GBM, S0 = 100, sigma = 30%, risk-free r = 5% (risk-neutral drift = r).
Average:  A_t = mean of the last 10 weekly prices.  Payoff at exercise = max(K - A, 0).
Continuation value is approximated by a degree-2 polynomial regression on the
in-the-money paths, under two state specifications:
    spec='avg'  : regress on the average A            -> {1, A, A^2}
    spec='both' : regress on price S and average A     -> {1, S, A, S^2, A^2, S*A}

Exercise is allowed once the 10-week average is defined (from week 10 on).
Run as a script: in-sample prices on 100,000 paths (seed 1) and out-of-sample prices
with 95% intervals on 10,000 fresh paths (seed 2) -- frames "Results: two
specifications" and "Results: out-of-sample pricing".
Exercise region at t = 1 (frames "Results, p.2" to "Results, p.4"): exercise_region.py,
which refits Spec 2 on the first 60,000 of the 100,000 pricing paths (same seed).
In-sample bias against the number of paths: path_sweep.py.
"""
import numpy as np

S0, K    = 100.0, 95.0
r, sigma = 0.05, 0.30
dt       = 1 / 52
NW       = 104                     # weeks (2 years)
navg     = 10                      # 10-week moving average
first_ex = navg                    # first exercise week, t = 10/52: A averages weeks 1..10
disc     = np.exp(-r * dt)         # one-week discount factor


def moving_average(S):
    """Trailing navg-week average of each path (navg = 10 on the slides; matches the original definition).
    Column j >= 10 is the mean of weeks j-9..j; columns 0-9 hold partial sums / 10 and
    are not averages (exercise starts at week 10, so they are never used)."""
    c = np.cumsum(S, axis=1)
    out = c.copy()
    out[:, navg:] = c[:, navg:] - c[:, :-navg]
    return out / navg


def simulate(M, seed):
    """M risk-neutral GBM paths of weekly prices; return (prices, 10-week averages)."""
    g = np.random.default_rng(seed)
    z = g.standard_normal((M, NW + 1))
    dlogS = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    dlogS[:, 0] = 0.0                  # week 0: no increment, so S[:, 0] = S0 exactly
    S = S0 * np.exp(np.cumsum(dlogS, axis=1))
    return S, moving_average(S)


SPECS = ('avg', 'both')            # Spec 1: the average only; Spec 2: the price and the average


def features(S, A, spec):
    """Degree-2 polynomial design matrix: Spec 1 ('avg') [1, A, A^2]; Spec 2 ('both')
    [1, S, A, S^2, A^2, S A] (exercise_region.lower_A relies on this order)."""
    if spec not in SPECS:
        raise ValueError(f"unknown specification {spec!r}: use 'avg' (Spec 1) or 'both' (Spec 2)")
    if spec == 'avg':
        return np.column_stack([np.ones_like(A), A, A**2])
    return np.column_stack([np.ones_like(A), S, A, S**2, A**2, S * A])


def lsm(S, A, spec, capture=None):
    """Longstaff-Schwartz backward induction. Returns (price, coeffs, snapshot)."""
    M  = S.shape[0]
    CF = np.zeros((M, NW + 1))
    CF[:, NW] = np.maximum(K - A[:, NW], 0.0)
    coeff, snap = {}, None
    for n in range(NW - 1, 0, -1):
        CF[:, n] = disc * CF[:, n + 1]                      # default: hold (discount)
        if n >= first_ex:
            itm = np.where(A[:, n] < K)[0]                  # in the money on the average
            if itm.size:
                Phi  = features(S[itm, n], A[itm, n], spec)
                beta = np.linalg.lstsq(Phi, CF[itm, n + 1] * disc, rcond=None)[0]
                exercise = (K - A[itm, n]) > Phi @ beta     # intrinsic beats continuation
                CF[itm[exercise], n] = K - A[itm[exercise], n]
                coeff[n] = beta
                if n == capture:
                    snap = dict(beta=beta, S=S[itm, n], A=A[itm, n])
    return disc * CF[:, 1].mean(), coeff, snap


def evaluate_oos(S, A, spec, coeff):
    """Apply a fixed (in-sample) policy to fresh paths; return (price, 95% CI)."""
    M  = S.shape[0]
    CF = np.zeros((M, NW + 1))
    CF[:, NW] = np.maximum(K - A[:, NW], 0.0)
    for n in range(NW - 1, 0, -1):
        CF[:, n] = disc * CF[:, n + 1]
        if n in coeff:
            itm = np.where(A[:, n] < K)[0]
            exercise = (K - A[itm, n]) > features(S[itm, n], A[itm, n], spec) @ coeff[n]
            CF[itm[exercise], n] = K - A[itm[exercise], n]
    cf0 = disc * CF[:, 1]
    se  = cf0.std() / np.sqrt(M)
    return cf0.mean(), (cf0.mean() - 1.96 * se, cf0.mean() + 1.96 * se)


if __name__ == "__main__":
    S, A   = simulate(100_000, seed=1)
    So, Ao = simulate(10_000, seed=2)
    for spec, name in [('avg', 'Spec 1 (average only)'), ('both', 'Spec 2 (price + average)')]:
        price, coeff, _ = lsm(S, A, spec)
        oos, ci = evaluate_oos(So, Ao, spec, coeff)
        print(f"{name:28s}: in-sample {price:5.2f}   out-of-sample {oos:5.2f}   95% CI [{ci[0]:.2f}, {ci[1]:.2f}]")
