"""
lsm_american_put.py  --  15.456 Numerical DP lecture
=====================================================
Longstaff-Schwartz (least-squares Monte Carlo) pricing of a Bermudan put, and the
data behind the frames "Illustration: the regression step" and "Illustration: the
exercise decision".

Put (frame "American put at scale (strike 90)"): S0 = 100, K = 90, r = 6%,
sigma = 40%, maturity 1 year, exercise at the end of each of T = 12 months.
Notation as on the frames "Main idea, p.2-3": N paths, exercise dates t = 1..T,
discounted cash flow DCF, coefficients b_k, payoff H.

Continuation value is estimated by OLS of the discounted realised future cash
flow on normalised polynomials  {1, x, x^2, x^3},  x = S/K, as on the slide.
Normalising by the strike keeps the cubic well scaled.  Raw powers of S ~ 90-100
are badly conditioned.  The weighted Laguerre functions e^{-S/2} L_k(S) of the
original paper (Longstaff and Schwartz 2001, p. 122, eqs. 2-5), applied to raw prices, do not underflow here, but their weight
shrinks by many orders of magnitude across the in-the-money prices, so the basis
is badly scaled and fits the continuation value poorly.  Dates with fewer than 4
in-the-money paths are skipped.

The price is IN-SAMPLE: the exercise policy is fitted and valued on the same
paths, which biases it slightly up (the notebook adds the out-of-sample version).

Run as a script: prints the price on 200,000 paths (seed 1) and, for reference, a
binomial (CRR, 3,000 steps) price of the American put, which the 12-date price
should sit a little below.
Slide illustration:  lsm_price(N=4000, capture_step=9, seed=7)  returns the
regression snapshot at exercise date 9; its in-sample boundary is
S* = snap["S"][snap["do"]].max() = 69.01.
"""
import numpy as np

# ----------------------------- parameters --------------------------------
S0, K    = 100.0, 90.0
r, sigma = 0.06, 0.40
maturity, T = 1.0, 12                    # maturity (years), number of exercise dates
dt       = maturity / T
disc     = np.exp(-r * dt)               # one-step discount factor

# ----------------------------- basis -------------------------------------
def basis(S):
    """Design matrix of normalised polynomials {1, x, x^2, x^3}, x = S/K."""
    x = S / K
    return np.column_stack([np.ones_like(x), x, x**2, x**3])

H = lambda S: np.maximum(K - S, 0.0)     # put payoff H (intrinsic value)

# ----------------------------- LSM ---------------------------------------
def lsm_price(N, capture_step=None, seed=0):
    """Price the 12-date put with N paths drawn from default_rng(seed). Optionally
    capture the regression data at exercise date `capture_step` (the slides use
    N=4000, capture_step=9, seed=7). Returns (price, snapshot); the price is in-sample.
    Snapshot keys: S (in-the-money prices), DCF (discounted future cash flow),
    cont (fitted continuation), exer (intrinsic value), do (exercise decision),
    b (coefficients on 1, x, x^2, x^3)."""
    g = np.random.default_rng(seed)
    Z = g.standard_normal((T, N))
    incr = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    S = S0 * np.exp(np.vstack([np.zeros(N), np.cumsum(incr, axis=0)]))   # (T+1, N)

    cash = H(S[-1])                            # cash flow if held to maturity (t = T)
    snap = None
    for t in range(T - 1, 0, -1):              # step back over exercise dates T-1 .. 1
        cash *= disc                           # discount the future cash flow to date t
        itm = H(S[t]) > 0                      # regress on in-the-money paths only
        idx = np.where(itm)[0]
        if idx.size >= 4:
            A    = basis(S[t, idx])
            b    = np.linalg.lstsq(A, cash[idx], rcond=None)[0]
            cont = A @ b                       # fitted continuation value
            exer = H(S[t, idx])                # immediate exercise value
            DCF  = cash[idx].copy()            # regression target: discounted future cash flow
            do   = exer > cont                 # exercise where intrinsic beats continuation
            if t == capture_step:              # snapshot for the illustration (pre-overwrite)
                snap = dict(S=S[t, idx].copy(), DCF=DCF, cont=cont, exer=exer, do=do, b=b)
            cash[idx[do]] = exer[do]
    price = disc * cash.mean()                 # discount the final step to t = 0
    return price, snap

# ----------------------------- binomial check ----------------------------
def american_put_crr(steps=2000):
    """Cox-Ross-Rubinstein binomial price of the American put (exercise at any step)."""
    h = maturity / steps
    u = np.exp(sigma * np.sqrt(h)); d = 1 / u
    p = (np.exp(r * h) - d) / (u - d); dfac = np.exp(-r * h)
    j = np.arange(steps + 1)
    V = np.maximum(K - S0 * u**j * d**(steps - j), 0.0)
    for i in range(steps, 0, -1):
        V = dfac * (p * V[1:i + 1] + (1 - p) * V[:i])
        ST = S0 * u**np.arange(i) * d**(i - 1 - np.arange(i))
        V = np.maximum(V, K - ST)
    return V[0]

if __name__ == "__main__":
    price, _ = lsm_price(N=200_000, seed=1)
    crr = american_put_crr(3000)
    print(f"LSM  (Bermudan, {T} dates) price = {price:.4f}   (in-sample, 200,000 paths, seed 1)")
    print(f"CRR  (American, cont.)     price = {crr:.4f}")
    print(f"Bermudan <= American.")
    _, snap = lsm_price(N=4000, capture_step=9, seed=7)
    print(f"Illustration (date 9, 4,000 paths, seed 7): in-sample boundary "
          f"S* = {float(snap['S'][snap['do']].max()):.2f}")
