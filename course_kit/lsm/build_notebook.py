"""
build_notebook.py  --  15.456 Numerical DP lecture
==================================================
Generator for `american_put_lsmc.ipynb`, the illustrated student notebook for the
Longstaff-Schwartz least-squares Monte Carlo (LSMC) American-put example.

Why a build script (not hand-written JSON):
  * the notebook is a regenerable, diffable artifact -- edit the cells here, rerun
    `python build_notebook.py`, then execute the notebook to repopulate outputs;
  * the student deliverable is the executed `american_put_lsmc.ipynb`.  This script
    refuses to write that file: it writes `american_put_lsmc_built.ipynb` (or --out), and
    stops if --out names the shipped notebook by any path (compared after resolving the
    path, ignoring case on Windows).  It writes only the file named by --out; it is a
    maintainer tool and does not use the kit's output folders.

The notebook has two clearly-labelled modes:
  REPRODUCE -- params/seeds/snapshot locked to the deck; an assertion cell checks that the
               in-notebook engine matches the kit module lsm_american_put.py to within 1e-9
               (absolute; the checks use rtol=0).
  SANDBOX   -- free parameters and a pluggable basis registry, with the design-matrix
               condition number and in-the-money path count surfaced so changing the
               basis *teaches* the conditioning lesson instead of failing silently.

Run:  python build_notebook.py                     # writes american_put_lsmc_built.ipynb
Then: jupyter nbconvert --to notebook --execute american_put_lsmc_built.ipynb --output american_put_lsmc_built_run.ipynb
(Staff refresh of the shipped notebook: execute the built file with --output american_put_lsmc.ipynb.)
Notation as in the deck: N paths, exercise dates t = 1..T, regression target DCF,
coefficients b, payoff H.
"""
import argparse
import os
from pathlib import Path
import nbformat as nbf

SHIPPED = Path(__file__).resolve().parent / "american_put_lsmc.ipynb"
_ap = argparse.ArgumentParser(description="Build the LSMC student notebook (unexecuted)")
_ap.add_argument("--out", default="american_put_lsmc_built.ipynb")
OUT = _ap.parse_args().out


def _same_file(a, b):
    """True if paths a and b name the same file: equal after resolving (ignoring case on
    Windows), or the same existing file reached another way (a link, say)."""
    a, b = Path(a).resolve(), Path(b).resolve()
    if os.path.normcase(str(a)) == os.path.normcase(str(b)):
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


if _same_file(OUT, SHIPPED):
    raise SystemExit(f"refusing to overwrite the shipped executed notebook {SHIPPED.name}; "
                     "build to another name, then execute it with nbconvert --output")

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ============================================================ 1. title / intro
md(r"""
# Pricing an American put by Least-Squares Monte Carlo (LSMC)

**15.456 — Numerical Dynamic Programming.** Companion notebook to the lecture's
Longstaff–Schwartz (2001) American-put example.

Least-squares Monte Carlo prices an early-exercise option by **backward induction on
simulated paths**: at each exercise date we estimate the *continuation value*
$\mathbb{E}_t[\,\text{discounted future cash flow}\,]$ by an **OLS regression** of the
realised discounted future cash flow on a handful of basis functions of the state, then
exercise wherever the immediate payoff beats that fitted continuation.

This notebook is in **two modes**:

* **REPRODUCE**: parameters, seeds and the figure snapshot are fixed at the deck's values.
  The worked-example tables print exact least-squares values; the deck prints the
  numbers as printed in Longstaff and Schwartz (2001), which differ in the fourth decimal
  (the exercise decisions are the same). An **assertion cell** checks that the
  in-notebook engine reproduces the kit module (`lsm_american_put.py`) to within 1e-9.
* **SANDBOX**: change the model parameters and the **number and functional form of the
  basis functions**, and see what happens. These cells use a smaller default number of
  paths so re-runs are fast. A sandbox run is your own run, not the exhibit.

> Keep the two straight: if you want the deck's numbers, run the REPRODUCE cells unchanged.
""")

# ============================================================ 2. imports / params / basis
md(r"""
## 1 · Setup: parameters, payoff, and the basis registry

The canonical American put (matching the deck): $S_0=100$, $K=90$, $r=6\%$,
$\sigma=40\%$, maturity one year, $T=12$ monthly exercise dates, $N$ simulated paths. The
state is the stock price $X_t=S_t$, a geometric Brownian motion under the risk-neutral measure.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- canonical parameters (REPRODUCE mode; matches the deck) ---
CANON = dict(S0=100.0, K=90.0, r=0.06, sigma=0.40, maturity=1.0, T=12, N=200_000)

H = lambda S, K: np.maximum(K - S, 0.0)        # put payoff (intrinsic value), max(K - S, 0)


# --- basis registry: name -> f(S, K, degree) returning the OLS design matrix ---
# Each column is a basis function of the price (of x = S/K, except in the two *_raw families).
# Column 0 is the constant 1, except in laguerre_weighted_raw, whose column 0 is the weight
# exp(-S/2).  monomial_norm, laguerre, hermite and chebyshev at the same degree span the same
# functions (all polynomials of that degree in S): they give the same fit and differ only in
# conditioning.  The two *_raw families are badly conditioned or badly scaled on purpose.
def _monomial_norm(S, K, degree):
    '''Normalised monomials {1, x, x^2, ...}, x = S/K  (the deck's choice).'''
    x = S / K
    return np.column_stack([x**k for k in range(degree + 1)])

def _monomial_raw(S, K, degree):
    '''RAW monomials {1, S, S^2, ...} -- deliberately ill-conditioned at S~90.'''
    return np.column_stack([S**k for k in range(degree + 1)])

def _laguerre(S, K, degree):
    '''Laguerre polynomials on x = S/K (numpy lagvander).'''
    return np.polynomial.laguerre.lagvander(S / K, degree)

def _laguerre_weighted_raw(S, K, degree):
    '''Original LS weighted Laguerre e^{-X/2} L_k(X) on RAW prices X -- badly scaled: the
    weight shrinks by many orders of magnitude across the in-the-money prices.'''
    V = np.polynomial.laguerre.lagvander(S, degree)
    return np.exp(-S / 2.0)[:, None] * V

def _hermite(S, K, degree):
    '''Probabilists Hermite polynomials on x = S/K (numpy hermevander).'''
    return np.polynomial.hermite_e.hermevander(S / K, degree)

def _chebyshev(S, K, degree):
    '''Chebyshev polynomials on x = S/K, recentred to ~[-1, 1] (x about the strike).'''
    return np.polynomial.chebyshev.chebvander(S / K - 1.0, degree)

BASIS_REGISTRY = {
    "monomial_norm":         _monomial_norm,          # deck default
    "monomial_raw":          _monomial_raw,            # badly conditioned on raw prices
    "laguerre":              _laguerre,
    "laguerre_weighted_raw": _laguerre_weighted_raw,   # badly scaled, and different functions
    "hermite":               _hermite,
    "chebyshev":             _chebyshev,
}

def make_basis(name, degree):
    '''Freeze a registry entry at a given polynomial degree: returns f(S, K).'''
    f = BASIS_REGISTRY[name]
    return lambda S, K: f(S, K, degree)

# the deck uses normalised monomials up to cubic, i.e. {1, x, x^2, x^3}
CUBIC_NORM = make_basis("monomial_norm", 3)
""")

# ============================================================ 3. the engine
md(r"""
## 2 · The LSMC engine

Two pieces: simulate GBM paths, then roll backward over the exercise dates, regressing the
discounted realised future cash flow on the basis **over the in-the-money paths only**
(Longstaff–Schwartz: out-of-the-money, early exercise is never optimal, so there is nothing
to fit there). At each date we exercise where the intrinsic value beats the fitted
continuation; otherwise we carry the discounted future cash flow back one more step.

The engine takes a **params dict** and a **basis function**, so the SANDBOX cells can swap
either. It also returns per-date **diagnostics** — the in-the-money count and the design-
matrix condition number — which the basis experiments below rely on.
""")

code(r"""
def check_params(params):
    '''Stop with a clear message on settings the engine cannot use.'''
    if int(params["N"]) != params["N"] or params["N"] < 1:
        raise ValueError(f"N (number of paths) must be a positive integer, got {params['N']}")
    if int(params["T"]) != params["T"] or params["T"] < 1:
        raise ValueError(f"T (number of exercise dates, the last one at maturity) must be an "
                         f"integer of at least 1, got {params['T']}")
    if params["sigma"] < 0 or params["maturity"] <= 0:
        raise ValueError("sigma must be >= 0 and maturity > 0")


def simulate_gbm(params, seed):
    '''Simulate (T+1, N) risk-neutral GBM price paths; row 0 is S0.'''
    check_params(params)
    g = np.random.default_rng(seed)
    T, N = params["T"], params["N"]
    dt = params["maturity"] / T
    Z = g.standard_normal((T, N))
    incr = (params["r"] - 0.5 * params["sigma"]**2) * dt + params["sigma"] * np.sqrt(dt) * Z
    return params["S0"] * np.exp(np.vstack([np.zeros(N), np.cumsum(incr, axis=0)]))


def lsm_price(params, basis_fn, seed=0, capture_step=None, min_itm=None):
    '''Longstaff-Schwartz price of the Bermudan/American put.

    params     : dict with S0, K, r, sigma, maturity (years), T (exercise dates), N (paths)
    basis_fn   : f(S, K) -> design matrix (e.g. make_basis('monomial_norm', 3))
    seed       : RNG seed (explicit -- nothing uses a global unseeded RNG)
    capture_step : if set, store the regression snapshot at that date (for the figures)
    min_itm    : min in-the-money paths to run a regression (default = #basis columns)

    Returns dict(price, snap, diag, policy).  diag is a list of (date, n_itm, cond_number);
    policy maps each exercise date -> fitted regression coefficients (the fitted policy).
    Note: `price` is the IN-SAMPLE estimate (policy fit and applied on the same paths), so it
    carries a look-ahead component -- see lsm_price_oos for the out-of-sample valuation.
    '''
    check_params(params)
    K, T = params["K"], params["T"]
    dt = params["maturity"] / T
    disc = np.exp(-params["r"] * dt)              # one-step discount factor

    S = simulate_gbm(params, seed)
    cash = H(S[-1], K)                             # cash flow if held to maturity (t = T)
    snap, diag, policy = None, [], {}
    for t in range(T - 1, 0, -1):                  # step back over dates T-1 .. 1
        cash *= disc                               # discount future cash flow to date t
        idx = np.where(H(S[t], K) > 0)[0]          # in-the-money paths only
        A = basis_fn(S[t, idx], K)
        need = A.shape[1] if min_itm is None else min_itm
        if idx.size >= need:
            b = np.linalg.lstsq(A, cash[idx], rcond=None)[0]
            cont = A @ b                           # fitted continuation value
            exer = H(S[t, idx], K)                 # immediate exercise value
            do = exer > cont                       # exercise where intrinsic beats continuation
            diag.append((t, int(idx.size), float(np.linalg.cond(A))))
            policy[t] = b                          # store the fitted policy at this date
            if t == capture_step:                  # snapshot BEFORE overwriting cash
                snap = dict(S=S[t, idx].copy(), DCF=cash[idx].copy(),
                            cont=cont, exer=exer, do=do, b=b)
            cash[idx[do]] = exer[do]
    price = disc * cash.mean()                     # discount the final step to t = 0
    return dict(price=price, snap=snap, diag=diag, policy=policy)


def lsm_price_oos(params, basis_fn, seed_fit=999, seed_eval=12345):
    '''OUT-OF-SAMPLE LSM price: fit the exercise policy on one set of paths
    (seed_fit), then apply that FIXED policy to fresh, independent paths (seed_eval).
    Removes the in-sample look-ahead bias. A fixed policy is worth no more than the optimal
    one, so in expectation this estimate lies below the Bermudan value, hence below the
    American price, up to Monte Carlo error.'''
    check_params(params)
    K, T = params["K"], params["T"]
    dt = params["maturity"] / T
    disc = np.exp(-params["r"] * dt)
    policy = lsm_price(params, basis_fn, seed=seed_fit)["policy"]   # fitted on training paths

    S = simulate_gbm(params, seed_eval)            # fresh evaluation paths
    N = params["N"]
    alive = np.ones(N, dtype=bool)                 # paths not yet exercised
    cf = np.zeros(N)                               # discounted-to-0 cash flow per path
    for t in range(1, T):                          # apply the policy forward in time
        b = policy.get(t)
        if b is None:
            continue
        idx = np.where((H(S[t], K) > 0) & alive)[0]
        if idx.size:
            cont = basis_fn(S[t, idx], K) @ b
            do = H(S[t, idx], K) > cont            # exercise the first time intrinsic beats cont
            ex = idx[do]
            cf[ex] = H(S[t, ex], K) * disc**t
            alive[ex] = False
    rem = np.where(alive)[0]                        # survivors exercise (if ITM) at maturity
    cf[rem] = H(S[T, rem], K) * disc**T
    return cf.mean()


def american_put_crr(params, steps=3000):
    '''Independent binomial (Cox-Ross-Rubinstein) American-put price for cross-checking.
    With sigma = 0 there is no tree (u = d): the price path is deterministic, and the value is
    the best discounted exercise value over the step dates.'''
    S0, K, r, sigma, maturity = (params[k] for k in ("S0", "K", "r", "sigma", "maturity"))
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if sigma == 0:
        t = np.linspace(0.0, maturity, steps + 1)
        return float(np.max(np.exp(-r * t) * np.maximum(K - S0 * np.exp(r * t), 0.0)))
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
""")

# ============================================================ 4. worked 8-path example
md(r"""
## 3 · REPRODUCE: the worked 8-path example

The canonical Longstaff–Schwartz (2001, *RFS*) toy instance: strike $K=1.10$, three
exercise dates, rate $6\%$ per period (discount $e^{-0.06}=0.94176$), eight hand-picked
stock-price paths. A **quadratic** continuation fit on the in-the-money paths reproduces
their Tables 1–4 and the option value **0.1144**.
""")

code(r"""
K_w, r_w = 1.10, 0.06
df = np.exp(-r_w)                                  # one-period discount, 0.94176...

# Longstaff-Schwartz (2001, p. 116) -- the eight stock-price paths X_t, t = 0,1,2,3
X_w = np.array([
    [1.00, 1.09, 1.08, 1.34],
    [1.00, 1.16, 1.26, 1.54],
    [1.00, 1.22, 1.07, 1.03],
    [1.00, 0.93, 0.97, 0.92],
    [1.00, 1.11, 1.56, 1.52],
    [1.00, 0.76, 0.77, 0.90],
    [1.00, 0.92, 0.84, 1.01],
    [1.00, 0.88, 1.22, 1.34],
])
n_paths = len(X_w)
H_w = lambda x: np.maximum(K_w - x, 0.0)           # put payoff H(X_t)

CF = np.zeros((n_paths, 4))
CF[:, 3] = H_w(X_w[:, 3])                           # exercise in-the-money at maturity

regs = {}
for t in (2, 1):                                   # backward induction, quadratic fit
    itm = np.where(H_w(X_w[:, t]) > 0)[0]
    X_itm = X_w[itm, t]
    DCF = np.empty(len(itm))                        # discounted realised future cash flow
    for j, i in enumerate(itm):
        fut = np.where(CF[i, t + 1:] > 0)[0]
        s = (fut[0] + t + 1) if len(fut) else t
        DCF[j] = CF[i, s] * df**(s - t) if len(fut) else 0.0
    A = np.vstack([np.ones_like(X_itm), X_itm, X_itm**2]).T
    b = np.linalg.lstsq(A, DCF, rcond=None)[0]
    cont = A @ b
    exer = H_w(X_w[itm, t])
    do = exer > cont
    regs[t] = dict(itm=itm, X=X_itm, DCF=DCF, b=b, exer=exer, cont=cont, do=do)
    for j, i in enumerate(itm):                     # record exercises at t
        if do[j]:
            CF[i, t] = exer[j]; CF[i, t + 1:] = 0.0

option_value = sum(CF[i, t] * df**t
                   for i in range(n_paths) for t in (1, 2, 3) if CF[i, t] > 0) / n_paths
print(f"option value = {option_value:.4f}   (Longstaff-Schwartz published 0.1144)")
""")

md(r"""
**Table 1 — the eight simulated stock-price paths.**
""")
code(r"""
pd.DataFrame(X_w, columns=["t=0", "t=1", "t=2", "t=3"],
             index=[f"path {i+1}" for i in range(n_paths)])
""")

md(r"""
**Table 2 — OLS regression at $t=2$** (in-the-money paths only). Fitted continuation
$\mathbb{E}[\text{DCF}\,|\,X] = b_0 + b_1 X + b_2 X^2$; the deck reports
$-1.070 + 2.983\,X - 1.813\,X^2$. Paths 2, 5, 8 are out-of-the-money ($X>K=1.1$) and excluded.
""")
code(r"""
r2 = regs[2]
tbl2 = pd.DataFrame({"DCF": np.round(r2["DCF"], 4), "X": r2["X"]},
                    index=[f"path {i+1}" for i in r2["itm"]])
b = r2["b"]
print(f"fitted:    E[cont|X] = {b[0]:.3f} + {b[1]:.3f} X + {b[2]:.4f} X^2")
print(f"published: E[cont|X] = -1.070 + 2.983 X - 1.813 X^2"
      f"   (exact OLS b2 = {b[2]:.4f}, i.e. -1.814 to 3 dp; the deck prints the published -1.813)")
tbl2
""")

md(r"""
**Table 3 — exercise decision at $t=2$.** Exercise (in **bold** in the deck) where the
immediate payoff exceeds the fitted continuation. The continuation values here use the
exact least-squares fit; the deck prints (0.0369, 0.0461, 0.1176, 0.1520, 0.1565), as printed
in Longstaff and Schwartz (2001), so the fourth decimal can differ.
""")
code(r"""
tbl3 = pd.DataFrame({
    "Exercise":     np.round(r2["exer"], 2),
    "Continuation": np.round(r2["cont"], 4),
    "Decision":     ["EXERCISE" if d else "hold" for d in r2["do"]],
}, index=[f"path {i+1}" for i in r2["itm"]])
tbl3
""")

md(r"""
**Table 4 — the optimal stopping rule** (1 = exercise, one stop per path). Recursing back
to $t=1$ gives the full policy; the $t=1$ fit is $2.038 - 3.335\,X + 1.356\,X^2$.
""")
code(r"""
b1 = regs[1]["b"]
print(f"t=1 fit = {b1[0]:.3f} + {b1[1]:.3f} X + {b1[2]:.3f} X^2"
      f"   (published 2.038 - 3.335 X + 1.356 X^2)")
stop = (CF[:, 1:] > 0).astype(int)
pd.DataFrame(stop, columns=["t=1", "t=2", "t=3"],
             index=[f"path {i+1}" for i in range(n_paths)])
""")

# ============================================================ 5. at-scale price
md(r"""
## 4 · REPRODUCE: the at-scale price

The same algorithm on the deck's American put ($S_0=100$, $K=90$, $r=6\%$, $\sigma=40\%$,
maturity one year, $T=12$ dates), normalised-monomial cubic basis $\{1,x,x^2,x^3\}$ with
$x=S/K$, **seed 1**, $N=200{,}000$ paths. The price is in-sample. Cross-checked against an independent binomial (CRR) American price.
A Bermudan (finitely many exercise dates) is worth **no more** than the fully American option.
""")
code(r"""
res = lsm_price(CANON, CUBIC_NORM, seed=1)
crr = american_put_crr(CANON, steps=3000)
print(f"LSM  (Bermudan, {CANON['T']} dates) price = {res['price']:.4f}")
print(f"CRR  (American, continuous)         price = {crr:.4f}")
print(f"Bermudan <= American:  {res['price']:.4f} <= {crr:.4f}  ->  {res['price'] <= crr + 1e-9}")
""")

# ============================================================ 6. figures
md(r"""
## 5 · REPRODUCE: the two LSM figures

Both use the snapshot at date $t=9$ (a clean, balanced exercise threshold), **seed 7**,
$N=4{,}000$ paths — exactly as the deck's `figLSM_regress` / `figLSM_exercise`. The boundary
$S^\star$ is in-sample: the largest exercised price on the same paths the regression was fitted on.
""")
code(r"""
snap = lsm_price({**CANON, "N": 4000}, CUBIC_NORM, seed=7, capture_step=9)["snap"]
S_snap, DCF_snap, do_snap, b_snap = snap["S"], snap["DCF"], snap["do"], snap["b"]
Sstar = float(S_snap[do_snap].max())               # exercise if S < S* (in-sample threshold)

Sg   = np.linspace(50, 90, 400)
fit  = CUBIC_NORM(Sg, CANON["K"]) @ b_snap         # fitted continuation curve
intr = np.maximum(CANON["K"] - Sg, 0.0)            # intrinsic (early-exercise) value
print(f"snapshot t=9, seed=7, N=4000:  in-the-money paths = {S_snap.size},  in-sample S* = {Sstar:.2f}")
""")

md(r"""
**Figure — the regression step.** The discounted-payoff cloud at one exercise date, the
fitted continuation curve, and the intrinsic value $K-S$.
""")
code(r"""
k = max(1, len(S_snap) // 400)                     # thin the scatter for legibility
fig, ax = plt.subplots(figsize=(7.2, 4.7))
ax.plot(S_snap[::k], DCF_snap[::k], ".", ms=2.5, color="0.35", alpha=0.6, label="simulated paths")
ax.plot(Sg, fit,  color="C0", lw=2.0, label="fitted continuation")
ax.plot(Sg, intr, "k--", lw=1.3, label="intrinsic $K-S$")
ax.set(xlim=(50, 90), ylim=(0, 40),
       xlabel="Stock price $S$ (at exercise date)", ylabel="Discounted payoff")
ax.legend(loc="upper right", frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
""")

md(r"""
**Figure — the exercise decision.** Continuation vs. intrinsic, with the exercise region
$S<S^\star$ shaded and the in-sample boundary $S^\star$ marked.
""")
code(r"""
fig, ax = plt.subplots(figsize=(7.2, 4.7))
ax.axvspan(50, Sstar, color="C0", alpha=0.12)
ax.axvline(Sstar, color="C0", ls=":", lw=1.2)
ax.annotate(rf"$S^\star\approx{Sstar:.0f}$", xy=(Sstar, 30), xytext=(Sstar - 1, 30),
            ha="right", fontsize=9, color="C0")
ax.text((50 + Sstar) / 2, 4, "exercise", ha="center", fontsize=9, color="C0")
ax.text(83, 17, "hold", ha="center", fontsize=9, color="0.4")
ax.plot(Sg, fit,  color="C0", lw=2.0, label="continuation")
ax.plot(Sg, intr, "k--", lw=1.3, label="intrinsic $K-S$")
ax.set(xlim=(50, 90), ylim=(0, 40),
       xlabel="Stock price $S$ (at exercise date)", ylabel="Value")
ax.legend(loc="upper right", frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
""")

# ============================================================ 7. assertion cell
md(r"""
## 6 · Equivalence check: the notebook's engine matches the kit

The in-notebook engine above reproduces the kit module `lsm_american_put.py` to within
$10^{-9}$ — both the price (seed 1, 200k paths) and the figure snapshot (seed 7, $t=9$,
4k paths: regression coefficients and the boundary $S^\star$).
If this cell raises, an exhibit has drifted.
""")
code(r"""
import lsm_american_put as kit   # the kit module, same folder

# 1) price equivalence (canonical params, seed=1, N=200k)
p_kit, _ = kit.lsm_price(N=CANON["N"], seed=1)
assert np.isclose(res["price"], p_kit, rtol=0, atol=1e-9), (res["price"], p_kit)

# 2) figure-snapshot equivalence (seed=7, t=9, N=4000): coefficients and boundary
_, snap_kit = kit.lsm_price(N=4000, capture_step=9, seed=7)
assert np.allclose(b_snap, snap_kit["b"], rtol=0, atol=1e-9)
assert np.isclose(Sstar, float(snap_kit["S"][snap_kit["do"]].max()), rtol=0, atol=1e-9)

# 3) independent sanity: LSM Bermudan close to CRR American
assert abs(p_kit - crr) < 0.15

print("All equivalence checks passed:")
print(f"  price        notebook {res['price']:.6f}  ==  kit {p_kit:.6f}")
print(f"  snapshot S*  notebook {Sstar:.4f}      ==  kit {float(snap_kit['S'][snap_kit['do']].max()):.4f}")
print(f"  |LSM - CRR|  {abs(p_kit - crr):.4f}  < 0.15")
""")

# ============================================================ 8. sandbox: parameters
md(r"""
## 7 · SANDBOX: experiment with the model parameters

Everything below is yours to change; these are not the deck's exhibits. Edit `SAND`
and re-run. The default uses fewer paths (20k) so runs are quick; bump `N` for tighter
estimates. Try: deeper in/out of the money ($S_0$ vs $K$), higher $\sigma$, more exercise
dates `T` (the Bermudan price tends to rise toward the American price), a different rate $r$.
""")
code(r"""
SAND = dict(S0=100.0, K=90.0, r=0.06, sigma=0.40, maturity=1.0, T=12, N=20_000)   # <-- edit me

res_s = lsm_price(SAND, CUBIC_NORM, seed=1)
crr_s = american_put_crr(SAND, steps=2000)
print(f"LSM (Bermudan, T={SAND['T']}) = {res_s['price']:.4f}    CRR (American) = {crr_s:.4f}")
""")

md(r"""
**In-sample vs. out-of-sample — and how the Bermudan approaches the American.** There are
*two* prices an LSM run can report:

* **In-sample** — fit the exercise policy and evaluate the cash flows on the *same* paths.
  The exercise decision then "peeks" at the regression fit of those very paths, which pushes
  the estimate up (a look-ahead / foresight bias); the limited basis pushes the other way,
  so the in-sample price is not guaranteed to be above the true Bermudan value. At small $N$
  it can even come out *above* the American value, which no Bermudan price can be; Monte
  Carlo noise contributes to that too. (At the REPRODUCE $N=200{,}000$ it is below the
  American value. That alone does not measure the look-ahead bias: the 12-date Bermudan
  value is itself a little below the American.)
* **Out-of-sample** — fit the policy on one set of paths, then apply that *fixed* policy to
  fresh, independent paths (`lsm_price_oos`). This **out-of-sample** valuation removes the
  look-ahead bias, and in expectation it lies below the Bermudan value, so up to Monte Carlo
  error it respects Bermudan $\le$ American. It is the same out-of-sample method the
  lecture uses for the path-dependent (Asian) example.

The plot shows both. With these settings the out-of-sample curve **tends to rise
with $T$ toward the American value from below**, and the in-sample curve lies above it and can
overshoot the dashed line. Neither pattern is guaranteed when you change the settings: the
exact Bermudan value rises with $T$ only when the sets of exercise dates are nested (3 and 4
dates are not), policies fitted separately at each $T$ need not be ordered, and every point
carries Monte Carlo error. This cell sets its own path count, $N=40{,}000$ at every $T$, in
place of `SAND["N"]`.
""")
code(r"""
Ts = [1, 2, 3, 4, 6, 12, 24, 52]       # N = 40,000 below overrides SAND["N"] in this cell
ins = [lsm_price({**SAND, "T": T_, "N": 40_000}, CUBIC_NORM, seed=1)["price"]      for T_ in Ts]
oos = [lsm_price_oos({**SAND, "T": T_, "N": 40_000}, CUBIC_NORM, 999, 12345)        for T_ in Ts]
crr_ref = american_put_crr(SAND, steps=3000)

fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.plot(Ts, ins, "o-",  color="0.6",  label="LSM in-sample (look-ahead bias)")
ax.plot(Ts, oos, "o-",  color="C0",   label="LSM out-of-sample (honest)")
ax.axhline(crr_ref, color="k", ls="--", lw=1.2, label="CRR American")
ax.set(xlabel="number of exercise dates $T$", ylabel="put price",
       title="Bermudan $\\to$ American as exercise dates increase")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
print(f"out-of-sample respects Bermudan <= American at every T:  "
      f"{all(o <= crr_ref + 1e-9 for o in oos)}")
""")

# ============================================================ 9. sandbox: basis
md(r"""
## 8 · SANDBOX: change the number and functional form of the basis

Pick a `family` from `BASIS_REGISTRY` and a polynomial `degree`. We price the option **and
report the in-the-money path count and the design-matrix condition number** at one date —
because the choice of basis is a *numerical* decision, not just a modelling one. The date is
three quarters of the way to maturity, `t = 3*T//4` (date 9 when `T = 12`); with `T = 1`
there is no exercise date before maturity, so there is nothing to show.

**Why this matters (the conditioning lesson).** The deck normalises the price to $x=S/K$ on
purpose. With **raw** prices $S\sim 90$, a high-degree monomial design matrix is
catastrophically ill-conditioned (columns $S, S^2, S^3$ span orders of magnitude). The
original Longstaff–Schwartz weighted-Laguerre basis $e^{-S/2}L_k(S)$, applied to raw prices,
does not underflow at these prices, but its weight $e^{-S/2}$ shrinks by many orders of
magnitude across the in-the-money prices: the columns are badly scaled, and they span
different functions from a cubic in $S$, which fit the continuation value poorly. `lstsq`
returns an answer either way, without a warning. Watch the condition number below: a
well-chosen basis keeps it near $10^3$, while a badly conditioned raw basis blows it up by
many orders of magnitude (here $\sim 10^{9}$, and it grows further with degree).
""")
code(r"""
family = "monomial_norm"   # <-- try: monomial_raw, laguerre, hermite, chebyshev, laguerre_weighted_raw
degree = 3                 # <-- number of basis functions = degree + 1

t_diag = 3 * SAND["T"] // 4          # diagnostic date: 9 when T = 12; must be 1..T-1
basis = make_basis(family, degree)
out = lsm_price(SAND, basis, seed=1, capture_step=t_diag)
print(f"basis = {family}, degree {degree}  ({degree+1} functions)")
print(f"price = {out['price']:.4f}")
if not 1 <= t_diag <= SAND["T"] - 1:
    print(f"T = {SAND['T']}: no exercise date before maturity, so no regression to diagnose")
else:
    d = next(((k, c) for (t, k, c) in out["diag"] if t == t_diag), None)
    if d is None:          # no regression at that date: too few in-the-money paths
        S_t = simulate_gbm(SAND, 1)[t_diag]
        print(f"at date {t_diag}:  {int((H(S_t, SAND['K']) > 0).sum())} in-the-money paths, fewer than the "
              f"{degree + 1} basis functions, so no regression was run")
    else:
        print(f"at date {t_diag}:  in-the-money paths = {d[0]},  design-matrix cond = {d[1]:.3e}")
""")

md(r"""
**Compare bases head-to-head.** Price and worst-date condition number for several
families at the `degree` chosen above, and the rank of the design matrix at the diagnostic date
(full rank = `degree + 1`). (Prices are *in-sample* at the SANDBOX $N$ — the comparison here is
about conditioning, not the absolute level.) The four normalised families span the same
functions (all polynomials of that degree in $S$), so they agree because they fit the same
thing; their agreement shows conditioning, not robustness to a different approximation
space. The two raw bases (`monomial_raw`, `laguerre_weighted_raw`) blow the condition number
up by many orders of magnitude, and `laguerre_weighted_raw`'s price collapses although its
design matrix keeps full rank: the trouble is scaling and the different functions, not a lost
column.
""")
code(r"""
rows = []
for name in ["monomial_norm", "laguerre", "hermite", "chebyshev",
             "monomial_raw", "laguerre_weighted_raw"]:
    o = lsm_price(SAND, make_basis(name, degree), seed=1)
    worst_cond = max((c for (_, _, c) in o["diag"]), default=float("nan"))
    if 1 <= t_diag <= SAND["T"] - 1:
        S_t = simulate_gbm(SAND, 1)[t_diag]; S_t = S_t[H(S_t, SAND["K"]) > 0]   # in the money then
        rank_t = int(np.linalg.matrix_rank(make_basis(name, degree)(S_t, SAND["K"]))) if S_t.size else 0
    else:
        rank_t = "n/a"                                # no date before maturity
    rows.append((name, round(o["price"], 4), f"{worst_cond:.2e}", rank_t))
rank_col = f"rank at date {t_diag}" if 1 <= t_diag <= SAND["T"] - 1 else "rank (no date before maturity)"
pd.DataFrame(rows, columns=["basis family", "price", "worst-date cond. number",
                            rank_col]).set_index("basis family")
""")

md(r"""
**Summary.**

* On a well-scaled basis (`monomial_norm`, `laguerre`, `hermite`, `chebyshev`) the price is
  the same and the condition number stays modest. These four span the same functions, so this
  shows that good scaling keeps the numerics stable; it does not show robustness to a different
  approximation space.
* `monomial_raw` and `laguerre_weighted_raw` are the cautionary cases. `laguerre_weighted_raw`
  is badly scaled on raw prices and its price collapses. `monomial_raw` has a condition number near $10^9$;
  at degree 3 `lstsq` still recovers the same price, but there is little room left: raise
  `degree` in the cell above and watch the condition number and the price. This is why the
  lecture normalises to $x=S/K$. Normalise your regressors, and check the condition number.
* Increasing `degree` adds flexibility but eventually re-introduces ill-conditioning even on
  normalised regressors — there is a sweet spot, not "more is better."

---
**Where the code is.** Canonical engine: `lsm_american_put.py`; worked example:
`lsm_worked_example.py`. The deck's TikZ figures are drawn by a staff script that is not
part of this kit; section 5 above draws the same data. This notebook is generated by
`build_notebook.py` in this folder (which writes a new file and refuses to overwrite this one).
""")

# ============================================================ assemble
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}  ({len(cells)} cells)")
