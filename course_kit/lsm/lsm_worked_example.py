"""
lsm_worked_example.py  --  15.456 Numerical DP lecture
======================================================
Reproduce the canonical Longstaff-Schwartz (2001, RFS) 8-path American-put
example and compare with the published regression coefficients.

Put option, strike K = 1.10, 3 exercise dates, rate r = 6% per period
(one-period discount df = e^{-0.06} = 0.94176).  Backward induction with a
quadratic least-squares fit of the continuation value on the in-the-money
paths, exactly as in the paper.  Notation as on the slides: the stock price is
X_t, the payoff H(X_t) = max(K - X_t, 0), the regression target DCF and its
coefficients b.  Prints the tables of the frames
    "Worked example: American put (8 paths)"      stock-price paths
    "Worked example: OLS regression at t=2"       DCF and X, and the fit
    "Worked example: exercise decision at t=2"    exercise vs. continuation
    "Worked example: estimated exercise policy"   stopping rule
The continuation values printed are exact least-squares values; the slide prints
the numbers as published in the paper, which can differ in the fourth decimal.
Pages in Longstaff and Schwartz (2001): stock paths p.116; regression and exercise
decision at t=2 p.117; regression and decision at t=1, and the stopping rule, p.119;
option value 0.1144 p.120.
"""
import numpy as np

K  = 1.10
r  = 0.06
df = np.exp(-r)                       # 0.941765...

# Longstaff-Schwartz (2001, p. 116) -- the eight stock-price paths X_t, t = 0,1,2,3
X = np.array([
    [1.00, 1.09, 1.08, 1.34],
    [1.00, 1.16, 1.26, 1.54],
    [1.00, 1.22, 1.07, 1.03],
    [1.00, 0.93, 0.97, 0.92],
    [1.00, 1.11, 1.56, 1.52],
    [1.00, 0.76, 0.77, 0.90],
    [1.00, 0.92, 0.84, 1.01],
    [1.00, 0.88, 1.22, 1.34],
])
N = len(X)
H = lambda x: np.maximum(K - x, 0.0)          # put payoff H(X_t)

# cash-flow matrix; begin by exercising in-the-money at maturity (t = 3)
CF = np.zeros((N, 4))
CF[:, 3] = H(X[:, 3])

regressions = {}
for t in (2, 1):
    itm   = np.where(H(X[:, t]) > 0)[0]            # regress on in-the-money paths only
    X_itm = X[itm, t]
    # discounted realised future cash flow, brought back to time t
    DCF = np.empty(len(itm))
    for j, i in enumerate(itm):
        fut = np.where(CF[i, t+1:] > 0)[0]
        s   = (fut[0] + t + 1) if len(fut) else t
        DCF[j] = CF[i, s] * df**(s - t) if len(fut) else 0.0
    A = np.vstack([np.ones_like(X_itm), X_itm, X_itm**2]).T
    b = np.linalg.lstsq(A, DCF, rcond=None)[0]
    cont = A @ b                                    # fitted continuation value
    exer = H(X[itm, t])                             # immediate exercise value
    do   = exer > cont
    regressions[t] = (itm, X_itm, DCF, b, exer, cont, do)
    for j, i in enumerate(itm):                     # update cash flows for exercises at t
        if do[j]:
            CF[i, t] = exer[j]
            CF[i, t+1:] = 0.0

# ----- report -----
np.set_printoptions(precision=4, suppress=True)
print("(1) Stock-price paths:")
for i in range(N):
    print(f"  path {i+1}: " + "  ".join(f"{v:.2f}" for v in X[i]))

itm, X_itm, DCF, b, exer, cont, do = regressions[2]
print(f"\n(2) Regression at t=2  (DCF = payoff x {df:.5f}):")
for j, i in enumerate(itm):
    print(f"  path {i+1}:  DCF={DCF[j]:.4f}  X={X_itm[j]:.2f}")
print(f"  fit  E[cont|X] = {b[0]:.3f} + {b[1]:.3f} X + {b[2]:.3f} X^2")
print(f"  published      = -1.070 + 2.983 X - 1.813 X^2")

print("\n(3) Exercise vs. continuation at t=2:")
for j, i in enumerate(itm):
    print(f"  path {i+1}:  exercise={exer[j]:.2f}   continuation={cont[j]:.4f}   -> {'EXERCISE' if do[j] else 'hold'}")

b1 = regressions[1][3]
print(f"\n   t=1 fit = {b1[0]:.3f} + {b1[1]:.3f} X + {b1[2]:.3f} X^2   (published 2.038 - 3.335 X + 1.356 X^2)")
print(f"   t=1 fit, 6 decimals = {b1[0]:.6f} + {b1[1]:.6f} X + {b1[2]:.6f} X^2")
itm1, X1, DCF1, _, exer1, cont1, do1 = regressions[1]
print("\n(3b) Backward step at t=1 (slide 'Worked example: backward step at t=1'):")
for j, i in enumerate(itm1):
    print(f"  path {i+1}:  X={X1[j]:.2f}  DCF={DCF1[j]:.5f}  continuation={cont1[j]:.5f}"
          f"  exercise={exer1[j]:.2f}  -> {'EXERCISE' if do1[j] else 'hold'}")

print("\n(4) Stopping rule (1 = exercise):")
print("  path   t=1  t=2  t=3")
for i in range(N):
    print(f"   {i+1}     " + "    ".join(str(int(CF[i, t] > 0)) for t in (1, 2, 3)))

price = sum(CF[i, t] * df**t for i in range(N) for t in range(1, 4) if CF[i, t] > 0) / N
print(f"\n  option value = {price:.4f}   (LS published 0.1144)")
pv = np.array([sum(CF[i, t] * df**t for t in range(1, 4)) for i in range(N)])   # each path's discounted payoff
print(f"  option value = {pv.mean():.5f}; sample SD across the {N} paths = {pv.std(ddof=1):.5f}")
