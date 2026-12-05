"""
solve_margin_dp.py  --  15.456 Numerical DP lecture
====================================================
Solve the margin-constrained statistical-arbitrage portfolio problem by
backward induction on a discretised state grid, and save the value function,
the optimal policy and the data plotted on the slides.

MODEL
-----
A mean-reverting price spread X_t follows an AR(1):

    X_{t+1} = a * X_t + sigma * eps_{t+1},     eps ~ N(0,1),   0 < a < 1.

A trader holds theta_t units of the spread; wealth evolves as

    W_{t+1} = W_t + theta_t * (X_{t+1} - X_t).

A margin rule caps leverage:   |theta_t| <= W_t / m.
The trader has CARA utility over terminal wealth and maximises

    E_0[ -exp(-Gamma * W_T) ].

If wealth ever reaches zero the trader is locked out of the market, and the
value function from then on is known in closed form: -exp(-Gamma * W).

NUMERICAL METHOD  (exactly what the slides describe)
----------------------------------------------------
1. Discretise X on a uniform grid of N_X points (spacing Delta_X); build its
   transition matrix p_X(i, i') by *binning* the Gaussian transition density,
   putting the leftover tail mass on the two end points, then normalising each
   row to sum to 1 (frames "Spread grid (1)" and "(2)").
2. Discretise the control as position per unit of wealth, n = theta / W (the
   slide's n-hat grid, frame "Discretizing the control"), on the margin set
   [-1/m, 1/m] with N_n points.
3. Backward induction.  Next-period wealth W_tilde generally falls *between*
   W-grid points, so the continuation value is obtained by **linear
   interpolation of J in W**: the expected value of the randomised move of frame
   "Wealth grid: randomized interpolation" (weight omega).  Wealth above the grid
   is set to the top grid point (frame "Handling the grid boundaries"); wealth at
   or below 0 uses the closed-form lock-out value.

Parameters are those of frame "Numerical example: parameters".

Run (from this folder):
    python solve_margin_dp.py                 # the slide's grids (about 12 min)
    python solve_margin_dp.py --quick         # coarse grids: under a minute, NOT the slide
    python solve_margin_dp.py --N_W 201       # another wealth grid; --months for a shorter horizon
The slides plot the policy at W = 1, so W = 1 must be a node of the wealth grid on [0, 5]:
N_W - 1 must be a multiple of 5 (101, 201, 501, ...).  Holding cash (n = 0) must be a node of the
control grid on [-1/m, 1/m], so N_n must be odd (151, 41, ...); --months must be at least 1.
Other values are rejected before solving.
Outputs in --outdir (default ./output; ./output_quick with --quick):
    valueFunction.npy   J-hat at t=0 (all months left), shape (N_X, N_W), indexed [X, W]
    optimal_n.npy       optimal position per unit of wealth n* = theta*/W,
                        shape (months, N_X, N_W); axis 0 is (months left - 1).
                        At W = 1, theta* = n*.
    figDP1_policy.csv   frame "Results: optimal policy": X and, for 1, 12, 36 and 60
                        months left, theta* at W = 1 (raw, and the 9-point moving
                        average the slide plots)
    figDP3_value.csv    frame "Results: value function": (W, X, J) for W < 2 and every
                        3rd X node, W-major order (the slide's mesh)
    grid.json           grid sizes and spacings, and W_at_slice: the wealth of the plotted slice
    policy_at_months.csv  only when --months is not 1, 12, 36 or 60: X and theta* at W = 1 with
                        --months months left (raw and smoothed); figDP1_policy.csv is unchanged
    solve_margin_dp_run.txt (solve_margin_dp_quick_run.txt with --quick)   the run record, with
                        the grids and the model parameters (Gamma, m, a, sigma, dt, W_max, T)
A run publishes all of its files or none, apart from the rare exceptions the README describes
(a run killed while it moves files, or an earlier file that cannot be put back); see
run_outputs.py, one folder up.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from math import erf, sqrt, exp, ceil

# --------------------------------------------------------------------------
# Parameters (frame "Numerical example: parameters")
# --------------------------------------------------------------------------
Gamma   = 4.0            # CARA absolute risk aversion          (slides: Gamma)
m       = 0.25           # margin factor; max leverage 1/m = 4   (slides: m)
dt      = 1.0 / 12       # time step = one month
a       = exp(-0.5 * dt) # AR(1) persistence of the spread       (slides: a)
sigma   = 0.10 * sqrt(dt)# one-step volatility of the spread
T_years = 5
T       = int(round(T_years / dt))   # number of monthly steps (= 60)

# Grids (the slide's): X spacing sigma/4 over +-4 stationary s.d.; W in [0, 5]
X_SPACING_DIV = 4        # Delta_X target = sigma / X_SPACING_DIV
W_max = 5.0
N_W   = 101              # W spacing 0.05
N_n   = 151              # control grid n-hat(1..N_n)
QUICK = dict(N_W=26, N_n=41, x_div=2)     # coarse grids for experimenting

HORIZONS = [1, 12, 36, 60]   # months left plotted on the slide
SMOOTH_SPAN = 9              # the slide's policy curves are 9-point moving averages


def norm_cdf(z):
    """Standard normal CDF, vectorised over a numpy array."""
    return 0.5 * (1.0 + np.array([erf(v / sqrt(2.0)) for v in np.ravel(z)])).reshape(np.shape(z))


def check_control_grid(N_n):
    """Stop with an explanation unless the control grid contains n = 0 (hold cash).  The grid
    is N_n evenly spaced points on [-1/m, 1/m], so 0 is a node exactly when N_n is odd; with an
    even N_n the solver could not choose the feasible no-position decision and would solve a
    different control problem."""
    if N_n < 3 or N_n % 2 == 0:
        raise ValueError(f"the control grid needs n = 0 (hold cash) as a node: N_n = {N_n} points on "
                         f"[-{1 / m:g}, {1 / m:g}] " + ("do not include 0" if N_n % 2 == 0 else "are too few")
                         + "; choose an odd N_n of at least 3 (the slide uses 151, --quick uses 41)")


def make_grids(N_W=N_W, N_n=N_n, x_div=X_SPACING_DIV):
    """The X grid (odd N_X, so 0 is a node), its transition matrix p_X, the W grid
    and the control grid n_grid."""
    sigma_ss = sqrt(sigma**2 / (1 - a**2))       # stationary std of the spread
    xmax     = 4 * sigma_ss
    dx0      = sigma / x_div                     # target spacing
    N_X      = 2 * int(ceil(xmax / dx0)) + 1     # odd, so 0 is a grid point
    X_grid   = np.linspace(-xmax, xmax, N_X)
    Delta_X  = X_grid[1] - X_grid[0]
    W_grid   = np.linspace(0.0, W_max, N_W)
    n_grid   = np.linspace(-1.0 / m, 1.0 / m, N_n)   # theta/W on the margin set

    # X transition matrix:  bin the Gaussian density, tails on the ends, normalise
    p_X = np.zeros((N_X, N_X))
    for i in range(N_X):
        mu  = a * X_grid[i]
        pdf = np.exp(-0.5 * ((X_grid - mu) / sigma) ** 2) / sqrt(2 * np.pi * sigma**2)
        p   = pdf * Delta_X                                     # interior: density * cell width
        p[0]  = norm_cdf((X_grid[0]  + Delta_X / 2 - mu) / sigma)        # left tail
        p[-1] = 1.0 - norm_cdf((X_grid[-1] - Delta_X / 2 - mu) / sigma)  # right tail
        p_X[i] = p / p.sum()                                    # normalise to a distribution
    return X_grid, p_X, W_grid, n_grid


def solve(N_W=N_W, N_n=N_n, months=T, x_div=X_SPACING_DIV):
    """Backward induction over months_left = 1..months.
    Returns (J at t=0, n_opt (months, N_X, N_W), X_grid, W_grid, n_grid).
    Progress (months done, elapsed time) is printed every 12 months."""
    check_control_grid(N_n)
    if months < 1:
        raise ValueError(f"months must be at least 1 (got {months})")
    X_grid, p_X, W_grid, n_grid = make_grids(N_W, N_n, x_div)
    t0 = time.time()
    N_X = len(X_grid); dW = W_grid[1] - W_grid[0]
    J     = np.tile(-np.exp(-Gamma * W_grid), (N_X, 1))      # terminal: depends on W only
    n_opt = np.zeros((months, N_X, N_W))                      # n*(months_left, X, W), months_left-1 indexed
    xprime = np.broadcast_to(np.arange(N_X), (N_W, N_n, N_X))  # next-X index helper

    for months_left in range(1, months + 1):
        J_next = J
        J      = np.empty_like(J_next)
        for ix in range(N_X):
            x = X_grid[ix]
            p = p_X[ix]                                       # transition over next-X

            # next-period wealth W_tilde for every (current W, control n, next X):
            theta   = W_grid[:, None] * n_grid[None, :]       # actual theta, (N_W, N_n)
            W_tilde = W_grid[:, None, None] + theta[:, :, None] * (X_grid[None, None, :] - x)
            W_tilde = np.minimum(W_tilde, W_max)              # flat extrapolation above grid

            # linear interpolation of J_next in W (weight omega on the upper node):
            idx   = W_tilde / dW
            k     = np.clip(np.floor(idx).astype(int), 0, N_W - 2)
            omega = np.clip(idx - k, 0.0, 1.0)
            Jint  = (1 - omega) * J_next[xprime, k] + omega * J_next[xprime, k + 1]

            # lock-out: wealth at/below zero uses the closed-form value:
            lock = W_tilde <= 0.0
            Jint[lock] = -np.exp(-Gamma * W_tilde[lock])

            # expected continuation value for each (W, n), then maximise over n:
            V    = Jint @ p                                   # (N_W, N_n)
            best = np.argmax(V, axis=1)                       # (N_W,)
            J[ix]                    = V[np.arange(N_W), best]
            n_opt[months_left - 1, ix] = n_grid[best]
        if months_left % 12 == 0 or months_left == months:
            print(f"  ... {months_left} of {months} months solved ({time.time() - t0:.0f} s)", flush=True)
    return J, n_opt, X_grid, W_grid, n_grid


def smooth(y, span=SMOOTH_SPAN):
    """Centred moving average with shrinking windows at the ends (MATLAB 'smooth')."""
    y = np.asarray(y, float); n = len(y); out = y.copy(); h = span // 2
    for i in range(n):
        k = min(i, n - 1 - i, h)
        out[i] = y[i - k:i + k + 1].mean()
    return out


def w1_index(W_grid):
    """Column of the wealth grid at W = 1.  Stop with an explanation if W = 1 is not a node:
    the slides' policy curves are the slice at W = 1, and the nearest node would be a
    different wealth."""
    dW = W_grid[1] - W_grid[0]
    iW1 = int(round(1.0 / dW))
    if iW1 >= len(W_grid) or abs(W_grid[iW1] - 1.0) > 1e-9:
        raise ValueError(f"W = 1 is not a node of the wealth grid (N_W = {len(W_grid)} points on "
                         f"[0, {W_grid[-1]:g}], spacing {dW:g}); the policy is plotted at W = 1, so "
                         f"choose N_W with N_W - 1 a multiple of {W_grid[-1]:g} (101, 201, 501, ...)")
    return iW1


OUTPUTS = ("valueFunction.npy", "optimal_n.npy", "figDP1_policy.csv", "figDP3_value.csv", "grid.json",
           "policy_at_months.csv")


def write_outputs(J, n_opt, X_grid, W_grid, n_grid, run):
    """Write the output files through run.path (run_outputs.OutputRun).  policy_at_months.csv is
    written only when the horizon is not one of the slide's (HORIZONS)."""
    np.save(run.path("valueFunction.npy"), J)     # J at t=0
    np.save(run.path("optimal_n.npy"), n_opt)     # n*(months_left, X, W)
    dW = W_grid[1] - W_grid[0]
    iW1 = w1_index(W_grid)                        # column for W = 1.0
    hz = [h for h in HORIZONS if h <= n_opt.shape[0]]
    with open(run.path("figDP1_policy.csv"), "w", encoding="ascii") as f:
        f.write("X," + ",".join(f"raw_{h},smoothed_{h}" for h in hz) + "\n")
        cols = []
        for h in hz:
            raw = n_opt[h - 1][:, iW1]
            cols += [raw, smooth(raw, SMOOTH_SPAN)]
        for i, x in enumerate(X_grid):
            f.write(repr(float(x)) + "," + ",".join(repr(float(c[i])) for c in cols) + "\n")
    Wi = np.flatnonzero(W_grid < 2.0 - 1e-12)                 # W up to 1.95 (axis caps at 2)
    Xi = np.arange(0, len(X_grid), 3)                         # every 3rd spread node
    with open(run.path("figDP3_value.csv"), "w", encoding="ascii") as f:
        f.write("W,X,J\n")
        for wi in Wi:
            for xi in Xi:
                f.write(f"{float(W_grid[wi])!r},{float(X_grid[xi])!r},{float(J[xi, wi])!r}\n")
    with open(run.path("grid.json"), "w") as f:
        json.dump(dict(N_X=len(X_grid), N_W=len(W_grid), N_n=len(n_grid), months=n_opt.shape[0],
                       Delta_X=float(X_grid[1] - X_grid[0]), dW=float(dW), W_index_of_1=iW1,
                       W_at_slice=float(W_grid[iW1]), horizons=hz), f, indent=1)
    months = n_opt.shape[0]
    if months not in HORIZONS:          # the requested horizon is not on the slide: add its slice
        raw = n_opt[months - 1][:, iW1]
        with open(run.path("policy_at_months.csv"), "w", encoding="ascii") as f:
            f.write(f"X,raw_{months},smoothed_{months}\n")
            for x, r_, s_ in zip(X_grid, raw, smooth(raw, SMOOTH_SPAN)):
                f.write(f"{float(x)!r},{float(r_)!r},{float(s_)!r}\n")
    return iW1, hz


def plot(run, X_grid, n_opt, W_grid, J):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    iW1 = w1_index(W_grid)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for h in [h for h in HORIZONS if h <= n_opt.shape[0]]:
        ax[0].plot(X_grid, smooth(n_opt[h - 1][:, iW1]), label=f"{h} months left")
    lim = 1.25 / m                                  # the margin bound 1/m plus a margin (5 at m = 0.25)
    ax[0].set(xlim=(-0.45, 0.45), ylim=(-lim, lim), xlabel="price spread X", ylabel="theta* at W = 1")
    ax[0].legend(frameon=False)
    Wi = W_grid < 2.0
    c = ax[1].contourf(W_grid[Wi], X_grid, J[:, Wi], levels=20)
    fig.colorbar(c, ax=ax[1]); ax[1].set(xlabel="W", ylabel="X", title="J-hat at t = 0")
    fig.tight_layout(); fig.savefig(run.path("margin_dp.png"), dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Margin-constrained DP on a grid (frames 'Results: value function / optimal policy')")
    ap.add_argument("--N_W", type=int, default=None, help=f"wealth grid points on [0, {W_max}] (slide: {N_W})")
    ap.add_argument("--N_n", type=int, default=None, help=f"control grid points (slide: {N_n})")
    ap.add_argument("--months", type=int, default=T, help=f"horizon in months (slide: {T})")
    ap.add_argument("--quick", action="store_true", help="coarse grids: under a minute, NOT the slide")
    ap.add_argument("--outdir", default=None, help="default: output (output_quick with --quick)")
    ap.add_argument("--plot", action="store_true", help="also save margin_dp.png (needs matplotlib)")
    args = ap.parse_args()
    args.outdir = args.outdir or ("output_quick" if args.quick else "output")
    nw = args.N_W or (QUICK["N_W"] if args.quick else N_W)
    nn = args.N_n or (QUICK["N_n"] if args.quick else N_n)
    xd = QUICK["x_div"] if args.quick else X_SPACING_DIV
    if args.months < 1:
        ap.error(f"--months must be at least 1 (got {args.months})")
    try:
        w1_index(np.linspace(0.0, W_max, nw))     # reject a wealth grid without W = 1 before solving
        check_control_grid(nn)                    # and a control grid without n = 0
    except ValueError as e:
        ap.error(str(e))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun
    owned = OUTPUTS + ("margin_dp.png",)   # a run without --plot removes an earlier, now stale, plot
    with OutputRun(args.outdir, "solve_margin_dp" + ("_quick" if args.quick else ""), owned) as run:
        run.params = dict(N_W=nw, N_n=nn, months=args.months, x_div=xd, Gamma=Gamma, m=m, a=a,
                          sigma=sigma, dt=dt, W_max=W_max, T=T)
        J, n_opt, X_grid, W_grid, n_grid = solve(nw, nn, args.months, xd)
        iW1, hz = write_outputs(J, n_opt, X_grid, W_grid, n_grid, run)
        print(f"solved: N_X={len(X_grid)}, N_W={len(W_grid)}, N_n={len(n_grid)}, months={args.months}")
        print(f"  policy range: [{n_opt.min():.3f}, {n_opt.max():.3f}]  (expect [-{1/m:.0f}, {1/m:.0f}])")
        print(f"  J(W=0) range: [{J[:,0].min():.4f}, {J[:,0].max():.4f}]  (expect -1)")
        print(f"  J(W=W_max) max: {J[:,-1].max():.2e}  (expect ->0-)")
        print(f"  policy slice at W = {W_grid[iW1]:g} (W index {iW1}), horizons {hz}")
        if args.plot:
            plot(run, X_grid, n_opt, W_grid, J)
