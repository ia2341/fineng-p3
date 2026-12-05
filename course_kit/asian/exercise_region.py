"""
exercise_region.py  --  frames "Results, p.2" to "Results, p.4" (Bermudan-Asian put)
====================================================================================
The estimated exercise region one year before maturity (week 52 of 104) under the
Spec 2 policy (regression on the current price S and the 10-week average A).

    1. Refit the Spec 2 policy on N = 60,000 paths, seed 1.  These are the first 60,000
       of the 100,000 pricing paths of asian_lsmc.py (same seed), so the region is the
       IN-SAMPLE fitted rule, not a fresh sample.
    2. On a grid of stock prices S, exercise where the average is in the money (A < K)
       and the payoff K - A exceeds the fitted continuation.  For each S this set is one
       interval of A (checked).  Its upper end is read off a grid of A and smoothed with a
       7-point moving average (removes the grid's sawtooth without shifting it); its lower
       end is the smaller root of K - A = continuation(S, A), a quadratic in A.
    3. The region is the area between the plot floor and the upper boundary; where the
       lower boundary rises above the floor (only at high S) the region's edge follows it.
    4. The in-the-money (S, A) cloud at week 52, thinned to about 2,500 points.

Run (from this folder):
    python exercise_region.py           # writes the plotted data (a few seconds)
    python exercise_region.py --plot    # also draws the three panels (needs matplotlib)
Outputs in --outdir (default ./output):
    asian_region_SA.csv      polygon of the exercise region in (S, A)
    asian_region_AoverS.csv  polygon in (S, A/S)
    asian_boundary.csv       S, smoothed upper boundary A, A/S, and the lower boundary A
    asian_cloud.csv          the thinned in-the-money (S, A) cloud
    asian_region.json        the Spec 2 coefficients b, the fit's N, seed and week, and the
                             summary numbers
    exercise_region_run.txt  the run record (run_outputs.py, one folder up)
    asian_region.png         with --plot only (a run without --plot removes an earlier one)
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from asian_lsmc import lsm, simulate, features, K, NW, navg

# ----------------------------- parameters ---------------------------------- #
N_FIT, SEED_FIT = 60_000, 1          # first 60,000 of the 100,000 seed-1 pricing paths
WEEK = NW - 52                       # plot date: one year (52 weeks) before maturity
S_GRID = np.arange(28, 131, 1.0)     # stock prices at which the boundary is traced
A_GRID = np.arange(20, 112, 0.5)     # averages scanned for the upper boundary
SPAN = 7                             # moving-average span for the upper boundary
A_FLOOR, RATIO_FLOOR = 20, 0.5       # plot floors of the (S, A) and (S, A/S) panels
CLOUD_POINTS = 2500                  # thin the in-the-money cloud to about this many


def smooth(y, span=SPAN):
    """Centred moving average with shrinking end windows."""
    y = np.asarray(y, float); n = len(y); out = y.copy(); h = span // 2
    for i in range(n):
        k = min(i, n - 1 - i, h)
        out[i] = y[i - k:i + k + 1].mean()
    return out


def upper_boundary(b, Sgrid=S_GRID, Agrid=A_GRID):
    """Largest exercised A on the grid at each S (NaN where nothing is exercised)."""
    bA = np.full(len(Sgrid), np.nan)
    for k, s in enumerate(Sgrid):
        c = features(np.full_like(Agrid, s), Agrid, 'both') @ b
        exc = (K - Agrid > 0) & (K - Agrid > c)            # ITM on average AND intrinsic > continuation
        if exc.any():
            i = np.flatnonzero(exc)
            assert exc[i[0]:i[-1] + 1].all(), f"exercise set at S={s} is not one interval"
            bA[k] = Agrid[i[-1]]
    return bA


def lower_A(b, s):
    """Lower end of the exercise interval in A at stock price s: the smaller root of
    K - A = b0 + b1 S + b2 A + b3 S^2 + b4 A^2 + b5 S A (needs b4 > 0).
    The formula assumes that b are the coefficients on the RAW quadratic features, in the
    order of features(S, A, 'both'): [1, S, A, S^2, A^2, S A].  Coefficients fitted on other
    regressors (for example S/K and A/K) must be converted to that basis first; check_region
    stops the run if the formula gives no real root."""
    q2, q1, q0 = b[4], b[2] + b[5] * s + 1, b[0] + b[1] * s + b[3] * s**2 - K
    return (-q1 - np.sqrt(q1**2 - 4 * q2 * q0)) / (2 * q2)


def region_polygon(xs, ys, y0, lower):
    """Vertices of the region between the floor y0 and the upper boundary ys.  Where the
    lower boundary lower(S) rises above y0 (only at the right end), the edge follows it down."""
    pts = [(xs[0], y0)] + list(zip(xs, ys))
    up = np.flatnonzero(lower(xs) > y0)
    if up.size:
        j = up[0]
        assert j > 0 and (up == np.arange(j, len(xs))).all(), "lower boundary must lift off at the right end"
        pts += [(x, lower(x)) for x in xs[:j - 1:-1]]
        s0, s1 = xs[j - 1], xs[j]                          # bisect for lower(S) = y0
        for _ in range(60):
            m = 0.5 * (s0 + s1)
            s0, s1 = (m, s1) if lower(m) <= y0 else (s0, m)
        pts.append((0.5 * (s0 + s1), y0))
    else:
        pts.append((xs[-1], y0))
    return pts


def check_region(b, S_upper, r):
    """Stop with an explanation, before anything is written, if the fitted rule does not give
    the region this script can draw: a continuation that is not convex in A (b4 <= 0), a
    lower-boundary quadratic with no real root (negative discriminant) at a plotted S, or a
    non-finite number anywhere in the output."""
    if not b[4] > 0:
        raise ValueError(f"the fitted continuation is not convex in A (b4 = {b[4]:.4g} <= 0), so the "
                         "lower-root formula of lower_A does not apply; the region is not drawn")
    q2, q1, q0 = b[4], b[2] + b[5] * S_upper + 1, b[0] + b[1] * S_upper + b[3] * S_upper**2 - K
    disc = q1**2 - 4 * q2 * q0
    if not np.all(np.isfinite(disc)) or np.any(disc < 0):
        bad = S_upper[~(np.isfinite(disc) & (disc >= 0))]
        raise ValueError(f"the lower-boundary quadratic has no real root at S = {bad[:5]} ...: the "
                         "coefficients do not fit lower_A's raw [1, S, A, S^2, A^2, S A] basis, or the "
                         "fit has no lower edge there; the region is not drawn")
    for key in ("S_upper", "A_upper", "ratio_upper", "region_SA", "region_ratio", "cloud_S", "cloud_A"):
        if not np.all(np.isfinite(np.asarray(r[key], float))):
            raise ValueError(f"non-finite values in {key}; nothing is written")


def compute(N=N_FIT, seed=SEED_FIT, week=WEEK):
    """Steps 1-4.  Returns a dict with everything the three panels plot."""
    S, A = simulate(N, seed)
    _, _, snap = lsm(S, A, 'both', capture=week)
    b, Ss, As = snap['beta'], snap['S'], snap['A']
    bA = upper_boundary(b)
    ok = ~np.isnan(bA)
    Sv, Bv = S_GRID[ok], smooth(bA[ok], SPAN)
    check_region(b, Sv, dict(S_upper=Sv, A_upper=Bv, ratio_upper=Bv / Sv, region_SA=[0.0],
                             region_ratio=[0.0], cloud_S=Ss, cloud_A=As))     # before lower_A is used
    low = lambda s: lower_A(b, s)
    ratio = Bv / Sv
    kk = max(1, len(Ss) // CLOUD_POINTS)
    res = dict(N=N, seed=seed, week=week, b=b, S_upper=Sv, A_upper=Bv, ratio_upper=ratio, A_upper_raw=bA,
               region_SA=region_polygon(Sv, Bv, A_FLOOR, low),
               region_ratio=region_polygon(Sv, ratio, RATIO_FLOOR, lambda s: lower_A(b, s) / s),
               cloud_S=Ss[::kk], cloud_A=As[::kk], n_itm=len(Ss),
               max_upper_A=float(np.nanmax(bA)), max_ratio=float(np.nanmax(ratio)),
               lower_at_top=(float(Sv[-1]), float(low(Sv[-1]))))
    check_region(b, Sv, res)                      # and again on everything that will be written
    return res


OUTPUTS = ("asian_region_SA.csv", "asian_region_AoverS.csv", "asian_boundary.csv", "asian_cloud.csv",
           "asian_region.json")


def write_outputs(r, run):
    """Write the five data files through run.path (run_outputs.OutputRun)."""
    def csv(name, header, rows):
        with open(run.path(name), "w", encoding="ascii") as f:
            f.write(header + "\n")
            for row in rows:
                f.write(",".join(repr(float(v)) for v in row) + "\n")
    csv("asian_region_SA.csv", "S,A", r["region_SA"])
    csv("asian_region_AoverS.csv", "S,A_over_S", r["region_ratio"])
    low = [lower_A(r["b"], s) for s in r["S_upper"]]
    csv("asian_boundary.csv", "S,A_upper,A_over_S_upper,A_lower",
        zip(r["S_upper"], r["A_upper"], r["ratio_upper"], low))
    csv("asian_cloud.csv", "S,A", zip(r["cloud_S"], r["cloud_A"]))
    with open(run.path("asian_region.json"), "w") as f:
        json.dump(dict(N=r["N"], seed=r["seed"], week=r["week"], b=list(map(float, r["b"])),
                       n_itm=r["n_itm"], max_upper_A=r["max_upper_A"], max_ratio=r["max_ratio"],
                       lower_at_top=r["lower_at_top"]), f, indent=1)


def plot(r, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, poly, cloud in ((ax[0], r["region_SA"], False), (ax[1], r["region_SA"], True)):
        x, y = zip(*poly)
        a.fill(x, y, color="C0", alpha=0.15); a.plot(x, y, color="C0")
        if cloud:
            a.plot(r["cloud_S"], r["cloud_A"], ".", ms=1, color="0.4")
        a.set(xlim=(28, 131), ylim=(20, 112), xlabel="stock price S", ylabel=f"{navg}-week average A")
    x, y = zip(*r["region_ratio"])
    ax[2].fill(x, y, color="C0", alpha=0.15); ax[2].plot(x, y, color="C0")
    ax[2].axhline(1.0, color="k", ls=":")
    ax[2].set(xlim=(28, 131), ylim=(0.5, 1.12), xlabel="stock price S", ylabel="A / S")
    left = NW - r["week"]
    when = "one year" if left == 52 else f"{left} weeks"
    fig.suptitle(f"Exercise region {when} before maturity (Spec 2, in-sample fit on {r['N']:,} paths, "
                 f"seed {r['seed']})")
    fig.tight_layout(); fig.savefig(run.path("asian_region.png"), dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bermudan-Asian exercise region at t = 1 (frames 'Results, p.2-4')")
    ap.add_argument("--outdir", default="output")
    ap.add_argument("--plot", action="store_true", help="also save asian_region.png (needs matplotlib)")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun
    with OutputRun(args.outdir, "exercise_region", OUTPUTS + ("asian_region.png",)) as run:
        run.params = dict(N=N_FIT, seed=SEED_FIT, week=WEEK, smoothing_span=SPAN)
        r = compute()
        write_outputs(r, run)
        print(f"Spec 2 fit on {r['N']:,} paths (seed {r['seed']}), week {r['week']}: {r['n_itm']:,} in-the-money paths")
        print(f"upper boundary peaks at A={r['max_upper_A']:.0f}; A/S peaks at {r['max_ratio']:.2f} "
              f"(exercise only when A < S); lower boundary at S={r['lower_at_top'][0]:.0f}: A={r['lower_at_top'][1]:.2f}")
        if args.plot:
            plot(r, run)
