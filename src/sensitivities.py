"""Helpers for scripts/10_sensitivities.py (T17): Monte Carlo error on L, paired and
independent differences, the fund's worst historical day, and a path simulator with one
forced close-to-close gap.

    paired_diff(W_a, W_b, gamma)            L_a - L_b on the same paths, paired SE (as
                                            src.engine.compare, from per-path W)
    independent_diff(L_a, se_a, L_b, se_b)  L_a - L_b on independent path sets
    batch_means_se_L(W, gamma, n_batches)   SE of L from n_batches contiguous batches of paths
    bootstrap_se_L(W, gamma, n_boot, rng)   SE of L from resampling paths with replacement
    worst_day(fund)                         date and size of the fund's lowest daily total
                                            return through 19 Nov 2026 (src.data.load_fund)
    simulate_paths_with_gap(..., t_gap, gap_return)
                                            src.simulate's GJR-GARCH-t step with the total
                                            return at close t_gap forced to gap_return on every
                                            path; with t_gap=None it reproduces
                                            simulate_paths_with_info bit for bit

The gap simulator draws the same innovations from the same generator as the base run, the
forced close included (its draw is made and discarded), so every close before t_gap equals
the base paths exactly and later closes use the same z_t. The forced return also enters the
GARCH recursion as the shock e = (1 + gap_return) / growth - 1, so volatility jumps after it
as the fitted model says it would. A deterministic shock breaks the drift condition at that
one close, so mean discounted hedging gains are not zero on these paths by design.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src import data as _data
from src.config import CONTRACT
from src.engine import influence_L
from src.interfaces import ContractCalendar, GarchParams, Paths
from src.simulate import (SimInfo, _check_garch, _q_matrix, garch_next_variance,
                          simulate_paths_with_info, standardized_t)

I0 = float(CONTRACT["I0"])


def L_of(W: np.ndarray, gamma: float) -> float:
    W = np.asarray(W, dtype=float)
    return float(-W.mean() + 0.5 * gamma * np.var(W, ddof=1))


def paired_diff(W_a: np.ndarray, W_b: np.ndarray, gamma: float) -> tuple[float, float]:
    """L_a - L_b on the same paths and its paired SE. P* = L + P, so this is also P*_a - P*_b."""
    if np.shape(W_a) != np.shape(W_b):
        raise ValueError("paired_diff needs W on the same paths")
    d = influence_L(W_a, gamma) - influence_L(W_b, gamma)
    return L_of(W_a, gamma) - L_of(W_b, gamma), float(np.std(d, ddof=1) / math.sqrt(len(d)))


def independent_diff(L_a: float, se_a: float, L_b: float, se_b: float) -> tuple[float, float]:
    return float(L_a - L_b), float(math.hypot(se_a, se_b))


def batch_means_se_L(W: np.ndarray, gamma: float, n_batches: int) -> tuple[float, np.ndarray]:
    """SE of L over all paths from the spread of L across n_batches equal, contiguous batches:
    SD(L_b) / sqrt(n_batches). Paths left over after equal batches are dropped from the
    batches (not from L itself). Returns (se, L per batch)."""
    W = np.asarray(W, dtype=float)
    m = len(W) // n_batches
    if n_batches < 2 or m < 2:
        raise ValueError(f"need at least 2 batches of 2 paths; got {n_batches} batches of {m}")
    Wb = W[: m * n_batches].reshape(n_batches, m)
    Lb = -Wb.mean(axis=1) + 0.5 * gamma * Wb.var(axis=1, ddof=1)
    return float(Lb.std(ddof=1) / math.sqrt(n_batches)), Lb


def bootstrap_se_L(W: np.ndarray, gamma: float, n_boot: int, rng: np.random.Generator) -> float:
    """SD of L over n_boot resamples of the paths with replacement."""
    W = np.asarray(W, dtype=float)
    n = len(W)
    out = np.empty(n_boot)
    for b in range(n_boot):
        x = W[rng.integers(0, n, n)]
        out[b] = -x.mean() + 0.5 * gamma * x.var(ddof=1)
    return float(out.std(ddof=1))


def worst_day(fund_name: str) -> tuple[str, float]:
    """(date, total return) of the fund's lowest daily total return in src.data.load_fund,
    which applies the 19 Nov 2026 cutoff."""
    df = _data.load_fund(fund_name).dropna(subset=["total_ret"])
    i = df["total_ret"].idxmin()
    return str(pd.Timestamp(df.loc[i, "date"]).date()), float(df.loc[i, "total_ret"])


def simulate_paths_with_gap(n: int, cal: ContractCalendar, r: float, q_sched, params: GarchParams,
                            rng: np.random.Generator, t_gap: int | None = None,
                            gap_return: float | None = None, max_redraw_rounds: int = 100,
                            ) -> tuple[Paths, SimInfo]:
    """GJR-GARCH-t paths as src.simulate.simulate_paths_with_info, with the simple total return
    (I_t + dist_t) / I_{t-1} - 1 at close t_gap set to gap_return on every path.

    t_gap None: no gap; the output equals simulate_paths_with_info(n, cal, r, q_sched, params,
    rng) exactly (tests/test_sensitivities.py). The main stream draws n innovations at every
    close, t_gap included, so the draws at every other close are the base run's.
    """
    if t_gap is None:
        return simulate_paths_with_info(n, cal, r, q_sched, params, rng, max_redraw_rounds)
    if not isinstance(params, GarchParams):
        raise TypeError("the gap simulator takes GJR-GARCH-t GarchParams")
    N = cal.N
    if not 1 <= int(t_gap) <= N:
        raise ValueError(f"t_gap must be in 1..{N}; got {t_gap}")
    if gap_return is None or not -1.0 < gap_return:
        raise ValueError(f"gap_return must be > -1; got {gap_return}")
    _check_garch(params)
    q = _q_matrix(q_sched, N, n)
    growth = np.exp(r * cal.dt)
    growth[0] = 1.0
    nu = float(params.nu)
    redraw_rng = rng.spawn(1)[0]

    I = np.empty((N + 1, n))
    dist = np.zeros((N + 1, n))
    sigma = np.empty((N + 1, n))
    I[0] = I0
    sigma[0] = float(params.sigma1)
    n_bad = n_nonpos = rounds_max = 0
    bad_steps: list[int] = []
    for t in range(1, N + 1):
        s = sigma[t - 1]
        qt = q[t]
        z = standardized_t(rng, nu, n)                 # drawn at t_gap too, then replaced
        if t == t_gap:
            gross = np.full(n, 1.0 + gap_return)       # I_t + dist_t = I_{t-1} (1 + gap_return)
            if np.any(gross - qt <= 0.0):
                raise ValueError("gap_return leaves a non-positive level")
            e = gross / growth[t] - 1.0                # the shock the GARCH recursion sees
        else:
            gross = growth[t] * (1.0 + s * z)
            bad = gross - qt <= 0.0
            if bad.any():
                n_bad += int(np.count_nonzero(1.0 + s * z <= 0.0))
                n_nonpos += int(np.count_nonzero(bad))
                bad_steps.append(t)
                rounds = 0
                idx = np.flatnonzero(bad)
                while idx.size:
                    rounds += 1
                    if rounds > max_redraw_rounds:
                        raise RuntimeError(f"step {t}: {idx.size} draws still give I <= 0 after "
                                           f"{max_redraw_rounds} redraw rounds")
                    z[idx] = standardized_t(redraw_rng, nu, idx.size)
                    q_idx = qt if np.ndim(qt) == 0 or qt.size == 1 else qt[idx]
                    ok = growth[t] * (1.0 + s[idx] * z[idx]) - q_idx > 0.0
                    idx = idx[~ok]
                rounds_max = max(rounds_max, rounds)
                gross = growth[t] * (1.0 + s * z)
            e = s * z
        d = qt * I[t - 1]
        dist[t] = d
        I[t] = I[t - 1] * gross - d
        sigma[t] = np.sqrt(garch_next_variance(params, s * s, e))
    paths = Paths(I=I, dist=dist, growth=growth, sigma=sigma, cal=cal)
    info = SimInfo(n_bad=n_bad, n_nonpositive_level=n_nonpos, bad_steps=tuple(bad_steps),
                   n_redraw_rounds=rounds_max, n_draws=N * n, model="gjr-garch-t-gap", nu=nu)
    return paths, info
