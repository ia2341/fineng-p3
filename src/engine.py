"""The hedging account of handout section 3, and the objective of section 4.

run_account(paths, H, ending, P, K, c) -> AccountResult
    The handout's cash recursion, vectorized across paths, with time first:

        M_0 = P - H_0 I_0 - c I_0 |H_0|
        M_t = growth_t M_{t-1} + H_{t-1} dist_t - (H_t - H_{t-1}) I_t - c I_t |H_t - H_{t-1}|,  1 <= t <= tau
        H_tau = 0; the account pays (K - I_tau)^+ at tau (0 after a knock-out)
        cash then grows to N:  V_N = (M_tau - payoff) * growth_{tau+1} * ... * growth_N
        W = V_N / G_N,  G_t = growth_1 * ... * growth_t  (= exp(r u_N) = exp(r) forward)

    With H_t = 0 for t >= tau, running the recursion to N for every path is the same as letting
    cash grow after tau, so the loop needs no masks; the payoff is taken out at tau.

    The discounted hedging gains are computed separately from the recursion, from positions and
    prices alone:
        gains_disc = sum_{t=1..N} H_{t-1} [ (I_t + dist_t) / G_t - I_{t-1} / G_{t-1} ]
    and the recursion must satisfy  W = P - C_disc - payoff_disc + gains_disc  exactly
    (tests/test_engine.py). Under the no-risk-premia dynamics E[gains_disc] = 0.

summarize(result, P, gamma) -> dict
    E[C], SD(W), E[W], L and P*, each with a Monte Carlo standard error, and the split
    P* = E[payoff_disc] + E[C_disc] - E[gains_disc] + (gamma/2) Var(W).

compare(a, b, gamma) -> dict
    L_a - L_b with a standard error from paired paths (common random numbers).

Standard errors use the delta method on independent paths: for a statistic that is a smooth
function of sample moments, SE = SD(influence values) / sqrt(n).
"""
from __future__ import annotations

import numpy as np

from src.interfaces import AccountResult, Ending, Paths


class AccountError(ValueError):
    pass


def _check_inputs(paths: Paths, H: np.ndarray, ending: Ending, K: float) -> None:
    N, n = paths.N, paths.n
    if H.shape != (N + 1, n):
        raise AccountError(f"H must have shape {(N + 1, n)}; got {H.shape}")
    if not np.all(np.isfinite(H)):
        raise AccountError("H has non-finite entries")
    for name in ("tau", "knocked_out", "exercised"):
        if getattr(ending, name).shape != (n,):
            raise AccountError(f"ending.{name} must have shape {(n,)}")
    tau = ending.tau
    if np.any(tau > N):
        raise AccountError("tau must be <= N")
    after = np.arange(N + 1)[:, None] >= tau[None, :]
    if np.any(H[after] != 0):
        bad = int(np.argmax(np.any(after & (H != 0), axis=0)))
        raise AccountError(f"H must be 0 from tau on (the trade at tau closes the position); path {bad}")
    ended_quietly = ~ending.knocked_out & ~ending.exercised
    if np.any(ended_quietly & (tau < N)):
        raise AccountError("an option can end before N only by exercise or knock-out")
    I_N = paths.I[N]
    if np.any(ended_quietly & (I_N < K)):
        raise AccountError("an option alive and in the money at N is exercised automatically; "
                           "set ending.exercised")


def run_account(paths: Paths, H: np.ndarray, ending: Ending, P: float, K: float,
                c: float) -> AccountResult:
    """Memory is O(n) beyond the inputs: one pass over t, vectorized across paths. For large
    path counts, call it on batches of paths and concatenate the results."""
    H = np.asarray(H, dtype=float)
    _check_inputs(paths, H, ending, K)
    I, dist, growth = paths.I, paths.dist, paths.growth
    if growth.ndim == 1:
        growth = growth[:, None]                      # broadcasts across paths
    G = paths.cash_index()                            # (N+1, 1) or (N+1, n); G[0] = 1
    N, n = paths.N, paths.n
    tau = ending.tau
    cols = np.arange(n)
    G_tau = G[tau, 0] if G.shape[1] == 1 else G[tau, cols]

    payoff = np.where(ending.exercised, np.maximum(K - I[tau, cols], 0.0), 0.0)

    cost = c * I[0] * np.abs(H[0])                    # first trade, from H_{-1} = 0
    M = P - H[0] * I[0] - cost
    C, C_disc = cost.copy(), cost.copy()              # G_0 = 1
    gains_disc = np.zeros(n)
    for t in range(1, N + 1):
        dH = H[t] - H[t - 1]
        cost = c * I[t] * np.abs(dH)
        M = growth[t] * M + H[t - 1] * dist[t] - dH * I[t] - cost
        M = M - np.where(tau == t, payoff, 0.0)
        C += cost
        C_disc += cost / G[t]
        gains_disc += H[t - 1] * ((I[t] + dist[t]) / G[t] - I[t - 1] / G[t - 1])
    W = M / G[N]                                      # M is V_N after the last step
    return AccountResult(W=W, C=C, C_disc=C_disc, payoff=payoff,
                         payoff_disc=payoff / G_tau, gains_disc=gains_disc)


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))


def influence_L(W: np.ndarray, gamma: float) -> np.ndarray:
    """Per-path influence values of L = -mean(W) + gamma/2 var(W); their mean is about 0."""
    d = W - W.mean()
    return -d + 0.5 * gamma * (d * d - np.var(W, ddof=1))


def summarize(res: AccountResult, P: float, gamma: float) -> dict:
    """Headline statistics of one policy on one path set, with Monte Carlo standard errors.

    E_C is the handout's C (undiscounted sum of costs); E_C_disc is the discounted sum used in
    the E[W] identity. L = P* - P holds exactly by construction.
    """
    W = res.W
    n = len(W)
    E_W, se_E_W = _mean_se(W)
    var_W = float(np.var(W, ddof=1))
    sd_W = float(np.sqrt(var_W))
    d = W - E_W
    se_sd_W = float(np.std((d * d - var_W) / (2 * sd_W), ddof=1) / np.sqrt(n)) if sd_W > 0 else 0.0
    L = -E_W + 0.5 * gamma * var_W
    se_L = float(np.std(influence_L(W, gamma), ddof=1) / np.sqrt(n))
    E_C, se_E_C = _mean_se(res.C)
    E_C_disc, se_E_C_disc = _mean_se(res.C_disc)
    E_pay, se_E_pay = _mean_se(res.payoff_disc)
    E_gain, se_E_gain = _mean_se(res.gains_disc)
    return {
        "n_paths": n,
        "E_W": E_W, "se_E_W": se_E_W,
        "SD_W": sd_W, "se_SD_W": se_sd_W,
        "E_C": E_C, "se_E_C": se_E_C,
        "E_C_disc": E_C_disc, "se_E_C_disc": se_E_C_disc,
        "L": L, "se_L": se_L,
        "Pstar": L + P, "se_Pstar": se_L,
        "Pstar_payoff": E_pay, "se_Pstar_payoff": se_E_pay,
        "Pstar_costs": E_C_disc,
        "Pstar_risk": 0.5 * gamma * var_W,
        "E_gains_disc": E_gain, "se_E_gains_disc": se_E_gain,
    }


def compare(a: AccountResult, b: AccountResult, gamma: float) -> dict:
    """L_a - L_b on the same paths, with a paired standard error."""
    if a.W.shape != b.W.shape:
        raise ValueError("compare needs results on the same paths")
    diff = influence_L(a.W, gamma) - influence_L(b.W, gamma)
    L_a = -a.W.mean() + 0.5 * gamma * np.var(a.W, ddof=1)
    L_b = -b.W.mean() + 0.5 * gamma * np.var(b.W, ddof=1)
    return {"dL": float(L_a - L_b), "se_dL": float(np.std(diff, ddof=1) / np.sqrt(len(diff)))}
