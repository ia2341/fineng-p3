"""Helpers for scripts/12_cost_risk_sensitivities.py (step 2): P* under another trading cost c
or risk aversion gamma, with each fund's chosen hedge held fixed or retuned.

    Scenario(name, c, gamma)                 one setting of the two inputs
    paired_dL(W_a, gamma_a, W_b, gamma_b)    L_a(gamma_a) - L_b(gamma_b) on the same paths, paired SE;
                                             with gamma_a = gamma_b it is src.sensitivities.paired_diff
    pstar_at_gamma(W, P, gamma)              P* = P - mean(W) + (gamma/2) var(W) and its delta-method SE,
                                             from per-path W of a hedge whose positions do not depend on gamma
    pstar_at_gamma_from_moments(...)         the same from the summary statistics a script saved (mean,
                                             SD and their SEs, and the SE of L at one gamma), for the book
    gamma_breakeven(W), c_breakeven(W0, C_disc0, c0, gamma)
                                             the gamma, or the c, at which L = 0 for fixed positions,
                                             with delta-method SEs (and gamma_breakeven_from_moments)
    build_policy(spec, params, c, gamma)     the src.policies object for a HedgeSpec, with c and gamma passed
                                             to the families that take them (Whalley-Wilmott, Leland)
    TrainScorer                              scores candidates on one path set under several scenarios,
                                             computing each set of positions once
    search_family(score, family, vol, scen)  07's tuning for one family and volatility input
                                             (scripts/07_hedge_selection.py, tune), under one scenario

Why gamma needs no rerun. With the positions and paths held fixed, gamma enters only the loss:
L(gamma) = -mean(W) + (gamma/2) var(W), so P*(gamma) = P + L(gamma) follows from the base W. Its
SE is SD(influence_L(W, gamma)) / sqrt(n), as src.engine.summarize computes it.

The book's SE at another gamma, from saved moments. scripts/09_book.py saves se_E_W = SD(d) /
sqrt(n), se_SD_W = SD((d^2 - v) / (2 sd)) / sqrt(n) and se_L = SD(-d + (g0/2)(d^2 - v)) / sqrt(n),
with d = W - mean(W), v = var(W) and SD with ddof 1. Sample covariances are bilinear, so
    Var(d) = n se_E_W^2,  Var(d^2) = n (2 sd se_SD_W)^2,
    Cov(d, d^2) = (Var(d) + (g0^2/4) Var(d^2) - n se_L^2) / g0,
and the SE at any gamma is sqrt(Var(d) - gamma Cov(d, d^2) + (gamma^2/4) Var(d^2)) / sqrt(n),
exactly what influence_L would give from the per-path W (tests/test_cost_risk_sensitivities.py).

Why c needs a rerun, and what changes. Costs are c I_t |H_t - H_{t-1}|, so with fixed positions
W(c) = W(c0) - (c / c0 - 1) C_disc(c0): linear in c. The script reruns the account through
src.engine.run_account and checks this identity. The Whalley-Wilmott half-width is
k (3 c I Gamma^2 / (2 gamma))^(1/3), so a retuned band under (c, gamma) is the base band with k
scaled by (c gamma0 / (c0 gamma))^(1/3); the fixed view keeps the policy's c and gamma at base.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src import policies as Pol
from src.engine import influence_L, run_account
from src.hedge_choice import HedgeSpec
from src.interfaces import GarchParams

USES_C_GAMMA = ("whalley_wilmott", "leland")


@dataclass(frozen=True)
class Scenario:
    name: str
    c: float
    gamma: float


def L_of(W: np.ndarray, gamma: float) -> float:
    """As src.engine.summarize: -mean(W) + (gamma/2) var(W), ddof 1."""
    return float(-np.mean(W) + 0.5 * gamma * np.var(W, ddof=1))


def paired_dL(W_a: np.ndarray, gamma_a: float, W_b: np.ndarray, gamma_b: float) -> tuple[float, float]:
    """L_a(gamma_a) - L_b(gamma_b) on the same paths and its paired SE. P* = L + P, so with the
    same P this is also P*_a - P*_b."""
    if np.shape(W_a) != np.shape(W_b):
        raise ValueError("paired_dL needs W on the same paths")
    d = influence_L(W_a, gamma_a) - influence_L(W_b, gamma_b)
    return L_of(W_a, gamma_a) - L_of(W_b, gamma_b), float(np.std(d, ddof=1) / math.sqrt(len(d)))


def pstar_at_gamma(W: np.ndarray, P: float, gamma: float) -> tuple[float, float]:
    """P* = P - mean(W) + (gamma/2) var(W) and its delta-method SE."""
    W = np.asarray(W, dtype=float)
    se = float(np.std(influence_L(W, gamma), ddof=1) / math.sqrt(len(W)))
    return P + L_of(W, gamma), se


def pstar_at_gamma_from_moments(P: float, E_W: float, SD_W: float, se_E_W: float, se_SD_W: float,
                                se_L0: float, gamma0: float, gamma: float, n: int) -> tuple[float, float]:
    """P* at gamma and its SE from the summary statistics src.engine.summarize (or 09's
    book_summary) saved at gamma0. Exact algebra; see the module docstring."""
    var_d = n * se_E_W ** 2
    var_d2 = n * (2.0 * SD_W * se_SD_W) ** 2
    cov = (var_d + 0.25 * gamma0 ** 2 * var_d2 - n * se_L0 ** 2) / gamma0
    v = var_d - gamma * cov + 0.25 * gamma ** 2 * var_d2
    return P - E_W + 0.5 * gamma * SD_W ** 2, math.sqrt(max(v, 0.0) / n)


def gamma_breakeven(W: np.ndarray) -> tuple[float, float]:
    """The gamma at which L = -mean(W) + (gamma/2) var(W) is zero for fixed positions:
    gamma* = 2 mean(W) / var(W), with its delta-method SE (influence 2 d / v - 2 m (d^2 - v) / v^2).
    Below gamma* the premium is enough."""
    W = np.asarray(W, dtype=float)
    m, v = float(W.mean()), float(np.var(W, ddof=1))
    d = W - m
    infl = 2.0 * d / v - 2.0 * m * (d * d - v) / v ** 2
    return 2.0 * m / v, float(np.std(infl, ddof=1) / math.sqrt(len(W)))


def gamma_breakeven_from_moments(E_W: float, SD_W: float, se_E_W: float, se_SD_W: float, se_L0: float,
                                 gamma0: float, n: int) -> tuple[float, float]:
    """gamma_breakeven from the summary statistics a script saved (as pstar_at_gamma_from_moments)."""
    var_d = n * se_E_W ** 2
    var_d2 = n * (2.0 * SD_W * se_SD_W) ** 2
    cov = (var_d + 0.25 * gamma0 ** 2 * var_d2 - n * se_L0 ** 2) / gamma0
    m, v = E_W, SD_W ** 2
    a, b = 2.0 / v, -2.0 * m / v ** 2                 # influence = a d + b (d^2 - v)
    var_inf = a * a * var_d + 2 * a * b * cov + b * b * var_d2
    return 2.0 * m / v, math.sqrt(max(var_inf, 0.0) / n)


def c_breakeven(W0: np.ndarray, C_disc0: np.ndarray, c0: float, gamma: float) -> tuple[float, float]:
    """The trading cost c at which L = 0 for fixed positions, from the base run at c0.

    With fixed positions W(c) = W0 - a D, a = c / c0 - 1, D = C_disc(c0), so
    L(a) = L0 + (mean(D) - gamma Cov(W0, D)) a + (gamma/2) Var(D) a^2. The root on the rising
    branch is taken. SE: SE of L at the root (influence values of W(c*)) over |dL/da|, times c0.
    Returns (nan, nan) when L never reaches zero; c* < 0 means the premium falls short even at
    zero cost."""
    W0 = np.asarray(W0, dtype=float)
    D = np.asarray(C_disc0, dtype=float)
    A = L_of(W0, gamma)
    cov = float(np.cov(W0, D, ddof=1)[0, 1])
    B = float(D.mean()) - gamma * cov
    Cq = 0.5 * gamma * float(np.var(D, ddof=1))
    disc = B * B - 4.0 * Cq * A
    if disc < 0:
        return float("nan"), float("nan")
    a = (-B + math.sqrt(disc)) / (2.0 * Cq) if Cq > 0 else -A / B
    Wa = W0 - a * D
    slope = float(D.mean()) - gamma * float(np.cov(Wa, D, ddof=1)[0, 1])
    se_L = float(np.std(influence_L(Wa, gamma), ddof=1) / math.sqrt(len(W0)))
    return c0 * (1.0 + a), c0 * se_L / abs(slope)


def build_policy(spec: HedgeSpec, params: GarchParams | None, c: float, gamma: float):
    """spec.policy(params), with c and gamma handed to the families whose rule uses them."""
    pol = spec.policy(params)
    if spec.family == "whalley_wilmott":
        return Pol.WhalleyWilmottBand(float(spec.k), c=c, gamma=gamma, vol=pol.vol)
    if spec.family == "leland":
        return Pol.Leland(c=c, vol=pol.vol)
    return pol


def policy_key(spec: HedgeSpec, c: float, gamma: float) -> tuple:
    """Identifies a set of positions: c and gamma matter only where the rule reads them."""
    if spec.family == "whalley_wilmott":
        return (spec.key, round(c, 12), round(gamma, 12))
    if spec.family == "leland":
        return (spec.key, round(c, 12))
    return (spec.key,)


class TrainScorer:
    """Scores candidates on one path set under several scenarios.

    In the retuned view a candidate's policy gets the scenario's c and gamma, the account charges
    the scenario's c and L uses its gamma. Positions are computed once per policy_key and the
    account is then run at every c in c_values, so a rule that ignores c and gamma costs no new
    positions in another scenario, and the fixed view (policy at base c and gamma, account at the
    scenario's c) comes from the same positions.
    """

    def __init__(self, paths, ending, target, params, P: float, K: float, c_values):
        self.paths, self.ending, self.target, self.params = paths, ending, target, params
        self.P, self.K = float(P), float(K)
        self.c_values = sorted({round(float(c), 12) for c in c_values})
        self.W: dict[tuple, np.ndarray] = {}
        self.n_positions = 0

    def w_of(self, spec: HedgeSpec, c_account: float, c_policy: float, gamma_policy: float) -> np.ndarray:
        pk = policy_key(spec, c_policy, gamma_policy)
        c = round(c_account, 12)
        if (pk, c) not in self.W:
            H = build_policy(spec, self.params, c_policy, gamma_policy).positions(
                self.paths, self.ending, self.target)
            self.n_positions += 1
            cs = sorted(set(self.c_values) | {c})
            for ci in cs:
                self.W[(pk, ci)] = run_account(self.paths, H, self.ending, self.P, self.K, ci).W
            del H
        return self.W[(pk, c)]

    def W_retuned(self, spec: HedgeSpec, scen: Scenario) -> np.ndarray:
        """Policy, account and loss all under the scenario."""
        return self.w_of(spec, scen.c, scen.c, scen.gamma)

    def L(self, spec: HedgeSpec, scen: Scenario) -> float:
        return L_of(self.W_retuned(spec, scen), scen.gamma)


def search_family(score: TrainScorer, family: str, vol_input: str, scen: Scenario, grids: dict) -> HedgeSpec:
    """The best candidate of one family at one volatility input under a scenario, searched as
    scripts/07_hedge_selection.py's tune() searches it (same grids, same order, same ties):
    fixed band and Whalley-Wilmott over their grids; scaled delta by coordinate search, k with w
    held then w with k held, `scaled_rounds` times, from k = 1 and the fixed band's best w.
    grids holds [hedge]'s fixed_band_w, whalley_wilmott_k, scaled_k, scaled_w, scaled_rounds."""
    def L(s):
        return score.L(s, scen)

    v = vol_input
    if family in ("unhedged", "daily_delta", "leland"):
        return HedgeSpec(family, "current" if family == "unhedged" else v)
    if family == "fixed_band":
        return min((HedgeSpec("fixed_band", v, w=float(w)) for w in grids["fixed_band_w"]), key=L)
    if family == "whalley_wilmott":
        return min((HedgeSpec("whalley_wilmott", v, k=float(k)) for k in grids["whalley_wilmott_k"]), key=L)
    if family != "scaled_target":
        raise ValueError(f"unknown family {family!r}")
    w_cur = min((HedgeSpec("fixed_band", v, w=float(w)) for w in grids["fixed_band_w"]), key=L).w
    k_cur = 1.0
    for _ in range(int(grids["scaled_rounds"])):
        k_cur = min((HedgeSpec("scaled_target", v, k=float(k), w=w_cur) for k in grids["scaled_k"]),
                    key=L).k
        w_cur = min((HedgeSpec("scaled_target", v, k=k_cur, w=float(w)) for w in grids["scaled_w"]),
                    key=L).w
    return HedgeSpec("scaled_target", v, k=k_cur, w=w_cur)


def at_grid_end(spec: HedgeSpec, grids: dict) -> list[str]:
    """Which tuned parameters sit at the end of their grid (w = 0 is a natural end, as in 07)."""
    table = {("fixed_band", "w"): grids["fixed_band_w"], ("whalley_wilmott", "k"): grids["whalley_wilmott_k"],
             ("scaled_target", "k"): grids["scaled_k"], ("scaled_target", "w"): grids["scaled_w"]}
    ends = []
    for (fam, par), g in table.items():
        if spec.family == fam:
            x = getattr(spec, par)
            if np.isclose(x, max(g)) or (np.isclose(x, min(g)) and min(g) > 0):
                ends.append(f"{par}={x:g}")
    return ends


def ww_width_factor(c: float, gamma: float, c0: float, gamma0: float) -> float:
    """Ratio of the Whalley-Wilmott half-width at (c, gamma) to the one at (c0, gamma0), same k."""
    return float(np.cbrt((c / c0) * (gamma0 / gamma)))
