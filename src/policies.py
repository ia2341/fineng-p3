"""Hedge policies (TASKS.md, T6). Each implements src.interfaces.Policy:

    positions(paths, ending, target) -> H, shape (N+1, n)

H[t] is the position after close t in units of the reference level. It uses only what is known
at close t: the level I_t, the model volatility sigma_t (if the paths carry one) and whether the
option is still alive after close t. H[t] = 0 from tau on, because the trade at tau closes the
position. The desk is short the put, so the delta hedge is H = opt_delta of the long put (<= 0),
a short position in the fund (src/interfaces.py).

Policies
    Unhedged()                     H = 0, the benchmark the handout requires
    DailyDelta()                   H_t = opt_delta_t at every close
    FixedBand(w)                   hold while |H_{t-1} - opt_delta_t| <= w; otherwise trade to the
                                   nearest edge of [opt_delta_t - w, opt_delta_t + w]
    WhalleyWilmottBand(k)          the same band rule with half-width
                                   k * (3 c I_t Gamma_t^2 / (2 gamma))^(1/3)
    Leland()                       opt_delta at the Leland volatility, rebalanced every close
    ScaledTarget(k, w)             band of half-width w around k * opt_delta_t

The band rule (hold inside, trade to the near edge outside) is the no-trade band of the course
(1116 Lecture_DP_Numerical, frames "Two assets: the no-trade region" and "Appendix A1: the
no-trade band"): with a quadratic penalty and a proportional cost the minimizer is a soft
threshold, so a trade from outside the band stops at its edge.

Whalley and Wilmott (1997), "An asymptotic analysis of an optimal hedging model for option
pricing with transaction costs", Mathematical Finance 7(3), 307-324. For exponential utility
with risk aversion lambda and a proportional cost c on the value traded (one way), the optimal
hedge to leading order in c keeps the share position within Delta +/- (3 c S Gamma^2 / (2
lambda))^(1/3), with Delta and Gamma the frictionless delta and gamma. The formula as restated
by Imaki, Imajo, Ito, Minami and Nakagawa (2021), "No-transaction band network", eq. 20
(arXiv:2103.01775), under zero interest. Mapping to this contract: S is I_t (one unit of the
reference level is worth I_t dollars), Gamma is d2V/dI2 per contract, c = 0.005, and lambda is
the handout's gamma = 0.2 per dollar (exponential utility with coefficient lambda and the
mean-variance objective E - lambda/2 Var agree to second order). Under a nonzero rate,
discounting would shrink the width by at most the cube root of exp(-0.0371), about 1.2%; the
multiplier k, fitted by simulation in T14, absorbs this. k = 1 is the paper's band.

Leland (1985), "Option pricing and replication with transactions costs", Journal of Finance
40(5), 1283-1301. The hedger of a convex payoff rebalancing every dt replicates it with the
enlarged volatility sigma_hat = sigma sqrt(1 + A), A = sqrt(2/pi) k / (sigma sqrt(dt)), with k
the ROUND-TRIP proportional cost (Avellaneda and Paras, 1994, state A with k as the round-trip
cost and dt the time between rehedges). Here k = 2c = 1%, dt = one trading day and sigma is the
daily volatility, so sigma sqrt(dt) = sigma. Leland's argument assumes a convex payoff. With the
barrier checked only at closes, the knock-out put stays convex below B: on the T2 lattice its
gamma is non-negative at every close and level below the barrier for daily volatilities of
0.8%, 1.5% and 3% (the smallest value found, -4e-8, is rounding noise deep in the money near
expiry), so the single enlarged volatility applies.

Volatility fed to the target. The lattice target (src/lattice.py) gives delta and gamma at a
constant daily volatility. Each policy reads it at `vol(t, sigma_t, N)`:
    current_vol         the path's model volatility at close t (paths.sigma[t]); None if the
                        paths carry none, in which case the target uses its base volatility
    FixedVol(s)         a constant s
    GarchAverageVol(p)  the square root of the GJR-GARCH forecast of the average variance over
                        the remaining N - t steps, given sigma_t (AGENTS.md, "Hedge targets":
                        read the delta at the path's forecast average volatility)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.config import CONTRACT
from src.interfaces import Ending, GarchParams, HedgeTarget, Paths

C_COST = float(CONTRACT["c"])
GAMMA = float(CONTRACT["gamma"])

VolInput = Callable[[int, "np.ndarray | None", int], "np.ndarray | None"]


# ------------------------------------------------------------------------------------------
# Volatility fed to the target
# ------------------------------------------------------------------------------------------

def current_vol(t: int, sigma_t: np.ndarray | None, N: int) -> np.ndarray | None:
    """The path's model volatility at close t, unchanged."""
    return sigma_t


@dataclass(frozen=True)
class FixedVol:
    sigma: float

    def __call__(self, t: int, sigma_t: np.ndarray | None, N: int) -> np.ndarray | float:
        return self.sigma if sigma_t is None else np.full(np.shape(sigma_t), self.sigma)


@dataclass(frozen=True)
class GarchAverageVol:
    """sqrt of the forecast average variance over the remaining steps t..N-1.

    With symmetric unit-variance z, E_t[s2_{t+1}] = omega + phi s2_t with
    phi = alpha + asym / 2 + beta, so E_t[s2_{t+j}] = s2_bar + phi^j (s2_t - s2_bar),
    s2_bar = omega / (1 - phi), and the average over j = 0..m-1 (m = N - t) is
    s2_bar + (s2_t - s2_bar) (1 - phi^m) / (m (1 - phi)).
    """
    params: GarchParams

    @property
    def phi(self) -> float:
        p = self.params
        return p.alpha + 0.5 * p.asym + p.beta

    def __call__(self, t: int, sigma_t: np.ndarray | None, N: int) -> np.ndarray | None:
        if sigma_t is None:
            return None
        phi = self.phi
        if not 0 <= phi < 1:
            raise ValueError(f"GJR-GARCH persistence {phi:.4f} is not in [0, 1)")
        m = max(N - t, 1)
        s2_bar = self.params.omega / (1.0 - phi)
        s2 = np.asarray(sigma_t, dtype=float) ** 2
        avg = s2_bar + (s2 - s2_bar) * (1.0 - phi ** m) / (m * (1.0 - phi))
        return np.sqrt(avg)


# ------------------------------------------------------------------------------------------
# Policies
# ------------------------------------------------------------------------------------------

def _band(prev: np.ndarray, centre: np.ndarray, half: np.ndarray | float) -> np.ndarray:
    """Hold inside [centre - half, centre + half]; outside, move to the nearest edge."""
    return np.clip(prev, centre - half, centre + half)


@dataclass
class _PolicyBase:
    """Loop over closes, vectorized across the paths still alive after close t."""
    vol: VolInput = field(default=current_vol, kw_only=True)

    @property
    def name(self) -> str:  # overridden
        return type(self).__name__

    def positions(self, paths: Paths, ending: Ending, target: HedgeTarget) -> np.ndarray:
        N, n = paths.N, paths.n
        if ending.tau.shape != (n,):
            raise ValueError(f"ending.tau must have shape {(n,)}")
        H = np.zeros((N + 1, n))
        prev = np.zeros(n)                                 # H_{-1} = 0
        for t in range(N + 1):
            idx = np.flatnonzero(ending.tau > t)           # alive after close t
            if idx.size == 0:
                break
            sig_t = None if paths.sigma is None else paths.sigma[t, idx]
            s = self.vol(t, sig_t, N)
            H[t, idx] = self._rule(t, paths.I[t, idx], s, prev[idx], target)
            prev = H[t]
        return H

    def _rule(self, t, I, s, prev, target) -> np.ndarray:
        raise NotImplementedError


@dataclass
class Unhedged(_PolicyBase):
    @property
    def name(self) -> str:
        return "unhedged"

    def positions(self, paths: Paths, ending: Ending, target: HedgeTarget) -> np.ndarray:
        return np.zeros((paths.N + 1, paths.n))


@dataclass
class DailyDelta(_PolicyBase):
    @property
    def name(self) -> str:
        return "daily_delta"

    def _rule(self, t, I, s, prev, target):
        return target.opt_delta(t, I, s)


@dataclass
class FixedBand(_PolicyBase):
    w: float = 0.05

    def __post_init__(self):
        if self.w < 0:
            raise ValueError("w must be >= 0")

    @property
    def name(self) -> str:
        return f"fixed_band(w={self.w:g})"

    def _rule(self, t, I, s, prev, target):
        return _band(prev, target.opt_delta(t, I, s), self.w)


@dataclass
class WhalleyWilmottBand(_PolicyBase):
    k: float = 1.0
    c: float = C_COST
    gamma: float = GAMMA

    def __post_init__(self):
        if self.k < 0 or self.c < 0 or self.gamma <= 0:
            raise ValueError("need k >= 0, c >= 0 and gamma > 0")

    @property
    def name(self) -> str:
        return f"whalley_wilmott(k={self.k:g})"

    def half_width(self, I: np.ndarray, opt_gamma: np.ndarray) -> np.ndarray:
        return self.k * np.cbrt(1.5 * self.c * I * opt_gamma ** 2 / self.gamma)

    def _rule(self, t, I, s, prev, target):
        return _band(prev, target.opt_delta(t, I, s), self.half_width(I, target.opt_gamma(t, I, s)))


@dataclass
class Leland(_PolicyBase):
    c: float = C_COST
    dt: float = 1.0                 # trading days between rehedges

    def __post_init__(self):
        if self.c < 0 or self.dt <= 0:
            raise ValueError("need c >= 0 and dt > 0")

    @property
    def name(self) -> str:
        return "leland"

    def leland_number(self, s: np.ndarray) -> np.ndarray:
        """A = sqrt(2/pi) k / (sigma sqrt(dt)), k = 2c the round-trip cost."""
        return np.sqrt(2.0 / np.pi) * (2.0 * self.c) / (s * np.sqrt(self.dt))

    def leland_vol(self, s: np.ndarray) -> np.ndarray:
        return s * np.sqrt(1.0 + self.leland_number(s))

    def _rule(self, t, I, s, prev, target):
        if s is None:
            raise ValueError("Leland needs a volatility: simulate paths with sigma, or pass "
                             "vol=FixedVol(...)")
        s = np.broadcast_to(np.asarray(s, dtype=float), I.shape)
        return target.opt_delta(t, I, self.leland_vol(s))


@dataclass
class ScaledTarget(_PolicyBase):
    k: float = 1.0
    w: float = 0.0

    def __post_init__(self):
        if self.k < 0 or self.w < 0:
            raise ValueError("need k >= 0 and w >= 0")

    @property
    def name(self) -> str:
        return f"scaled_target(k={self.k:g},w={self.w:g})"

    def _rule(self, t, I, s, prev, target):
        return _band(prev, self.k * target.opt_delta(t, I, s), self.w)
