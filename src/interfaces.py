"""Shared data structures and signatures that every module codes against.

Fixed on 5 Dec 2026 so the team can build modules in parallel (see TASKS.md). Adding an
optional field is fine. Renaming or changing an existing field needs a message to the team
first, because other people's code depends on it.

Conventions
- Time index t = 0..N is a close. Time-indexed arrays put time FIRST, as in course_kit/lsm:
  shape (N+1,) for one path or (N+1, n) for n paths, so X[t] is the vector across paths at
  close t. Loop over t, vectorize across paths.
- Reference units: I_t = 100 S_t / S0, dist_t = 100 d_t / S0, positions H_t in units of I.
- `dist` is the cash distribution. Never call it `delta`.
- Volatility `sigma` is per trading day, as a decimal (0.01 = 1% a day). Annualize with
  sqrt(252) only for display.
- `opt_delta` is dV/dI of the LONG put the client holds, so opt_delta <= 0. The desk is short
  the put, so its delta hedge is H_t = opt_delta_t: a short position in the fund.
  `opt_gamma` is d2V/dI2.
- `gamma` always means the risk aversion, 0.2 per dollar. The GJR-GARCH asymmetry
  coefficient is `asym`.
- Cash: growth[t] is what one dollar of cash grows to from close t-1 to close t
  (exp(r * (u_t - u_{t-1})) forward, the historical short rate in the past-contract test).
  growth[0] = 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ContractCalendar:
    """Closes of one contract. dates[0] is the trade date, dates[N] the final date."""
    dates: np.ndarray  # datetime64[D], shape (N+1,)
    u: np.ndarray      # shape (N+1,): calendar days since dates[0] / 365; u[0] = 0

    @property
    def N(self) -> int:
        return len(self.dates) - 1

    @property
    def dt(self) -> np.ndarray:
        """u_t - u_{t-1}, with dt[0] = 0."""
        return np.diff(self.u, prepend=self.u[0])


@dataclass
class Paths:
    """Reference-level paths and everything known at each close.

    I       (N+1, n)  reference level at each close; I[0] = 100
    dist    (N+1, n)  distribution credited at close t in reference units; 0 off ex-dates; dist[0] = 0
    growth  (N+1,) or (N+1, n)  cash growth factor from close t-1 to close t; growth[0] = 1
    sigma   (N+1, n) or None    the model's conditional daily volatility for the step from
                                close t to t+1, known at close t (None for historical paths)
    cal     ContractCalendar for forward paths (all paths share it); None for past contracts
    dates   (N+1, n) datetime64[D] for past contracts, each column its own window; None forward
    """
    I: np.ndarray
    dist: np.ndarray
    growth: np.ndarray
    sigma: np.ndarray | None = None
    cal: ContractCalendar | None = None
    dates: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.validate()

    @property
    def N(self) -> int:
        return self.I.shape[0] - 1

    @property
    def n(self) -> int:
        return self.I.shape[1]

    def cash_index(self) -> np.ndarray:
        """G_t = product of growth[1..t]; G_0 = 1. Shape (N+1, 1) or (N+1, n)."""
        g = self.growth if self.growth.ndim == 2 else self.growth[:, None]
        return np.cumprod(g, axis=0)

    def validate(self) -> None:
        I, dist, g = self.I, self.dist, self.growth
        if I.ndim != 2:
            raise ValueError(f"I must be (N+1, n); got {I.shape}")
        if dist.shape != I.shape:
            raise ValueError(f"dist shape {dist.shape} != I shape {I.shape}")
        if g.shape not in {(I.shape[0],), I.shape}:
            raise ValueError(f"growth must be (N+1,) or (N+1, n); got {g.shape}")
        if not np.allclose(I[0], 100.0):
            raise ValueError("I[0] must be 100 on every path")
        if np.any(dist[0] != 0):
            raise ValueError("dist[0] must be 0: no distribution is credited at the trade date")
        if not np.allclose(g[0], 1.0) or np.any(g <= 0):
            raise ValueError("growth[0] must be 1 and every growth factor positive")
        if np.any(~np.isfinite(I)) or np.any(I <= 0):
            raise ValueError("I must be finite and positive")
        if np.any(dist < 0):
            raise ValueError("dist must be non-negative")
        if self.sigma is not None and self.sigma.shape != I.shape:
            raise ValueError(f"sigma shape {self.sigma.shape} != I shape {I.shape}")
        if self.cal is not None and self.cal.N != self.N:
            raise ValueError(f"calendar has N = {self.cal.N}, paths have N = {self.N}")
        if self.dates is not None and self.dates.shape != I.shape:
            raise ValueError(f"dates shape {self.dates.shape} != I shape {I.shape}")


@dataclass
class Ending:
    """How and when each option ended.

    tau          (n,) int   close at which the option ends, 1..N
    knocked_out  (n,) bool  ended because I_tau >= B (pays nothing)
    exercised    (n,) bool  exercised at tau, early or automatically at N in the money
    Neither flag set: alive and out of the money at N (pays nothing).
    """
    tau: np.ndarray
    knocked_out: np.ndarray
    exercised: np.ndarray

    def __post_init__(self) -> None:
        if np.any(self.knocked_out & self.exercised):
            raise ValueError("an option cannot be both knocked out and exercised")
        if np.any(self.tau < 1):
            raise ValueError("tau must be >= 1")

    def alive(self, t: int) -> np.ndarray:
        """True where the option is still alive after close t (t < tau)."""
        return t < self.tau


@dataclass
class AccountResult:
    """Per-path outcome of the handout's account recursion (src/engine.py).

    W            final balance in trade-date dollars, V_N / G_N
    C            sum of trading costs, undiscounted (the handout's C)
    C_disc       sum of trading costs discounted to t = 0 with the cash index
    payoff       (K - I_tau)^+ paid at tau (0 after a knock-out or out of the money)
    payoff_disc  payoff / G_tau
    gains_disc   discounted hedging gains: W - P + payoff_disc + C_disc
                 (mean zero under the no-risk-premia dynamics; test it)
    """
    W: np.ndarray
    C: np.ndarray
    C_disc: np.ndarray
    payoff: np.ndarray
    payoff_disc: np.ndarray
    gains_disc: np.ndarray


@dataclass(frozen=True)
class GarchParams:
    """GJR-GARCH(1,1) on daily simple total returns, fit by src/models.py.

    Variance recursion: s2_t = omega + (alpha + asym * 1{e_{t-1} < 0}) * e_{t-1}^2 + beta * s2_{t-1},
    with e the return shock in decimal and s = sigma per trading day.
    nu is the Student-t degrees of freedom (np.inf for normal innovations).
    sigma1 is the conditional daily volatility for the first step after the fit's last close,
    known at that close; for forward paths the fit ends 19 Nov 2026.
    """
    omega: float
    alpha: float
    asym: float
    beta: float
    nu: float
    sigma1: float
    fit_start: str
    fit_end: str
    mu_fit: float = 0.0  # fitted mean return, for reporting only; simulations replace it


class HedgeTarget(Protocol):
    """Model sensitivities a policy aims at (src/lattice.py provides one)."""

    def opt_delta(self, t: int, I: np.ndarray, sigma: np.ndarray | None) -> np.ndarray:
        """dV/dI of the long put at close t for each path (<= 0)."""
        ...

    def opt_gamma(self, t: int, I: np.ndarray, sigma: np.ndarray | None) -> np.ndarray:
        """d2V/dI2 of the long put at close t for each path."""
        ...


class Policy(Protocol):
    """A hedge rule (src/policies.py). Returns H of shape (N+1, n).

    H[t] may use only paths data up to and including close t. H[t] = 0 for t >= tau: the
    trade at tau closes the position. The engine raises if either rule is broken.
    """
    name: str

    def positions(self, paths: Paths, ending: Ending, target: HedgeTarget) -> np.ndarray:
        ...


class ExerciseRule(Protocol):
    """The holder's rule (src/exercise.py). Uses only data up to each close.

    Knock-out is checked from t = 1 on: the first close with I_t >= B ends the option.
    """
    name: str

    def end(self, paths: Paths, B: float, K: float) -> Ending:
        ...
