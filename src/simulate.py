"""Forward path simulator under the no-risk-premia drift condition (TASKS.md, T5).

Model. At each close t = 1..N, on every path,

    I_t + dist_t = I_{t-1} * growth_t * (1 + sigma_{t-1} z_t),   dist_t = q_t * I_{t-1},

so I_t = I_{t-1} * (growth_t * (1 + sigma_{t-1} z_t) - q_t). This is the gross-return form in
AGENTS.md ("Imposing the drift condition"). z_t has mean 0 and variance 1 (a Student-t with nu
degrees of freedom scaled to unit variance, or a standard normal when nu is infinite), so
E_{t-1}[I_t + dist_t] = growth_t * I_{t-1} holds exactly whatever sigma_{t-1} is.

Notation follows src/interfaces.py: Paths.sigma[t] is the conditional daily volatility for the
step from close t to close t+1, known at close t. So the shock that moves the fund from t-1 to
t is sigma[t-1] * z_t.

Step lengths. The drift uses calendar time: growth_t = exp(r * (u_t - u_{t-1})), so a Friday to
Monday step earns three days of interest. Volatility is per trading step: the return models are
fit on trading-day returns, whose weekend and holiday returns already span the longer gap, so
every step, whatever its calendar length, uses the model's one-step volatility, and the
GJR-GARCH variance is updated once per step. This is the choice AGENTS.md asks us to log.

Choice of vol. `vol` is either
  - a float: constant daily sigma (decimal per trading day) with normal innovations, or
  - a GarchParams: GJR-GARCH(1,1) with standardized Student-t innovations (normal if nu is
    np.inf). sigma[0] = params.sigma1, and after each step
        s2_t = omega + (alpha + asym * 1{e_t < 0}) * e_t^2 + beta * s2_{t-1},
    with e_t = sigma[t-1] * z_t. The simple total return is growth_t * (1 + e_t) - 1, so its
    deviation from the conditional mean is growth_t * e_t; we feed e_t itself, which differs
    from that deviation by the factor growth_t (at most about 1.0004, on a long weekend).
    Assumption to confirm with T4: the fit's shock is the return minus mu_fit, which matches
    e_t to this order.

Bad draws. The level would be zero or negative when growth_t * (1 + sigma z_t) <= q_t. That
covers every draw with 1 + sigma z_t <= 0 (since growth > 0 and q >= 0), plus the even rarer
draws whose return is positive but smaller than the distribution. Each such draw is counted
in SimInfo and then rejected and redrawn from a separate generator spawned from `rng`, until
the level is positive (at most `max_redraw_rounds` rounds, after which we raise). The main
stream therefore always draws exactly n innovations per step, so two volatility specs with
the same nu share their innovations (common random numbers). Rejection truncates the far
left tail and so biases the step mean upward by at most the truncated tail mass times its
mean shortfall; with daily sigma near 0.01 to 0.03 a bad draw needs z below about -30, which
should essentially never happen. Under GJR-GARCH-t it can still happen on rare paths where a
run of large negative shocks drives sigma above 0.2 a day (tests/test_simulate.py found one
bad draw in 5 million with illustrative parameters). Callers should log SimInfo.n_bad and
SimInfo.n_nonpositive_level for every path set.

Seeds. Pass a generator from src.config.rng(purpose, fund). The same call gives the same
paths: the simulator uses only that generator and a child spawned from it at the start.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import CONTRACT
from src.interfaces import ContractCalendar, GarchParams, Paths

I0 = float(CONTRACT["I0"])  # reference level at t = 0 (config.toml)


@dataclass(frozen=True)
class SimInfo:
    """Diagnostics from one call to simulate_paths_with_info.

    n_bad               draws with 1 + sigma z <= 0 (the count AGENTS.md asks for)
    n_nonpositive_level draws that would give I_t <= 0, i.e. growth (1 + sigma z) <= q;
                        includes every draw in n_bad. All of these were redrawn.
                        Both counts cover the first draw at each (t, path), on the main
                        stream; a redraw that is itself bad is redrawn again but not
                        counted again (n_redraw_rounds shows how many rounds were needed).
    bad_steps           close indices t at which at least one draw was redrawn
    n_redraw_rounds     largest number of redraw rounds needed at any step
    n_draws             total innovations drawn on the main stream, N * n
    model               "constant" or "gjr-garch-t"
    nu                  degrees of freedom used (np.inf for normal)
    """
    n_bad: int
    n_nonpositive_level: int
    bad_steps: tuple[int, ...]
    n_redraw_rounds: int
    n_draws: int
    model: str
    nu: float

    @property
    def bad_fraction(self) -> float:
        return self.n_nonpositive_level / self.n_draws if self.n_draws else 0.0


def standardized_t(rng: np.random.Generator, nu: float, size) -> np.ndarray:
    """Draws with mean 0 and variance 1: Student-t(nu) times sqrt((nu - 2) / nu), or N(0, 1)
    when nu is infinite. Requires nu > 2."""
    if np.isinf(nu):
        return rng.standard_normal(size)
    if not nu > 2:
        raise ValueError(f"nu must be > 2 for a unit-variance t; got {nu}")
    return rng.standard_t(nu, size) * np.sqrt((nu - 2.0) / nu)


def garch_next_variance(p: GarchParams, s2_prev: np.ndarray, e: np.ndarray) -> np.ndarray:
    """One step of the GJR-GARCH(1,1) recursion in src/interfaces.GarchParams:
    s2_t = omega + (alpha + asym * 1{e < 0}) * e^2 + beta * s2_prev."""
    e = np.asarray(e, dtype=float)
    return p.omega + (p.alpha + p.asym * (e < 0)) * e * e + p.beta * s2_prev


def _check_garch(p: GarchParams) -> None:
    if not p.omega > 0:
        raise ValueError(f"omega must be > 0; got {p.omega}")
    if p.alpha < 0 or p.beta < 0 or p.alpha + p.asym < 0:
        raise ValueError("need alpha >= 0, beta >= 0 and alpha + asym >= 0 for a positive variance")
    if not p.sigma1 > 0:
        raise ValueError(f"sigma1 must be > 0; got {p.sigma1}")
    if not (np.isinf(p.nu) or p.nu > 2):
        raise ValueError(f"nu must be > 2 or np.inf; got {p.nu}")


def _q_matrix(q_sched, N: int, n: int) -> np.ndarray:
    q = np.asarray(q_sched, dtype=float)
    if q.ndim == 0:
        raise ValueError("q_sched must be an array of shape (N+1,) or (N+1, n), not a scalar")
    if q.shape not in {(N + 1,), (N + 1, n)}:
        raise ValueError(f"q_sched must have shape ({N + 1},) or ({N + 1}, {n}); got {q.shape}")
    if np.any(q[0] != 0):
        raise ValueError("q_sched[0] must be 0: no distribution is credited at the trade date")
    if np.any(q < 0) or np.any(q >= 1) or np.any(~np.isfinite(q)):
        raise ValueError("q_sched must be finite and in [0, 1)")
    return q if q.ndim == 2 else q[:, None]


def simulate_paths_with_info(
    n: int,
    cal: ContractCalendar,
    r: float,
    q_sched,
    vol: float | GarchParams,
    rng: np.random.Generator,
    max_redraw_rounds: int = 100,
) -> tuple[Paths, SimInfo]:
    """Simulate n forward paths on calendar `cal`; return (Paths, SimInfo).

    n        number of paths
    cal      contract calendar; growth_t = exp(r * cal.dt[t])
    r        continuously compounded short rate per year
    q_sched  per-close distribution yield, shape (N+1,) or (N+1, n), q_sched[0] = 0;
             dist_t = q_sched[t] * I_{t-1}
    vol      float: constant daily sigma, normal innovations.
             GarchParams: GJR-GARCH(1,1)-t started at sigma1 (see the module docstring).
    rng      generator from src.config.rng(...); the same generator state gives the same paths

    See the module docstring for the step-length treatment and the handling of bad draws.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    N = cal.N
    q = _q_matrix(q_sched, N, n)
    growth = np.exp(r * cal.dt)
    growth[0] = 1.0

    if isinstance(vol, GarchParams):
        _check_garch(vol)
        garch, nu, model = vol, float(vol.nu), "gjr-garch-t"
        s0 = float(vol.sigma1)
    else:
        s0 = float(vol)
        if not (np.isfinite(s0) and s0 > 0):
            raise ValueError(f"constant vol must be a positive daily sigma; got {vol}")
        garch, nu, model = None, np.inf, "constant"

    redraw_rng = rng.spawn(1)[0]

    I = np.empty((N + 1, n))
    dist = np.zeros((N + 1, n))
    sigma = np.empty((N + 1, n))
    I[0] = I0
    sigma[0] = s0

    n_bad = n_nonpos = rounds_max = 0
    bad_steps: list[int] = []

    for t in range(1, N + 1):
        s = sigma[t - 1]
        qt = q[t]
        z = standardized_t(rng, nu, n)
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
                    raise RuntimeError(
                        f"step {t}: {idx.size} draws still give I <= 0 after {max_redraw_rounds} "
                        "redraw rounds; the volatility is too high for this return form")
                z[idx] = standardized_t(redraw_rng, nu, idx.size)
                q_idx = qt if np.ndim(qt) == 0 or qt.size == 1 else qt[idx]
                ok = growth[t] * (1.0 + s[idx] * z[idx]) - q_idx > 0.0
                idx = idx[~ok]
            rounds_max = max(rounds_max, rounds)
            gross = growth[t] * (1.0 + s * z)
        d = qt * I[t - 1]
        dist[t] = d
        I[t] = I[t - 1] * gross - d

        if garch is None:
            sigma[t] = s0
        else:
            e = s * z
            sigma[t] = np.sqrt(garch_next_variance(garch, s * s, e))

    paths = Paths(I=I, dist=dist, growth=growth, sigma=sigma, cal=cal)
    info = SimInfo(n_bad=n_bad, n_nonpositive_level=n_nonpos, bad_steps=tuple(bad_steps),
                   n_redraw_rounds=rounds_max, n_draws=N * n, model=model, nu=nu)
    return paths, info


def simulate_paths(
    n: int,
    cal: ContractCalendar,
    r: float,
    q_sched,
    vol: float | GarchParams,
    rng: np.random.Generator,
) -> Paths:
    """simulate_paths_with_info without the diagnostics. Prefer the _with_info version in
    scripts so the bad-draw count can be logged."""
    return simulate_paths_with_info(n, cal, r, q_sched, vol, rng)[0]
