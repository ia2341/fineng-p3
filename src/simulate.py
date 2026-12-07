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
  - an FHSVol: filtered historical simulation (FHS). The same GJR-GARCH(1,1) recursion with the
    fund's fitted parameters, started at params.sigma1, but z_t is drawn i.i.d. with
    replacement from the fund's standardized residuals over the fit window (the GJR-t filter's
    (r - mu_fit) / s, demeaned and rescaled to mean 0 and variance 1 exactly, population
    moments). This is the one-step model scored as fhs_gjr_t on the 2021 to 2026 holdout
    (src.models.forecast_from_fit(..., fhs=True), scripts/03_fit_returns.py). Indices come
    from rng.integers(0, m, n), one call per step on the main stream; redraws use the spawned
    generator, as for the t. Because the bootstrap distribution has mean 0 and variance 1,
    the drift condition holds exactly in expectation, as it does for the t.
    Variance dynamics: with i.i.d. z the expected variance follows
        E[s2_{t+1} | s2_t] = omega + phi s2_t,  phi = alpha + asym * E[z^2 1{z<0}] + beta.
    The t is symmetric, so E[z^2 1{z<0}] = 1/2 and phi is the fit's persistence. The equity
    funds' residuals are skewed to the left (E[z^2 1{z<0}] = 0.566 for VTI, 0.545 for XLK), so
    i.i.d. resampling raises phi above the fit's (FHSVol.persistence). FHSVol.asym_scale,
    set by fhs_vol(..., match_persistence=True), scales asym in the simulated recursion so
    that phi equals alpha + asym/2 + beta. DECISIONS.md, 2026-12-07, has the numbers.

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
SimInfo.n_nonpositive_level for every path set. Under FHS the residuals are bounded, so a bad
draw needs sigma_{t-1} above FHSVol.bad_sigma = 1 / |min z| (0.139 a day for VTI, 0.129 for GLD,
0.155 for XLK); a redraw is another residual from the same set.

Seeds. Pass a generator from src.config.rng(purpose, fund). The same call gives the same
paths: the simulator uses only that generator and a child spawned from it at the start.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import data as _data
from src import models as _models
from src.config import CFG, CONTRACT, CUTOFF, PATHS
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
    model               "constant", "gjr-garch-t" or "fhs"
    nu                  degrees of freedom of the t innovations (np.inf for normal). For "fhs"
                        it is nan: the innovations are bootstrap draws from the residual set,
                        not a parametric distribution. The filter's own nu (the t fit that
                        produced the residuals) is FHSVol.params.nu. nan != nan, so compare
                        two SimInfo from FHS runs field by field, with math.isnan for nu.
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


# --------------------------------------------------------------------------------------
# Filtered historical simulation (FHS)
# --------------------------------------------------------------------------------------

FHS_MODELS = ("gjr_t", "garch_t", "gjr_normal")   # GARCH-type fits in garch_fits.csv
FHS_MIN_RESID = 250        # fewest residuals accepted (src.models fits need 250 returns too)
STD_TOL = 1e-12            # |mean| and |variance - 1| of a standardized residual set


def standardize_residuals(z) -> tuple[np.ndarray, float, float]:
    """(z - mean) / sd with population moments (ddof = 0), as forecast_from_fit(fhs=True)
    does for the holdout. Returns (standardized copy, raw mean, raw sd). Afterwards the set
    has mean 0 and variance 1 to about 1e-16."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or z.size < 2 or not np.all(np.isfinite(z)):
        raise ValueError("residuals must be a finite 1-D array with at least 2 values")
    mean = float(z.mean())
    sd = float(z.std())
    if not sd > 0:
        raise ValueError("residuals have zero spread")
    return (z - mean) / sd, mean, sd


@dataclass(frozen=True, eq=False)
class FHSVol:
    """Volatility spec for filtered historical simulation; pass it as `vol` to simulate_paths.

    params      GarchParams of the GJR-GARCH fit whose filter produced the residuals
                (src.models.load_garch_params). The simulation starts at params.sigma1 and runs
                the same recursion, with asym multiplied by asym_scale.
    resid       standardized residuals, 1-D, mean 0 and variance 1 (population) to STD_TOL.
                Stored as a read-only copy. Draws are i.i.d. with replacement from this set.
    fund, model, window   where the residuals came from (window as in config.toml [returns])
    fit_start, fit_end    dates of the first and last return in the residual set
                          (default: params.fit_start, params.fit_end)
    count       number of residuals (default: resid.size; must equal it)
    raw_mean, raw_sd      mean and population SD of the residuals before standardizing
    asym_scale  1.0 (default) runs the fitted recursion unchanged. fhs_vol(...,
                match_persistence=True) sets 0.5 / E[z^2 1{z<0}] so that the persistence under
                i.i.d. draws, alpha + asym * asym_scale * E[z^2 1{z<0}] + beta, equals the
                fit's alpha + asym/2 + beta.
    """
    params: GarchParams
    resid: np.ndarray
    fund: str | None = None
    model: str = "gjr_t"
    window: str | None = None
    fit_start: str = ""
    fit_end: str = ""
    count: int = 0
    raw_mean: float = float("nan")
    raw_sd: float = float("nan")
    asym_scale: float = 1.0

    def __post_init__(self) -> None:
        z = np.array(self.resid, dtype=float)          # own copy
        if z.ndim != 1:
            raise ValueError(f"resid must be 1-D; got shape {z.shape}")
        if z.size < FHS_MIN_RESID:
            raise ValueError(f"need at least {FHS_MIN_RESID} residuals; got {z.size}")
        if not np.all(np.isfinite(z)):
            raise ValueError("resid must be finite")
        mean, var = float(z.mean()), float(z.var())
        if abs(mean) > STD_TOL or abs(var - 1.0) > STD_TOL:
            raise ValueError(f"resid must have mean 0 and variance 1 (population) to {STD_TOL}; "
                             f"got mean {mean:.3e}, variance {var:.15f}. Use standardize_residuals.")
        z.setflags(write=False)
        object.__setattr__(self, "resid", z)
        if self.count and self.count != z.size:
            raise ValueError(f"count = {self.count} but resid has {z.size} values")
        object.__setattr__(self, "count", int(z.size))
        if not self.fit_start:
            object.__setattr__(self, "fit_start", str(self.params.fit_start))
        if not self.fit_end:
            object.__setattr__(self, "fit_end", str(self.params.fit_end))
        if not (np.isfinite(self.asym_scale) and self.asym_scale > 0):
            raise ValueError(f"asym_scale must be positive; got {self.asym_scale}")
        _check_garch(self.sim_params)

    @classmethod
    def from_residuals(cls, params: GarchParams, z_raw, **facts) -> "FHSVol":
        """Standardize raw residuals (standardize_residuals) and record their raw moments."""
        z, mean, sd = standardize_residuals(z_raw)
        return cls(params=params, resid=z, raw_mean=mean, raw_sd=sd, **facts)

    @property
    def sim_params(self) -> GarchParams:
        """The recursion the simulator runs: params with asym times asym_scale."""
        if self.asym_scale == 1.0:
            return self.params
        return dataclasses.replace(self.params, asym=self.params.asym * self.asym_scale)

    @property
    def left_moment(self) -> float:
        """E[z^2 1{z<0}] under the bootstrap (1/2 for any symmetric z)."""
        z = self.resid
        return float(np.mean(z * z * (z < 0)))

    @property
    def persistence(self) -> float:
        """phi in E[s2_{t+1} | s2_t] = omega + phi s2_t under i.i.d. draws from resid."""
        p = self.sim_params
        return p.alpha + p.asym * self.left_moment + p.beta

    @property
    def fitted_persistence(self) -> float:
        """alpha + asym/2 + beta of the fit, the persistence under its symmetric t."""
        p = self.params
        return p.alpha + p.asym / 2 + p.beta

    @property
    def bad_sigma(self) -> float:
        """Daily sigma above which some residual gives 1 + sigma z <= 0: 1 / |min z|."""
        zmin = float(self.resid.min())
        return 1.0 / abs(zmin) if zmin < 0 else float("inf")

    def describe(self) -> dict:
        """Facts for run records and tables."""
        z = self.resid
        return {"fund": self.fund, "model": self.model, "window": self.window,
                "fit_start": self.fit_start, "fit_end": self.fit_end, "count": self.count,
                "raw_mean": self.raw_mean, "raw_sd": self.raw_sd, "z_min": float(z.min()),
                "z_max": float(z.max()), "left_moment": self.left_moment,
                "asym_scale": self.asym_scale, "persistence": self.persistence,
                "fitted_persistence": self.fitted_persistence, "bad_sigma": self.bad_sigma,
                "sigma1": float(self.params.sigma1)}


def _table_n(fund_name: str, model: str, window: str) -> int:
    """Number of returns behind a fit, from outputs/tables/garch_fits.csv."""
    tab = pd.read_csv(PATHS["tables"] / "garch_fits.csv")
    row = tab[(tab["fund"] == fund_name) & (tab["model"] == model) & (tab["window"] == window)]
    if len(row) != 1:
        raise KeyError(f"no unique row for {fund_name}, {model}, {window} in garch_fits.csv")
    return int(row.iloc[0]["n"])


def standardized_residual_set(fund_name: str, *, model: str = "gjr_t", window: str | None = None,
                              params: GarchParams | None = None, standardize: bool = True,
                              ) -> tuple[np.ndarray, np.ndarray, dict]:
    """The fund's GJR filter residuals over its fit window: (dates, z, info).

    params None: the fit in outputs/tables/garch_fits.csv for (fund, model, window), read by
    src.models.load_garch_params; window None is the fund's window in config.toml [returns].
    Otherwise the given params (for example a refit), and model and window are only labels.

    Returns, for every daily total return r_t of src.data.load_fund (the returns
    scripts/03_fit_returns.py fits on) dated from params.fit_start to params.fit_end:
      dates  np.ndarray of datetime64[D], the return dates in order
      z      src.models.standardized_residuals(params, r): (r - mu_fit) / s with s the GJR
             filter's conditional SD (backcast start, frozen parameters). With
             standardize=True (default) then demeaned and divided by their population SD, as
             forecast_from_fit(fhs=True) does for the holdout; standardize=False returns
             the raw residuals.
      info   fund, model, window, source, fit_start, fit_end, count, raw_mean, raw_sd
             (population), z_min and z_max (of the returned z), sigma1_params and
             sigma1_filter (the filter's forecast after the last return), standardized, and
             params (the GarchParams used).

    Raises if any return after the information cutoff (19 Nov 2026) or after params.fit_end
    would enter, if the window's first or last return date differs from the fit's, or (params
    from the table) if the count differs from the fit's n or the filter's forecast differs from
    params.sigma1 by more than 1e-8 relative.
    """
    from_table = params is None
    if from_table:
        if model not in FHS_MODELS:
            raise ValueError(f"FHS needs a GARCH-type fit, one of {FHS_MODELS}; got {model!r}")
        window = window or CFG["returns"]["window"][fund_name]
        params = _models.load_garch_params(fund_name, model, window)
    start, end = pd.Timestamp(params.fit_start), pd.Timestamp(params.fit_end)
    cutoff = pd.Timestamp(CUTOFF)
    if end > cutoff:
        raise ValueError(f"fit ends {end.date()}, after the information cutoff {CUTOFF}")

    df = _data.load_fund(fund_name)
    assert df["date"].max() <= cutoff, "a return after the information cutoff was loaded"
    w = df[(df["date"] >= start) & (df["date"] <= end)].dropna(subset=["total_ret"])
    if w.empty:
        raise ValueError(f"{fund_name}: no returns from {start.date()} to {end.date()}")
    if w["date"].iloc[0] != start or w["date"].iloc[-1] != end:
        raise ValueError(f"{fund_name}: returns run {w['date'].iloc[0].date()} to "
                         f"{w['date'].iloc[-1].date()}, the fit {start.date()} to {end.date()}")
    dates = w["date"].to_numpy().astype("datetime64[D]")
    assert dates.max() <= np.datetime64(CUTOFF, "D") and dates.max() <= np.datetime64(end.date(), "D")
    r = w["total_ret"].to_numpy(float)

    z_raw = _models.standardized_residuals(params, r)
    _, s_next = _models.filter_variance(params, r)
    if z_raw.size != dates.size:
        raise AssertionError("residual count differs from the number of returns in the window")
    if from_table:
        n_fit = _table_n(fund_name, model, window)
        if z_raw.size != n_fit:
            raise AssertionError(f"{fund_name}: {z_raw.size} residuals but the fit used {n_fit} returns")
        if abs(s_next / params.sigma1 - 1.0) > 1e-8:
            raise AssertionError(f"{fund_name}: filter forecast {s_next:.10f} differs from the fit's "
                                 f"sigma1 {params.sigma1:.10f}")
    if standardize:
        z, mean, sd = standardize_residuals(z_raw)
    else:
        z, mean, sd = z_raw, float(z_raw.mean()), float(z_raw.std())
    info = {"fund": fund_name, "model": model, "window": window,
            "source": "garch_fits.csv" if from_table else "params given",
            "fit_start": str(start.date()), "fit_end": str(end.date()), "count": int(z.size),
            "raw_mean": mean, "raw_sd": sd, "z_min": float(z.min()), "z_max": float(z.max()),
            "sigma1_params": float(params.sigma1), "sigma1_filter": float(s_next),
            "standardized": bool(standardize), "params": params}
    return dates, z, info


def fhs_vol(fund_name: str, *, model: str = "gjr_t", window: str | None = None,
            params: GarchParams | None = None, match_persistence: bool = False) -> FHSVol:
    """FHSVol for one fund: the confirmed GJR-GARCH-t full-history fit (by default) and its
    standardized residuals through 19 Nov 2026 (standardized_residual_set).

    match_persistence=False (default) runs the fitted recursion unchanged. True scales asym
    in the simulated recursion by 0.5 / E[z^2 1{z<0}] so that the expected variance path
    under i.i.d. draws is the GJR-t fit's (see the module docstring and DECISIONS.md).
    """
    _, z, info = standardized_residual_set(fund_name, model=model, window=window, params=params)
    p = info["params"]
    scale = 1.0
    if match_persistence and p.asym != 0.0:
        left = float(np.mean(z * z * (z < 0)))
        scale = 0.5 / left
    return FHSVol(params=p, resid=z, fund=fund_name, model=model, window=info["window"],
                  fit_start=info["fit_start"], fit_end=info["fit_end"], count=info["count"],
                  raw_mean=info["raw_mean"], raw_sd=info["raw_sd"], asym_scale=scale)


def simulate_paths_with_info(
    n: int,
    cal: ContractCalendar,
    r: float,
    q_sched,
    vol: float | GarchParams | FHSVol,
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
             FHSVol: the same recursion (vol.sim_params) started at vol.params.sigma1, with z
             drawn i.i.d. from vol.resid by rng.integers(0, len(vol.resid), n) at each step.
    rng      generator from src.config.rng(...); the same generator state gives the same paths

    See the module docstring for the step-length treatment and the handling of bad draws.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    N = cal.N
    q = _q_matrix(q_sched, N, n)
    growth = np.exp(r * cal.dt)
    growth[0] = 1.0

    if isinstance(vol, FHSVol):
        garch, nu, model = vol.sim_params, np.nan, "fhs"
        _check_garch(garch)
        s0 = float(garch.sigma1)
        resid = vol.resid
        m = resid.size

        def draw(gen: np.random.Generator, size: int) -> np.ndarray:
            return resid[gen.integers(0, m, size)]
    elif isinstance(vol, GarchParams):
        _check_garch(vol)
        garch, nu, model = vol, float(vol.nu), "gjr-garch-t"
        s0 = float(vol.sigma1)
    else:
        s0 = float(vol)
        if not (np.isfinite(s0) and s0 > 0):
            raise ValueError(f"constant vol must be a positive daily sigma; got {vol}")
        garch, nu, model = None, np.inf, "constant"
    if model != "fhs":
        def draw(gen: np.random.Generator, size: int) -> np.ndarray:
            return standardized_t(gen, nu, size)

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
        z = draw(rng, n)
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
                z[idx] = draw(redraw_rng, idx.size)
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
    vol: float | GarchParams | FHSVol,
    rng: np.random.Generator,
) -> Paths:
    """simulate_paths_with_info without the diagnostics. Prefer the _with_info version in
    scripts so the bad-draw count can be logged."""
    return simulate_paths_with_info(n, cal, r, q_sched, vol, rng)[0]
