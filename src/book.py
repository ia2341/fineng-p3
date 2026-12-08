"""Joint paths for the book of three (T16, first stage: the joint innovation model).

    joint_residuals(funds=None, *, record=None) -> JointResiduals
        each fund's GJR-GARCH-t standardized residuals on the dates all three funds have a return
    copula_corr(z, estimator)                    copula correlation from residuals (rank based)
    coexceedance(z, p, tail) / gauss_copula_coexceedance(rho, p, tail)
        how often two funds' residuals are both in a tail, in the data and under a Gaussian copula
    gauss_copula_loglik(x, corr), t_copula_loglik(u, corr, nu)   copula log densities
    fit_joint_model(kind=None, *, residuals=None, estimator=None, window=None) -> JointModel
    draw_innovations(model, n, rng, nu)          (n, k) unit-variance innovation vectors
    normal_to_std_t(x, nu)                       quantile transform from N(0, 1) to the unit-variance t
    simulate_book_paths(n, cal, r, q_scheds, params, rng, model="gauss_copula_t")
        -> (dict[str, Paths], BookSimInfo)
    forward_inputs(scale=1.0) / book_paths(n, rng, model=None, *, scale=1.0)
        the forward contract's calendar, rate, distribution schedules and GARCH parameters, and
        joint paths built from them

Added for T16's hedge stage:
    t_to_std_t(x, nu_src, nu), fit_t_copula_nu(u, corr), t_copula_tail_dependence(rho, nu),
    t_copula_coexceedance(rho, nu, p, tail), t_copula_model(corr, nu)
        the Student-t copula ("t_copula_t": each fund's own unit-variance t marginal joined by a
        t copula with correlation from Kendall's tau and nu by maximum likelihood)
    penalty_shape(corr, scales), solve_close(prev, target, D, Q, cost, alive)
        one close of the book hedge: min e' P e + sum_i c I_i |h_i - h_prev_i|, P = D Q D, by
        coordinate descent with a soft threshold per fund and an exact active-set step
    book_inputs(...), BookBand(funds, corr, scales, k_target, vol),
    AnchoredBookBand(funds, corr, lam, k_target, vol, specs), band_half_width(spec, I, gamma),
    hedge_target_inputs(specs, params)
        the book hedges across the three funds; positions(paths, endings, targets) -> {fund: H}

Step. Each fund follows the step of src/simulate.py (DECISIONS.md, 2026-12-05, path simulator):

    I_t + dist_t = I_{t-1} * growth_t * (1 + sigma_{t-1} z_t),   dist_t = q_t * I_{t-1},

with its own GJR-GARCH-t parameters (src.models.load_garch_params) and distribution schedule
(src.distributions.q_schedule), sigma[0] = params.sigma1, and the variance updated once per
close with e_t = sigma_{t-1} z_t (src.simulate.garch_next_variance). Every z_t has mean 0 and
variance 1, so E_{t-1}[I_t + dist_t] = growth_t I_{t-1} holds for each fund on every path.
Only the joint law of the vector (z_VTI, z_GLD, z_XLK)_t is new here; vectors are independent
across closes.

Joint models (config.toml [book] joint_model):
- "gauss_copula_t": x_t ~ N(0, R), z_{f,t} = G_f^{-1}(Phi(x_{f,t})), with G_f the unit-variance
  Student-t of the fund's fitted nu. Each fund's innovations are then iid unit-variance t(nu_f),
  the same law as src.simulate.simulate_paths draws, so each fund's paths have the law of T5's
  single-fund GJR-GARCH-t paths and the book's marginals agree with the per-fund P*. R is the
  correlation of the normal scores Phi^{-1}(rank / (m + 1)) of the residuals on common dates
  (estimator "normal_scores"), or 2 sin(pi rho_s / 6) from Spearman's rho ("spearman"), or
  sin(pi tau / 2) from Kendall's tau ("kendall").
- "common_date_bootstrap": z_t is a whole row of the residual matrix on common dates, drawn
  uniformly with replacement, after each fund's column is standardized to mean 0 and variance 1
  over those rows (so the bootstrap law has exactly mean 0 and variance 1). The rows keep the
  data's joint extremes; each fund's marginal is then its empirical residual distribution on
  common dates (filtered historical simulation), not the t.
- "t_copula_t" (T16 hedge stage): x_t = y_t sqrt(nu_c / W_t), y_t ~ N(0, R), W_t ~ chi2(nu_c),
  z_{f,t} = G_f^{-1}(T_{nu_c}(x_{f,t})). The marginals are again each fund's unit-variance t, so
  the drift condition and the per-fund law are as under the Gaussian copula; the copula adds
  tail dependence 2 t_{nu_c+1}(-sqrt((nu_c+1)(1-rho)/(1+rho))). R is sin(pi tau / 2) from
  Kendall's tau, nu_c the maximum-likelihood value with R held (fit_t_copula_nu).
- "empirical_copula_t" (a diagnostic between the two): whole rows of the residuals' ranks,
  each mapped to the fund's unit-variance t, z_f = G_f^{-1}(rank / (m + 1)), then standardized
  by column as above. It keeps the data's dependence and gives each fund a t marginal cut at
  the sample's extreme quantiles (|z| up to 5.1 to 6.3), so comparing it with gauss_copula_t
  measures the dependence model alone, and with common_date_bootstrap the marginals alone.

G_f^{-1}(Phi(x)) is evaluated by cubic Hermite interpolation on a grid of x with the exact
derivative, and exactly (scipy.special.stdtrit) outside the grid; it agrees with the exact
transform to about 1e-10 relative (tests/test_book.py) and is about five times faster.

Bad draws. A vector that would make any fund's level zero or negative (growth (1 + sigma z) <= q)
is counted, per fund, and the whole vector for that path is redrawn from a generator spawned
from `rng` at the start, so the dependence between funds is kept. The main stream draws exactly
n vectors per close, so the same generator state gives the same paths.

Information. Residuals come from src.data.load_fund (cut at 19 Nov 2026 by src.data_io) and the
parameters fit through 19 Nov 2026 (outputs/tables/garch_fits.csv). joint_residuals asserts both.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import special, stats

from src.config import CFG, CONTRACT, CUTOFF, FUNDS
from src.interfaces import ContractCalendar, GarchParams, Paths
from src.simulate import I0, _check_garch, _q_matrix, garch_next_variance

SETTINGS: dict = CFG["book"]
MODELS = ("gauss_copula_t", "common_date_bootstrap", "empirical_copula_t", "t_copula_t")
ESTIMATORS = ("normal_scores", "spearman", "kendall", "pearson")
WINDOWS = ("full", "recent")
TAILS = ("lower", "upper", "opposite")

# The residual check in joint_residuals: a fit in percent read as decimal (or the reverse)
# would give a residual variance near 1e4 or 1e-4, far outside these bounds.
RESID_VAR_BOUNDS = (0.8, 1.25)
RESID_MEAN_MAX = 0.1


def _setting(name: str, value=None):
    return SETTINGS[name] if value is None else value


# --------------------------------------------------------------------------------------
# residuals on common dates
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class JointResiduals:
    """Standardized residuals of each fund's GJR-GARCH-t fit on the dates all funds have a return.

    funds   fund names, the column order of z
    dates   (m,) datetime64[D], increasing
    z       (m, k) residuals (r_t - mu_fit) / s_t, each from its own fund's filter
    params  the GarchParams behind each column
    spans   per fund: first and last date of its fit window and its number of returns
    """
    funds: tuple[str, ...]
    dates: np.ndarray
    z: np.ndarray
    params: dict
    spans: dict = field(default_factory=dict)

    @property
    def m(self) -> int:
        return len(self.dates)

    @property
    def first_date(self) -> str:
        return str(self.dates[0])

    @property
    def last_date(self) -> str:
        return str(self.dates[-1])

    def between(self, start=None, end=None) -> "JointResiduals":
        """Rows with start < date <= end (either bound may be None)."""
        keep = np.ones(self.m, dtype=bool)
        if start is not None:
            keep &= self.dates > np.datetime64(pd.Timestamp(start).date(), "D")
        if end is not None:
            keep &= self.dates <= np.datetime64(pd.Timestamp(end).date(), "D")
        if not keep.any():
            raise ValueError(f"no common dates in ({start}, {end}]")
        return JointResiduals(self.funds, self.dates[keep], self.z[keep], self.params, self.spans)

    def window(self, name: str | None = None, *, end=None, recent_years: int | None = None
               ) -> "JointResiduals":
        """'full': every common date up to end (default: the last date). 'recent': the last
        recent_years years before end (config.toml [book] recent_years), i.e. dates after
        end minus recent_years years."""
        name = _setting("corr_window", name)
        end_ts = pd.Timestamp(self.last_date if end is None else end)
        if name == "full":
            return self.between(None, end_ts)
        if name == "recent":
            years = int(_setting("recent_years", recent_years))
            return self.between(end_ts - pd.DateOffset(years=years), end_ts)
        raise ValueError(f"unknown window {name!r}; expected one of {WINDOWS}")


def _fund_residuals(f: str, params: GarchParams, record=None) -> tuple[pd.Series, dict]:
    from src.data import load_fund
    from src.models import standardized_residuals
    df = load_fund(f, record=record)
    r = df.set_index("date")["total_ret"].dropna()
    r = r[(r.index >= pd.Timestamp(params.fit_start)) & (r.index <= pd.Timestamp(params.fit_end))]
    if r.empty:
        raise ValueError(f"{f}: no returns in the fit window {params.fit_start} to {params.fit_end}")
    if str(r.index[0].date()) != params.fit_start or str(r.index[-1].date()) != params.fit_end:
        raise ValueError(f"{f}: returns span {r.index[0].date()} to {r.index[-1].date()}, the fit "
                         f"window is {params.fit_start} to {params.fit_end}")
    z = standardized_residuals(params, r)   # decimal returns; the fit's parameters are decimal
    mean, var = float(np.mean(z)), float(np.var(z))
    if abs(mean) > RESID_MEAN_MAX or not RESID_VAR_BOUNDS[0] < var < RESID_VAR_BOUNDS[1]:
        raise ValueError(f"{f}: standardized residuals have mean {mean:.4f} and variance {var:.4f}; "
                         "check that returns and parameters are both in decimal units")
    span = {"first_date": params.fit_start, "last_date": params.fit_end, "n": int(len(r)),
            "mean": mean, "var": var}
    return pd.Series(z, index=r.index, name=f), span


def _build_residuals(funds: tuple[str, ...], record=None) -> JointResiduals:
    from src.models import load_garch_params
    params, cols, spans = {}, [], {}
    for f in funds:
        p = load_garch_params(f, CFG["returns"]["model"])
        if pd.Timestamp(p.fit_end).date() > CUTOFF:
            raise ValueError(f"{f}: parameters fit through {p.fit_end}, after the cutoff {CUTOFF}")
        s, span = _fund_residuals(f, p, record)
        params[f], spans[f] = p, span
        cols.append(s)
    Z = pd.concat(cols, axis=1, join="inner", sort=True).dropna()
    dates = Z.index.to_numpy().astype("datetime64[D]")
    assert dates.max() <= np.datetime64(CUTOFF, "D"), "information cutoff not applied"
    return JointResiduals(tuple(funds), dates, Z.to_numpy(float), params, spans)


@lru_cache(maxsize=4)
def _cached_residuals(funds: tuple[str, ...]) -> JointResiduals:
    return _build_residuals(funds)


def joint_residuals(funds=None, *, record=None) -> JointResiduals:
    """Standardized residuals of each fund's selected fit (config.toml [returns]) over its own fit
    window, kept on the dates where every fund has one (from GLD's first return, 19 Nov 2004, to
    19 Nov 2026). With record=None the result is cached; pass a RunRecord to log the data files."""
    funds = tuple(FUNDS if funds is None else funds)
    if record is not None:
        return _build_residuals(funds, record)
    return _cached_residuals(funds)


# --------------------------------------------------------------------------------------
# correlation and tail dependence
# --------------------------------------------------------------------------------------

def pseudo_obs(z: np.ndarray) -> np.ndarray:
    """rank / (m + 1) per column: the empirical copula's observations, in (0, 1)."""
    z = np.asarray(z, float)
    return stats.rankdata(z, axis=0) / (z.shape[0] + 1)


def normal_scores(z: np.ndarray) -> np.ndarray:
    """Phi^{-1}(rank / (m + 1)) per column (van der Waerden scores)."""
    return special.ndtri(pseudo_obs(z))


def _pairwise(z: np.ndarray, fn) -> np.ndarray:
    k = z.shape[1]
    out = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            out[i, j] = out[j, i] = fn(z[:, i], z[:, j])
    return out


def copula_corr(z: np.ndarray, estimator: str | None = None) -> np.ndarray:
    """Correlation matrix of a Gaussian copula fitted to the columns of z.

    normal_scores  Pearson correlation of the normal scores (the rank-based estimator that is
                   efficient for the Gaussian copula, Klaassen and Wellner 1997)
    spearman       2 sin(pi rho_s / 6), elementwise from Spearman's rho
    kendall        sin(pi tau / 2), elementwise from Kendall's tau
    pearson        Pearson correlation of z itself (for reference; not a copula estimator)
    """
    estimator = _setting("corr_estimator", estimator)
    z = np.asarray(z, float)
    if estimator == "normal_scores":
        R = np.corrcoef(normal_scores(z), rowvar=False)
    elif estimator == "spearman":
        rs = np.atleast_2d(stats.spearmanr(z).statistic)
        R = 2.0 * np.sin(np.pi * rs / 6.0)
    elif estimator == "kendall":
        R = np.sin(np.pi * _pairwise(z, lambda a, b: stats.kendalltau(a, b).statistic) / 2.0)
    elif estimator == "pearson":
        R = np.corrcoef(z, rowvar=False)
    else:
        raise ValueError(f"unknown estimator {estimator!r}; expected one of {ESTIMATORS}")
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def check_corr(R: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor of a correlation matrix; raises unless R is symmetric, has a unit
    diagonal and is positive definite."""
    R = np.asarray(R, float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"correlation matrix must be square; got {R.shape}")
    if not np.allclose(R, R.T, atol=1e-12) or not np.allclose(np.diag(R), 1.0, atol=1e-12):
        raise ValueError("correlation matrix must be symmetric with a unit diagonal")
    try:
        return np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        raise ValueError(f"correlation matrix is not positive definite (eigenvalues "
                         f"{np.linalg.eigvalsh(R)})") from None


def coexceedance(z: np.ndarray, p: float, tail: str = "lower") -> np.ndarray:
    """(k, k) share of rows on which funds i and j are both in a tail of their own empirical
    distribution: both ranks / (m + 1) <= p ("lower"), both > 1 - p ("upper"), or one in each
    ("opposite", both corners added). The diagonal holds the share of each fund alone."""
    U = pseudo_obs(z)
    lo, hi = (U <= p).astype(float), (U > 1 - p).astype(float)
    if tail == "lower":
        return lo.T @ lo / len(U)
    if tail == "upper":
        return hi.T @ hi / len(U)
    if tail == "opposite":
        return (lo.T @ hi + hi.T @ lo) / len(U)
    raise ValueError(f"unknown tail {tail!r}; expected one of {TAILS}")


def gauss_copula_coexceedance(rho: float, p: float, tail: str = "lower") -> float:
    """Probability of the same event under a Gaussian copula with correlation rho:
    Phi_2(q, q; rho) with q = Phi^{-1}(p) for "lower" and, by symmetry, "upper";
    2 Phi_2(q, q; -rho) for "opposite"."""
    if tail not in TAILS:
        raise ValueError(f"unknown tail {tail!r}; expected one of {TAILS}")
    q = special.ndtri(p)
    r = -rho if tail == "opposite" else rho
    prob = float(stats.multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, r], [r, 1.0]]).cdf([q, q]))
    return 2.0 * prob if tail == "opposite" else prob


def gauss_copula_loglik(x: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Per-row log density of a Gaussian copula at normal scores x (rows), with correlation corr:
    -1/2 log|R| - 1/2 x' (R^-1 - I) x."""
    x = np.atleast_2d(np.asarray(x, float))
    check_corr(corr)
    Ri = np.linalg.inv(corr)
    _, logdet = np.linalg.slogdet(corr)
    A = Ri - np.eye(len(corr))
    return -0.5 * logdet - 0.5 * np.einsum("ij,jk,ik->i", x, A, x)


def t_copula_loglik(u: np.ndarray, corr: np.ndarray, nu: float) -> np.ndarray:
    """Per-row log density of a Student-t copula with correlation corr and nu degrees of
    freedom at pseudo-observations u (rows in (0, 1)^k). Used only to test the Gaussian copula
    against the t copula (Demarta and McNeil, 2005); the paths do not use it."""
    u = np.atleast_2d(np.asarray(u, float))
    check_corr(corr)
    k = corr.shape[0]
    x = special.stdtrit(nu, u)
    Ri = np.linalg.inv(corr)
    _, logdet = np.linalg.slogdet(corr)
    q = np.einsum("ij,jk,ik->i", x, Ri, x)
    joint = (special.gammaln((nu + k) / 2) - special.gammaln(nu / 2) - 0.5 * k * math.log(nu * math.pi)
             - 0.5 * logdet - 0.5 * (nu + k) * np.log1p(q / nu))
    return joint - stats.t.logpdf(x, nu).sum(axis=1)


# --------------------------------------------------------------------------------------
# from a standard normal to a unit-variance Student-t
# --------------------------------------------------------------------------------------

def _std_t_scale(nu: float) -> float:
    return math.sqrt((nu - 2.0) / nu)


def normal_to_std_t_exact(x: np.ndarray, nu: float) -> np.ndarray:
    """G^{-1}(Phi(x)) for the unit-variance Student-t G with nu > 2 degrees of freedom, computed
    on the side of the smaller tail probability so neither tail loses precision."""
    x = np.asarray(x, float)
    if np.isinf(nu):
        return x.copy()
    lower = _std_t_scale(nu) * special.stdtrit(nu, special.ndtr(-np.abs(x)))   # <= 0
    return np.where(x > 0, -lower, lower)


def std_t_to_normal_exact(z: np.ndarray, nu: float) -> np.ndarray:
    """Phi^{-1}(G(z)), the inverse of normal_to_std_t_exact (for tests and checks)."""
    z = np.asarray(z, float)
    if np.isinf(nu):
        return z.copy()
    lower = special.ndtri(special.stdtr(nu, -np.abs(z) / _std_t_scale(nu)))
    return np.where(z > 0, -lower, lower)


class _NormalToT:
    """Cubic Hermite interpolation of g(x) = G^{-1}(Phi(x)) on a uniform grid in x, with the
    exact derivative g'(x) = phi(x) / G'(g(x)); exact outside the grid."""

    def __init__(self, nu: float, x_max: float = 8.0, h: float = 1.0 / 128):
        from src.models import std_t_logpdf
        self.nu, self.x_max, self.h = float(nu), float(x_max), float(h)
        k = int(round(x_max / h))
        self.x = np.arange(-k, k + 1) * h
        self.g = normal_to_std_t_exact(self.x, nu)
        self.dg = np.exp(stats.norm.logpdf(self.x) - std_t_logpdf(self.g, nu))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        out = np.empty_like(x)
        inside = np.abs(x) < self.x_max
        xi = x[inside]
        s = (xi + self.x_max) / self.h
        j = np.minimum(s.astype(np.int64), len(self.x) - 2)
        u = s - j
        u2, u3 = u * u, u * u * u
        out[inside] = ((2 * u3 - 3 * u2 + 1) * self.g[j] + (u3 - 2 * u2 + u) * self.h * self.dg[j]
                       + (-2 * u3 + 3 * u2) * self.g[j + 1] + (u3 - u2) * self.h * self.dg[j + 1])
        if not inside.all():
            out[~inside] = self._exact(x[~inside])
        return out

    def _exact(self, x: np.ndarray) -> np.ndarray:
        return normal_to_std_t_exact(x, self.nu)


@lru_cache(maxsize=16)
def _table(nu: float) -> _NormalToT:
    return _NormalToT(nu)


def normal_to_std_t(x: np.ndarray, nu: float) -> np.ndarray:
    """G^{-1}(Phi(x)) for the unit-variance Student-t with nu degrees of freedom; x itself when
    nu is infinite. Interpolated (relative error about 1e-10), exact for |x| >= 8."""
    if np.isinf(nu):
        return np.array(x, dtype=float, copy=True)
    if not nu > 2:
        raise ValueError(f"nu must be > 2 for a unit-variance t; got {nu}")
    return _table(float(nu))(x)


# --------------------------------------------------------------------------------------
# from a Student-t (the t copula's own scale) to a unit-variance Student-t (T16 hedge stage)
# --------------------------------------------------------------------------------------

def t_to_std_t_exact(x: np.ndarray, nu_src: float, nu: float) -> np.ndarray:
    """G_nu^{-1}(T_{nu_src}(x)): from the standard t with nu_src degrees of freedom (the t
    copula's scale) to the unit-variance t with nu (np.inf gives a standard normal), on the side
    of the smaller tail probability."""
    x = np.asarray(x, float)
    p = special.stdtr(nu_src, -np.abs(x))
    lower = special.ndtri(p) if np.isinf(nu) else _std_t_scale(nu) * special.stdtrit(nu, p)
    return np.where(x > 0, -lower, lower)


class _TToT(_NormalToT):
    """The same cubic Hermite table for g(x) = G_nu^{-1}(T_{nu_src}(x)), with the exact
    derivative g'(x) = t_{nu_src}(x) / G_nu'(g(x)); exact outside [-x_max, x_max]."""

    def __init__(self, nu_src: float, nu: float, x_max: float = 16.0, h: float = 1.0 / 128):
        from src.models import std_t_logpdf
        self.nu_src, self.nu, self.x_max, self.h = float(nu_src), float(nu), float(x_max), float(h)
        k = int(round(x_max / h))
        self.x = np.arange(-k, k + 1) * h
        self.g = t_to_std_t_exact(self.x, nu_src, nu)
        log_target = stats.norm.logpdf(self.g) if np.isinf(nu) else std_t_logpdf(self.g, nu)
        self.dg = np.exp(stats.t.logpdf(self.x, nu_src) - log_target)

    def _exact(self, x: np.ndarray) -> np.ndarray:
        return t_to_std_t_exact(x, self.nu_src, self.nu)


@lru_cache(maxsize=32)
def _t_table(nu_src: float, nu: float) -> _TToT:
    return _TToT(nu_src, nu)


def t_to_std_t(x: np.ndarray, nu_src: float, nu: float) -> np.ndarray:
    """G_nu^{-1}(T_{nu_src}(x)), interpolated (relative error about 1e-9), exact for |x| >= 16."""
    if not nu > 2:
        raise ValueError(f"nu must be > 2 for a unit-variance t; got {nu}")
    if not nu_src > 0:
        raise ValueError(f"nu_src must be > 0; got {nu_src}")
    return _t_table(float(nu_src), float(nu))(x)


# --------------------------------------------------------------------------------------
# the Student-t copula: fit, tail dependence (T16 hedge stage)
# --------------------------------------------------------------------------------------

def fit_t_copula_nu(u: np.ndarray, corr: np.ndarray, bounds=None) -> dict:
    """Maximum-likelihood degrees of freedom of a t copula with correlation corr held fixed, at
    pseudo-observations u (rows in (0, 1)^k): the second step of the two-step fit of Demarta and
    McNeil (2005, International Statistical Review 73(1), 111-129), whose first step takes corr
    from Kendall's tau, sin(pi tau / 2), which holds for every elliptical copula.

    Returns nu, the log-likelihood at nu, the Gaussian copula's at the same corr (the limit
    nu -> infinity), and an observed-information SE of nu that treats days as independent.
    """
    from scipy import optimize
    lo, hi = (float(b) for b in (SETTINGS.get("t_copula_nu_bounds", [2.05, 200.0])
                                if bounds is None else bounds))
    u = np.atleast_2d(np.asarray(u, float))

    def nll(log_nu):
        return -float(t_copula_loglik(u, corr, math.exp(log_nu)).sum())

    res = optimize.minimize_scalar(nll, bounds=(math.log(lo), math.log(hi)), method="bounded",
                                   options={"xatol": 1e-6})
    nu = float(math.exp(res.x))
    h = 1e-3 * nu
    ll = lambda v: float(t_copula_loglik(u, corr, v).sum())   # noqa: E731
    l0, lp, lm = ll(nu), ll(nu + h), ll(nu - h)
    curv = (lp - 2 * l0 + lm) / (h * h)
    se = math.sqrt(-1.0 / curv) if curv < 0 else float("nan")
    g = float(gauss_copula_loglik(special.ndtri(u), corr).sum())
    return {"nu": nu, "loglik": l0, "gauss_loglik": g, "se": se,
            "at_bound": bool(nu < lo * 1.001 or nu > hi * 0.999)}


def t_copula_tail_dependence(rho, nu: float):
    """Coefficient of (lower = upper) tail dependence of a bivariate t copula:
    lambda = 2 t_{nu+1}(-sqrt((nu + 1)(1 - rho) / (1 + rho))) (Demarta and McNeil, 2005, eq. 2.2).
    Zero for a Gaussian copula with |rho| < 1."""
    rho = np.asarray(rho, float)
    return 2.0 * special.stdtr(nu + 1.0, -np.sqrt((nu + 1.0) * (1.0 - rho) / (1.0 + rho)))


def t_copula_coexceedance(rho: float, nu: float, p: float, tail: str = "lower") -> float:
    """Probability that both funds fall in the same tail ("lower", or by symmetry "upper") of
    their own distribution, or in opposite tails ("opposite", both corners), under a bivariate t
    copula: T_2(q, q; rho, nu) with q = t_nu^{-1}(p)."""
    if tail not in TAILS:
        raise ValueError(f"unknown tail {tail!r}; expected one of {TAILS}")
    q = special.stdtrit(nu, p)
    r = -rho if tail == "opposite" else rho
    prob = float(stats.multivariate_t(loc=[0.0, 0.0], shape=[[1.0, r], [r, 1.0]], df=nu)
                 .cdf([q, q], maxpts=200000, random_state=0))
    return 2.0 * prob if tail == "opposite" else prob


def t_copula_model(corr: np.ndarray, copula_nu: float, funds=None) -> JointModel:
    """A t copula with a given correlation matrix and degrees of freedom (tests, sensitivities)."""
    funds = tuple(FUNDS if funds is None else funds)
    corr = np.asarray(corr, float)
    if corr.shape != (len(funds), len(funds)):
        raise ValueError(f"corr must be {len(funds)} x {len(funds)}; got {corr.shape}")
    if not copula_nu > 0:
        raise ValueError(f"copula_nu must be > 0; got {copula_nu}")
    return JointModel("t_copula_t", funds, corr, check_corr(corr), None, "given", "given", "", "", 0,
                      copula_nu=float(copula_nu))


# --------------------------------------------------------------------------------------
# joint models
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class JointModel:
    """The law of the innovation vector (z_f)_f at each close.

    kind        one of MODELS
    funds       column order
    corr        (k, k): the copula correlation (gauss_copula_t); for the row models, the
                normal-scores correlation of their rows (information only)
    chol        lower Cholesky factor of corr (gauss_copula_t), else None
    resid       (m, k) rows the row models draw from, each column mean 0 and variance 1; else None
    estimator, window, first_date, last_date, n_days: the data behind it
    nu          empirical_copula_t: the t degrees of freedom its rows were mapped with, which
                must match the GarchParams the paths use; else None
    copula_nu   t_copula_t: the copula's own degrees of freedom (fitted by fit_t_copula_nu);
                else None
    """
    kind: str
    funds: tuple[str, ...]
    corr: np.ndarray
    chol: np.ndarray | None
    resid: np.ndarray | None
    estimator: str
    window: str
    first_date: str
    last_date: str
    n_days: int
    nu: tuple[float, ...] | None = None
    copula_nu: float | None = None

    @property
    def k(self) -> int:
        return len(self.funds)


def standardize_columns(z: np.ndarray) -> np.ndarray:
    """Each column minus its mean, over its SD with divisor m: the rows then have exactly mean 0
    and variance 1 per column as a discrete distribution."""
    z = np.asarray(z, float)
    return (z - z.mean(axis=0)) / z.std(axis=0)


def fit_joint_model(kind: str | None = None, *, residuals: JointResiduals | None = None,
                    estimator: str | None = None, window: str | None = None) -> JointModel:
    """Fit a joint model to the residuals on common dates (config.toml [book] for defaults).

    gauss_copula_t         corr = copula_corr(window's residuals, estimator)
    common_date_bootstrap  resid = the window's rows, each column standardized (standardize_columns)
    empirical_copula_t     resid = G_f^{-1}(rank / (m + 1)) of the window's rows with each fund's
                           fitted nu, each column standardized
    """
    kind = _setting("joint_model", kind)
    if kind not in MODELS:
        raise ValueError(f"unknown joint model {kind!r}; expected one of {MODELS}")
    window = _setting("corr_window", window)
    jr = (joint_residuals() if residuals is None else residuals).window(window)
    if kind == "gauss_copula_t":
        estimator = _setting("corr_estimator", estimator)
        corr = copula_corr(jr.z, estimator)
        chol, resid = check_corr(corr), None
        nu = None
    elif kind == "t_copula_t":
        estimator = _setting("t_copula_corr_estimator", None) if estimator is None else estimator
        corr = copula_corr(jr.z, estimator)
        chol, resid, nu = check_corr(corr), None, None
        cnu = fit_t_copula_nu(pseudo_obs(jr.z), corr)["nu"]
        return JointModel(kind=kind, funds=jr.funds, corr=corr, chol=chol, resid=None,
                          estimator=estimator, window=window, first_date=jr.first_date,
                          last_date=jr.last_date, n_days=jr.m, nu=None, copula_nu=cnu)
    elif kind == "common_date_bootstrap":
        estimator, nu = "rows", None
        resid = standardize_columns(jr.z)
        corr, chol = copula_corr(resid, "normal_scores"), None
    else:
        estimator = "ranks"
        nu = tuple(float(jr.params[f].nu) for f in jr.funds)
        x = normal_scores(jr.z)
        resid = standardize_columns(np.column_stack(
            [normal_to_std_t_exact(x[:, i], v) for i, v in enumerate(nu)]))
        corr, chol = copula_corr(resid, "normal_scores"), None
    return JointModel(kind=kind, funds=jr.funds, corr=corr, chol=chol, resid=resid,
                      estimator=estimator, window=window, first_date=jr.first_date,
                      last_date=jr.last_date, n_days=jr.m, nu=nu)


def gauss_copula_model(corr: np.ndarray, funds=None) -> JointModel:
    """A Gaussian copula with a given correlation matrix (for tests and sensitivities)."""
    funds = tuple(FUNDS if funds is None else funds)
    corr = np.asarray(corr, float)
    if corr.shape != (len(funds), len(funds)):
        raise ValueError(f"corr must be {len(funds)} x {len(funds)}; got {corr.shape}")
    return JointModel("gauss_copula_t", funds, corr, check_corr(corr), None, "given", "given",
                      "", "", 0)


def bootstrap_model(rows: np.ndarray, funds=None) -> JointModel:
    """A common-date bootstrap over given rows, standardized by column (for tests)."""
    funds = tuple(FUNDS if funds is None else funds)
    resid = standardize_columns(rows)
    if resid.shape[1] != len(funds):
        raise ValueError(f"rows must have {len(funds)} columns; got {resid.shape[1]}")
    return JointModel("common_date_bootstrap", funds, copula_corr(resid, "normal_scores"), None,
                      resid, "rows", "given", "", "", len(resid))


def draw_innovations(model: JointModel, n: int, rng: np.random.Generator,
                     nu=None) -> np.ndarray:
    """(n, k) innovation vectors, each column of mean 0 and variance 1.

    gauss_copula_t: n draws of x ~ N(0, corr) (one (n, k) standard normal draw times chol'),
    mapped column by column to the unit-variance t with nu[i] degrees of freedom (np.inf gives
    a normal column). common_date_bootstrap: n rows of model.resid, uniform with replacement
    (one integer draw per vector); nu is ignored. empirical_copula_t: the same, from its rows.
    """
    if model.kind == "gauss_copula_t":
        if nu is None or len(nu) != model.k:
            raise ValueError(f"gauss_copula_t needs one nu per fund ({model.k})")
        x = rng.standard_normal((n, model.k)) @ model.chol.T
        for i, v in enumerate(nu):
            x[:, i] = normal_to_std_t(x[:, i], float(v))
        return x
    if model.kind in ("common_date_bootstrap", "empirical_copula_t"):
        return model.resid[rng.integers(0, len(model.resid), size=n)]
    if model.kind == "t_copula_t":
        if nu is None or len(nu) != model.k:
            raise ValueError(f"t_copula_t needs one nu per fund ({model.k})")
        cnu = float(model.copula_nu)
        x = rng.standard_normal((n, model.k)) @ model.chol.T
        x *= np.sqrt(cnu / rng.chisquare(cnu, n))[:, None]
        for i, v in enumerate(nu):
            x[:, i] = t_to_std_t(x[:, i], cnu, float(v))
        return x
    raise ValueError(f"unknown joint model {model.kind!r}")


# --------------------------------------------------------------------------------------
# joint paths
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BookSimInfo:
    """Diagnostics from one call to simulate_book_paths.

    model, estimator, window   the joint model used
    funds                      column order of the innovation vectors
    n_draws                    vectors drawn on the main stream, N * n
    n_bad                      per fund: first draws with 1 + sigma z <= 0
    n_nonpositive_level        per fund: first draws that would give I_t <= 0 (includes n_bad)
    n_redrawn_vectors          (t, path) vectors redrawn because any fund's draw was bad
    bad_steps                  closes with at least one redrawn vector
    n_redraw_rounds            most redraw rounds needed at any close
    """
    model: str
    estimator: str
    window: str
    funds: tuple[str, ...]
    n_draws: int
    n_bad: dict
    n_nonpositive_level: dict
    n_redrawn_vectors: int
    bad_steps: tuple[int, ...]
    n_redraw_rounds: int

    @property
    def bad_fraction(self) -> float:
        return self.n_redrawn_vectors / self.n_draws if self.n_draws else 0.0


def simulate_book_paths(n: int, cal: ContractCalendar, r: float, q_scheds: dict, params: dict,
                        rng: np.random.Generator, model: str | JointModel = "gauss_copula_t", *,
                        max_redraw_rounds: int = 100) -> tuple[dict, BookSimInfo]:
    """n joint paths of every fund in the model, on calendar cal; returns ({fund: Paths}, info).

    q_scheds  {fund: (N+1,) or (N+1, n) per-close distribution yield}, dist_t = q[t] I_{t-1}
    params    {fund: GarchParams}; sigma[0] = sigma1, GJR update once per close
    rng       generator from src.config.rng("book") (fund_name=None for joint draws)
    model     a JointModel, or a kind fitted by fit_joint_model with config.toml defaults
    """
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    joint = model if isinstance(model, JointModel) else fit_joint_model(model)
    funds = joint.funds
    for name, d in (("q_scheds", q_scheds), ("params", params)):
        if set(d) != set(funds):
            raise ValueError(f"{name} must have one entry per fund {funds}; got {sorted(d)}")
    N, k = cal.N, len(funds)
    for f in funds:
        if not isinstance(params[f], GarchParams):
            raise TypeError(f"params[{f!r}] must be a GarchParams")
        _check_garch(params[f])
    q = [_q_matrix(q_scheds[f], N, n) for f in funds]
    nu = [float(params[f].nu) for f in funds]
    if joint.nu is not None and not np.allclose(joint.nu, nu, rtol=1e-12):
        raise ValueError(f"{joint.kind} rows were mapped with nu = {joint.nu}; params have {nu}")
    growth = np.exp(r * cal.dt)
    growth[0] = 1.0
    redraw_rng = rng.spawn(1)[0]

    I = np.empty((k, N + 1, n))
    dist = np.zeros((k, N + 1, n))
    sigma = np.empty((k, N + 1, n))
    I[:, 0] = I0
    for i, f in enumerate(funds):
        sigma[i, 0] = params[f].sigma1

    n_bad = np.zeros(k, dtype=np.int64)
    n_nonpos = np.zeros(k, dtype=np.int64)
    n_vec = rounds_max = 0
    bad_steps: list[int] = []
    for t in range(1, N + 1):
        S = sigma[:, t - 1].T                                    # (n, k)
        Q = np.column_stack([np.broadcast_to(qi[t], (n,)) for qi in q])
        z = draw_innovations(joint, n, rng, nu)
        bad = growth[t] * (1.0 + S * z) - Q <= 0.0
        rows = bad.any(axis=1)
        if rows.any():
            n_bad += np.count_nonzero(1.0 + S * z <= 0.0, axis=0)
            n_nonpos += np.count_nonzero(bad, axis=0)
            n_vec += int(np.count_nonzero(rows))
            bad_steps.append(t)
            idx = np.flatnonzero(rows)
            rounds = 0
            while idx.size:
                rounds += 1
                if rounds > max_redraw_rounds:
                    raise RuntimeError(f"close {t}: {idx.size} vectors still give a level <= 0 after "
                                       f"{max_redraw_rounds} redraw rounds")
                z[idx] = draw_innovations(joint, idx.size, redraw_rng, nu)
                ok = np.all(growth[t] * (1.0 + S[idx] * z[idx]) - Q[idx] > 0.0, axis=1)
                idx = idx[~ok]
            rounds_max = max(rounds_max, rounds)
        for i, f in enumerate(funds):
            e = S[:, i] * z[:, i]
            d = Q[:, i] * I[i, t - 1]
            dist[i, t] = d
            I[i, t] = I[i, t - 1] * growth[t] * (1.0 + e) - d
            sigma[i, t] = np.sqrt(garch_next_variance(params[f], S[:, i] * S[:, i], e))

    paths = {f: Paths(I=I[i], dist=dist[i], growth=growth.copy(), sigma=sigma[i], cal=cal)
             for i, f in enumerate(funds)}
    info = BookSimInfo(model=joint.kind, estimator=joint.estimator, window=joint.window,
                       funds=funds, n_draws=N * n,
                       n_bad={f: int(n_bad[i]) for i, f in enumerate(funds)},
                       n_nonpositive_level={f: int(n_nonpos[i]) for i, f in enumerate(funds)},
                       n_redrawn_vectors=n_vec, bad_steps=tuple(bad_steps),
                       n_redraw_rounds=rounds_max)
    return paths, info


def forward_inputs(scale: float = 1.0, funds=None) -> tuple[ContractCalendar, float, dict, dict]:
    """The forward contract's calendar, r, distribution schedules (src.distributions.q_schedule,
    times scale) and GJR-GARCH-t parameters fit through 19 Nov 2026, for every fund."""
    from src.distributions import q_schedule
    from src.models import load_garch_params
    from src.trading_calendar import contract_calendar
    funds = tuple(FUNDS if funds is None else funds)
    cal = contract_calendar()
    q = {f: q_schedule(f, cal, scale=scale) for f in funds}
    params = {f: load_garch_params(f, CFG["returns"]["model"]) for f in funds}
    for f, p in params.items():
        assert pd.Timestamp(p.fit_end).date() <= CUTOFF, f"{f}: fit ends after the cutoff"
    return cal, float(CONTRACT["r"]), q, params


def book_paths(n: int, rng: np.random.Generator, model: str | JointModel | None = None, *,
               scale: float = 1.0) -> tuple[dict, BookSimInfo]:
    """Joint forward paths for the book: forward_inputs(scale) and the joint model (config.toml
    [book] joint_model when model is None), through simulate_book_paths."""
    cal, r, q, params = forward_inputs(scale)
    joint = model if isinstance(model, JointModel) else fit_joint_model(model)
    return simulate_book_paths(n, cal, r, q, params, rng, joint)


# --------------------------------------------------------------------------------------
# the book hedge: a no-trade region across the three funds (T16 hedge stage)
# --------------------------------------------------------------------------------------

def penalty_shape(corr: np.ndarray, scales) -> np.ndarray:
    """Q, the (k, k) penalty matrix in standardized units, so that the penalty at a close is
    e' P e with P = D Q D and D = diag(I_i sigma_i) (one-day dollar SD of one unit of each fund).

    scales = kappa (a number): Q = kappa R, so P = kappa times the covariance of the funds'
    one-day moves in dollars (AGENTS.md, "The book").
    scales = (kappa_top, kappa_rest): with R = U diag(mu) U' (mu decreasing),
    Q = kappa_top mu_1 u_1 u_1' + kappa_rest sum_{m >= 2} mu_m u_m u_m', a separate scale on
    the top eigen-direction of R (1116 Lecture, "Many assets: tune a few directions", p. 32).
    """
    R = np.asarray(corr, float)
    check_corr(R)
    if np.ndim(scales) == 0:
        kap = float(scales)
        if not kap > 0:
            raise ValueError(f"scale must be > 0; got {kap}")
        return kap * R
    top, rest = (float(s) for s in scales)
    if not (top > 0 and rest > 0):
        raise ValueError(f"scales must be > 0; got {scales}")
    mu, U = np.linalg.eigh(R)                 # increasing
    w = np.full(len(mu), rest)
    w[-1] = top
    Q = (U * (w * mu)) @ U.T
    return 0.5 * (Q + Q.T)


def _polish(h, prev, tgt, D, Q, cost, alive, rtol: float = 1e-9):
    """Exact minimizer for the trading pattern that h shows, where it satisfies the optimality
    conditions. Funds with h_i != prev_i trade in direction s_i = sign(h_i - prev_i) and satisfy
    2 (P e)_i + cost_i s_i = 0; the others stay at prev_i (0 if their option has ended). One
    batched (k, k) solve per path; returns (h_exact, ok) with ok where every fund that trades
    moves in direction s_i and every fund that holds satisfies |2 (P e)_i| <= cost_i."""
    n, k = h.shape
    trade = alive & (np.abs(h - prev) > 1e-12)          # a smaller move is rounding in the clip
    sgn = np.sign(h - prev)
    fixed_e = np.where(alive, prev - tgt, 0.0)            # e of a fund that does not trade
    P = D[:, :, None] * Q[None, :, :] * D[:, None, :]     # (n, k, k)
    A = np.where(trade[:, :, None], P, np.eye(k)[None, :, :])
    b = np.where(trade, -0.5 * cost * sgn, fixed_e)
    try:
        e = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        return h, np.zeros(n, dtype=bool)
    hx = np.where(alive, tgt + e, 0.0)
    g = 2.0 * np.einsum("nij,nj->ni", P, e)
    scale = cost + 1e-300
    ok_trade = np.where(trade, (hx - prev) * sgn > 0.0, True)
    ok_hold = np.where(alive & ~trade, np.abs(g) <= cost * (1.0 + rtol), True)
    ok = np.all(ok_trade & ok_hold & np.isfinite(hx), axis=1) & np.all(
        np.where(trade, np.abs(g + cost * sgn) <= rtol * scale, True), axis=1)
    return hx, ok


def solve_close(prev: np.ndarray, target: np.ndarray, D: np.ndarray, Q: np.ndarray,
                cost: np.ndarray, alive: np.ndarray, *, max_sweeps: int = 200,
                tol: float = 1e-9) -> tuple[np.ndarray, int]:
    """One close of the book hedge, for n paths at once (arrays of shape (n, k)).

    Minimizes over h, path by path,
        J(h) = e' P e + sum_i cost_i |h_i - prev_i|,   e = h - target,  P = D Q D,
    with h_i = 0 where fund i's option has ended (alive False). Coordinate descent: for fund i,
    holding the others, J is a quadratic plus an absolute value whose minimizer is the soft
    threshold
        h_i = clip(prev_i, c_i - half_i, c_i + half_i),
        c_i = target_i - sum_{j != i} P_ij e_j / P_ii,   half_i = cost_i / (2 P_ii),
    so fund i trades only when prev_i lies outside its band around c_i, and then to the band's
    nearest edge (1116 Lecture, "Three assets: the no-trade region", p. 31, Appendix A2, p. 60).
    J is convex and its non-smooth part is separable, so the sweeps converge to the minimum
    (Tseng 2001), but slowly when two funds that both trade are strongly correlated (the rate
    per sweep is about rho^2). So after every second sweep, a path whose sweeps have not settled
    gets the exact solution for the trading pattern its sweeps show (which funds trade, and
    which way), accepted only if it satisfies the optimality conditions (_polish). A path stops
    once no position moves by more than tol (units of I) in a sweep, or once its exact solution
    is accepted. Returns (h, most sweeps on any path).

    prev, target, D, cost: (n, k); Q: (k, k); alive: (n, k) bool.
    """
    prev = np.asarray(prev, float)
    n, k = prev.shape
    tgt = np.where(alive, target, 0.0)
    h = np.where(alive, prev, 0.0)
    Pii = D * D * np.diag(Q)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        half = np.where(alive, cost / (2.0 * Pii), 0.0)
    rows = np.arange(n)
    sweeps = 0
    while rows.size and sweeps < max_sweeps:
        sweeps += 1
        hr, tr, Dr, pr, hf, al = h[rows], tgt[rows], D[rows], prev[rows], half[rows], alive[rows]
        er = hr - tr
        moved = np.zeros(rows.size)
        for i in range(k):
            s = np.zeros(rows.size)
            for j in range(k):
                if j != i and Q[i, j] != 0.0:
                    s += Q[i, j] * Dr[:, j] * er[:, j]
            centre = tr[:, i] - s / (Q[i, i] * Dr[:, i])
            new = np.where(al[:, i], np.clip(pr[:, i], centre - hf[:, i], centre + hf[:, i]), 0.0)
            moved = np.maximum(moved, np.abs(new - hr[:, i]))
            hr[:, i] = new
            er[:, i] = new - tr[:, i]
        done = moved <= tol
        if sweeps % 2 == 0 and not done.all():
            busy = ~done
            hx, ok = _polish(hr[busy], pr[busy], tr[busy], Dr[busy], Q, cost[rows[busy]], al[busy])
            sub = hr[busy]
            sub[ok] = hx[ok]
            hr[busy] = sub
            done[np.flatnonzero(busy)[ok]] = True
        h[rows] = hr
        rows = rows[~done]
    return h, sweeps


def book_objective(h, prev, target, D, Q, cost) -> np.ndarray:
    """J(h) of solve_close, per path (for tests and convergence checks)."""
    e = h - target
    De = D * e
    return np.einsum("ni,ij,nj->n", De, Q, De) + np.sum(cost * np.abs(h - prev), axis=1)


@dataclass
class BookInputs:
    """What the book hedge reads at each close, computed once per path set and shared by every
    penalty scored on it (the lattice lookups cost more than the solve).

    funds    column order
    tau      (n, k) each fund's tau (the hedge in fund i is 0 from tau_i on)
    I        (N+1, n, k) levels
    target   (N+1, n, k) k_i times the put's delta at the hedge's volatility input; 0 once dead
    sig      (N+1, n, k) that volatility input (daily)
    gam      (N+1, n, k) the put's gamma at that volatility, or None (only band widths that
             scale with gamma, Whalley-Wilmott's, need it)
    """
    funds: tuple
    tau: np.ndarray
    I: np.ndarray
    target: np.ndarray
    sig: np.ndarray
    gam: np.ndarray | None

    @property
    def N(self) -> int:
        return self.I.shape[0] - 1

    @property
    def n(self) -> int:
        return self.I.shape[1]


def book_inputs(paths: dict, endings: dict, targets: dict, k_target: dict, vol: dict,
                funds=None, need_gamma: bool = False) -> BookInputs:
    """BookInputs from joint paths, each fund's Ending and HedgeTarget, the delta multipliers
    and volatility inputs (hedge_target_inputs). Only data up to close t enters row t."""
    funds = tuple(FUNDS if funds is None else funds)
    N, n = paths[funds[0]].N, paths[funds[0]].n
    for f in funds:
        if paths[f].N != N or paths[f].n != n:
            raise ValueError("every fund's paths must have the same N and n")
        if paths[f].sigma is None:
            raise ValueError(f"{f}: the book hedge needs paths with sigma")
    k = len(funds)
    tau = np.column_stack([endings[f].tau for f in funds])
    I = np.stack([paths[f].I for f in funds], axis=2)
    target = np.zeros((N + 1, n, k))
    sig = np.zeros((N + 1, n, k))
    gam = np.zeros((N + 1, n, k)) if need_gamma else None
    for t in range(N + 1):
        for i, f in enumerate(funds):
            s = vol[f](t, paths[f].sigma[t], N)
            sig[t, :, i] = s
            a = np.flatnonzero(tau[:, i] > t)
            if a.size:
                target[t, a, i] = k_target[f] * targets[f].opt_delta(t, I[t, a, i], sig[t, a, i])
                if need_gamma:
                    gam[t, a, i] = targets[f].opt_gamma(t, I[t, a, i], sig[t, a, i])
    return BookInputs(funds, tau, I, target, sig, gam)


class _BookPolicy:
    """The loop shared by the book hedges: at each close, solve_close with the penalty's
    D (n, k) and Q (k, k); H_i[t] = 0 from tau_i on."""
    funds: tuple
    c: float
    max_sweeps: int
    tol: float

    def _D(self, inp: BookInputs, t: int, rows: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def positions_from(self, inp: BookInputs) -> dict:
        if tuple(inp.funds) != tuple(self.funds):
            raise ValueError(f"inputs are for {inp.funds}, the policy for {self.funds}")
        N, n, k = inp.N, inp.n, len(self.funds)
        H = np.zeros((N + 1, n, k))
        prev = np.zeros((n, k))                                          # H_{-1} = 0
        self.sweeps_used = []
        for t in range(N + 1):
            alive = inp.tau > t
            rows = np.flatnonzero(alive.any(axis=1))
            if rows.size == 0:
                break
            cost = self.c * inp.I[t, rows]
            h, used = solve_close(prev[rows], inp.target[t, rows], self._D(inp, t, rows), self.Q,
                                  cost, alive[rows], max_sweeps=self.max_sweeps, tol=self.tol)
            self.sweeps_used.append(used)
            prev[:] = 0.0
            prev[rows] = h
            H[t] = prev
        return {f: np.ascontiguousarray(H[:, :, i]) for i, f in enumerate(self.funds)}

    def positions(self, paths: dict, endings: dict, targets: dict) -> dict:
        """{fund: H}, each (N+1, n). Computes the inputs; to score many penalties on one path
        set, build them once with book_inputs and call positions_from."""
        inp = book_inputs(paths, endings, targets, self.k_target, self.vol, self.funds,
                          need_gamma=self.needs_gamma)
        return self.positions_from(inp)

    needs_gamma = False


@dataclass
class BookBand(_BookPolicy):
    """The book hedge of AGENTS.md, "The book": penalty e' P e with P = scale times the
    covariance of the funds' one-day moves in dollars, D_i = I_i sigma_i and Q = penalty_shape
    (corr, scales). Each fund's position aims at that fund's own target (k_i times the put's
    delta at the volatility its chosen T14 hedge reads), but the decision to trade is taken on
    the book's risk. With corr = I it is a separate band per fund of half-width
    c / (2 kappa I_i sigma_i^2).

    funds     column order
    corr      (k, k) correlation of the funds' daily innovations (the joint model's)
    scales    kappa, or (kappa_top, kappa_rest): see penalty_shape
    k_target  {fund: multiplier of the delta} and vol {fund: volatility input}, from
              hedge_target_inputs
    """
    funds: tuple
    corr: np.ndarray
    scales: object
    k_target: dict
    vol: dict
    c: float = float(CONTRACT["c"])
    max_sweeps: int = 200
    tol: float = 1e-9
    sweeps_used: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self.funds = tuple(self.funds)
        self.Q = penalty_shape(self.corr, self.scales)
        if set(self.k_target) != set(self.funds) or set(self.vol) != set(self.funds):
            raise ValueError("k_target and vol need one entry per fund")

    @property
    def name(self) -> str:
        s = (f"{float(self.scales):g}" if np.ndim(self.scales) == 0
             else "/".join(f"{float(x):g}" for x in self.scales))
        return f"book_band(scale={s})"

    def _D(self, inp, t, rows):
        return inp.I[t, rows] * inp.sig[t, rows]


def band_half_width(spec, I: np.ndarray, opt_gamma: np.ndarray | None,
                    c: float = float(CONTRACT["c"]), gamma: float = float(CONTRACT["gamma"])):
    """Half-width (units of I) of the band of a T14 HedgeSpec at levels I: w for a fixed band
    or a scaled delta, Whalley-Wilmott's k (1.5 c I Gamma^2 / gamma)^(1/3) (as
    src.policies.WhalleyWilmottBand), 0 for daily delta."""
    if spec.family in ("fixed_band", "scaled_target"):
        return np.full(np.shape(I), float(spec.w))
    if spec.family == "whalley_wilmott":
        return float(spec.k) * np.cbrt(1.5 * c * np.asarray(I) * np.asarray(opt_gamma) ** 2 / gamma)
    if spec.family == "daily_delta":
        return np.zeros(np.shape(I))
    raise ValueError(f"no band width for a {spec.family} hedge")


@dataclass
class AnchoredBookBand(_BookPolicy):
    """A book hedge whose penalty keeps each fund's own T14 band and adds the cross-fund terms
    (proposed alongside BookBand; T16). P = D Q D with
        D_i = sqrt(c I_i / (2 w_i)),   Q = (1 - lam) I + lam R,
    w_i the half-width of fund i's chosen T14 band at the current state (band_half_width). Then
    P_ii = c I_i / (2 w_i), so with lam = 0 the region is exactly each fund's T14 band around
    its own target, and the book hedge is the base case; lam > 0 adds P_ij = lam rho_ij
    sqrt(P_ii P_jj), a penalty on the book's correlated errors, so errors that offset (VTI long
    against XLK short) cost less and trigger fewer trades. lam must keep Q positive definite:
    lam < 1 / (1 - smallest eigenvalue of R).

    specs  {fund: HedgeSpec} of the chosen T14 hedges; w_floor keeps D finite where w is 0.
    """
    funds: tuple
    corr: np.ndarray
    lam: float
    k_target: dict
    vol: dict
    specs: dict
    c: float = float(CONTRACT["c"])
    w_floor: float = 1e-12
    max_sweeps: int = 200
    tol: float = 1e-9
    sweeps_used: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self.funds = tuple(self.funds)
        R = np.asarray(self.corr, float)
        check_corr(R)
        lam = float(self.lam)
        if lam < 0:
            raise ValueError(f"lam must be >= 0; got {lam}")
        self.Q = (1.0 - lam) * np.eye(len(R)) + lam * R
        if np.linalg.eigvalsh(self.Q).min() <= 0:
            raise ValueError(f"lam = {lam} makes Q indefinite")
        self.needs_gamma = any(self.specs[f].family == "whalley_wilmott" for f in self.funds)

    @property
    def name(self) -> str:
        return f"book_band_anchored(lam={float(self.lam):g})"

    def _D(self, inp, t, rows):
        I = inp.I[t, rows]
        D = np.empty_like(I)
        for i, f in enumerate(self.funds):
            g = None if inp.gam is None else inp.gam[t, rows, i]
            w = np.maximum(band_half_width(self.specs[f], I[:, i], g, c=self.c), self.w_floor)
            D[:, i] = np.sqrt(self.c * I[:, i] / (2.0 * w))
        return D


def hedge_target_inputs(specs: dict, params: dict) -> tuple[dict, dict]:
    """From each fund's chosen T14 HedgeSpec: the multiplier of the delta (k for a scaled delta,
    1 for a band around the delta itself) and the volatility input the hedge reads it at."""
    from src import policies as PO
    k_target, vol = {}, {}
    for f, spec in specs.items():
        if spec.family in ("unhedged", "leland"):
            raise ValueError(f"{f}: the book hedge aims at the lattice delta at the hedge's own "
                             f"volatility input; not defined for a {spec.family} hedge")
        k_target[f] = float(spec.k) if spec.family == "scaled_target" else 1.0
        vol[f] = PO.GarchAverageVol(params[f]) if spec.vol_input == "garch_avg" else PO.current_vol
    return k_target, vol
