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
MODELS = ("gauss_copula_t", "common_date_bootstrap", "empirical_copula_t")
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
            out[~inside] = normal_to_std_t_exact(x[~inside], self.nu)
        return out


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
