"""Return models for daily simple total returns (T4).

    fit_gjr(returns, asym=True, dist="t")  GJR-GARCH(1,1) (or GARCH(1,1) with asym=False) by
                                           maximum likelihood; returns a GarchFit
    fit_constant(returns, dist)            constant volatility, normal or Student-t
    filter_variance(params, returns)       conditional SD of each return given the past, and
                                           the one-step forecast after the last return
    standardized_residuals(params, returns)
    holdout_scores(...)                    one-step-ahead log-likelihood and VaR exceedances
    kupiec(...), christoffersen(...)       VaR coverage tests
    load_garch_params(fund, model, window) GarchParams from outputs/tables/garch_fits.csv

Model (Glosten, Jagannathan and Runkle, 1993; Student-t errors as in Bollerslev, 1987):

    r_t = mu + e_t,   e_t = s_t z_t,   z_t iid with mean 0 and variance 1
    s2_t = omega + (alpha + asym * 1{e_{t-1} < 0}) e_{t-1}^2 + beta s2_{t-1}

with z_t a standardized Student-t with nu > 2 degrees of freedom, or standard normal.
This is the recursion fixed in src/interfaces.py (GarchParams). asym may be negative, so the
sign of the asymmetry is estimated, not assumed (AGENTS.md asks for this for GLD); the
constraints are omega > 0, alpha >= 0, alpha + asym >= 0, beta >= 0 and
alpha + asym/2 + beta < 1 (covariance stationarity with symmetric z).

Implementation notes
- The likelihood is maximized on returns in percent, which keeps omega away from the
  optimizer's tolerances; GarchParams and the tables are in decimal per trading day.
- The variance starts from a backcast, sum_i w_i e_i^2 over the first 75 residuals with
  w_i proportional to 0.94^i, and s2 at the first return is omega + (alpha + asym/2) bc +
  beta bc (the convention of the `arch` package, so the two can be checked against each other).
- Because the indicator depends only on past residuals, s2 is a linear recursion in its own
  past and runs through scipy.signal.lfilter: a fit on 7,000 returns takes well under a second,
  which the quarterly refits of the past-contract test need.
- Standard errors: inverse Hessian ("se") and the sandwich H^-1 J H^-1 ("se_robust", QMLE),
  from central differences of the log-likelihood and of the per-day scores. A parameter on a
  bound has no meaningful standard error; at_bound lists any.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, signal, stats
from scipy.special import gammaln

from src.interfaces import GarchParams

PCT = 100.0
BACKCAST_N = 75
BACKCAST_LAMBDA = 0.94
NAMES = ["mu", "omega", "alpha", "asym", "beta", "nu"]
NU_MAX = 500.0
STAT_MARGIN = 1e-6   # alpha + asym/2 + beta <= 1 - STAT_MARGIN


# --------------------------------------------------------------------------------------
# densities and the variance recursion
# --------------------------------------------------------------------------------------

def std_t_logpdf(z: np.ndarray, nu: float) -> np.ndarray:
    """Log density of the Student-t scaled to unit variance (nu > 2)."""
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    return c - (nu + 1) / 2 * np.log1p(z * z / (nu - 2))


def std_t_ppf(p, nu: float):
    """Quantile of the unit-variance Student-t."""
    return stats.t.ppf(p, nu) * math.sqrt((nu - 2) / nu)


def backcast(e: np.ndarray) -> float:
    n = min(BACKCAST_N, len(e))
    w = BACKCAST_LAMBDA ** np.arange(n)
    return float(np.sum(w / w.sum() * e[:n] ** 2))


def _variance(e: np.ndarray, omega: float, alpha: float, asym: float, beta: float,
              bc: float) -> tuple[np.ndarray, float]:
    """s2_t for t = 0..n-1 (each known before e_t) and the forecast s2_n after e_{n-1}."""
    c = np.empty(len(e))
    c[0] = omega + (alpha + asym / 2) * bc
    lag = e[:-1]
    c[1:] = omega + (alpha + asym * (lag < 0)) * lag * lag
    s2 = signal.lfilter([1.0], [1.0, -beta], c, zi=[beta * bc])[0]
    last = e[-1]
    s2_next = omega + (alpha + asym * (last < 0)) * last * last + beta * s2[-1]
    return s2, float(s2_next)


def _loglik_terms(theta: np.ndarray, x: np.ndarray, dist: str, bc: float | None = None) -> np.ndarray:
    """Per-day log-likelihood on percent returns x, for theta = (mu, omega, alpha, asym, beta, nu)."""
    mu, omega, alpha, asym, beta, nu = theta
    e = x - mu
    s2, _ = _variance(e, omega, alpha, asym, beta, backcast(e) if bc is None else bc)
    if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
        return np.full(len(x), -1e10 / len(x))
    z = e / np.sqrt(s2)
    if dist == "t":
        return std_t_logpdf(z, nu) - 0.5 * np.log(s2)
    return -0.5 * (math.log(2 * math.pi) + z * z) - 0.5 * np.log(s2)


# --------------------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------------------

@dataclass
class GarchFit:
    """A fitted GARCH-type model. Parameters in decimal per trading day."""
    model: str                      # "gjr_t", "garch_t", "gjr_normal", ...
    params: GarchParams
    est: dict                       # mu, omega, alpha, asym, beta, nu (decimal units)
    se: dict
    se_robust: dict
    loglik: float                   # in decimal-return units: sum log f(r_t)
    n: int
    converged: bool
    message: str
    at_bound: list = field(default_factory=list)

    @property
    def persistence(self) -> float:
        return self.est["alpha"] + self.est["asym"] / 2 + self.est["beta"]

    @property
    def uncond_sd(self) -> float:
        p = self.persistence
        return math.sqrt(self.est["omega"] / (1 - p)) if p < 1 else float("nan")

    @property
    def half_life(self) -> float:
        p = self.persistence
        return math.log(0.5) / math.log(p) if 0 < p < 1 else float("nan")

    def row(self) -> dict:
        out = {"model": self.model, "fit_start": self.params.fit_start, "fit_end": self.params.fit_end,
               "n": self.n, "loglik": self.loglik, "converged": self.converged}
        for k in NAMES:
            out[k] = self.est[k]
            out[f"{k}_se"] = self.se[k]
            out[f"{k}_se_robust"] = self.se_robust[k]
        out.update({"persistence": self.persistence, "half_life_days": self.half_life,
                    "uncond_sd": self.uncond_sd, "sigma1": self.params.sigma1,
                    "uncond_vol_ann": self.uncond_sd * math.sqrt(252),
                    "sigma1_ann": self.params.sigma1 * math.sqrt(252),
                    "at_bound": ";".join(self.at_bound)})
        return out


def _as_series(returns) -> pd.Series:
    s = returns if isinstance(returns, pd.Series) else pd.Series(np.asarray(returns, float))
    s = s.dropna()
    if len(s) < 250:
        raise ValueError(f"need at least 250 returns to fit, got {len(s)}")
    return s


def _label(s: pd.Series, i: int) -> str:
    v = s.index[i]
    return str(v.date()) if isinstance(v, pd.Timestamp) else str(v)


def _num_hessian(f, x: np.ndarray, h: np.ndarray) -> np.ndarray:
    k = len(x)
    H = np.empty((k, k))
    f0 = f(x)
    for i in range(k):
        ei = np.zeros(k); ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, k):
            ej = np.zeros(k); ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) \
                / (4 * h[i] * h[j])
    return H


def _num_scores(fterms, x: np.ndarray, h: np.ndarray) -> np.ndarray:
    k = len(x)
    out = []
    for i in range(k):
        ei = np.zeros(k); ei[i] = h[i]
        out.append((fterms(x + ei) - fterms(x - ei)) / (2 * h[i]))
    return np.column_stack(out)


def fit_gjr(returns, *, asym: bool = True, dist: str = "t", model: str | None = None) -> GarchFit:
    """Maximum-likelihood GJR-GARCH(1,1) (asym=True) or GARCH(1,1) on daily simple returns.

    returns: decimal simple returns, ideally a Series indexed by date (NaNs dropped).
    """
    if dist not in ("t", "normal"):
        raise ValueError("dist must be 't' or 'normal'")
    s = _as_series(returns)
    x = s.to_numpy(float) * PCT
    var = float(np.var(x))
    bc = backcast(x - x.mean())
    free = [True, True, True, asym, True, dist == "t"]
    fixed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, NU_MAX if dist == "normal" else 8.0])

    def full(th_free):
        th = fixed.copy()
        th[np.array(free)] = th_free
        return th

    def negll(th_free):
        th = full(th_free)
        return -float(np.sum(_loglik_terms(th, x, dist, bc)))

    bounds_all = [(-10 * math.sqrt(var), 10 * math.sqrt(var)), (1e-8 * var, 10 * var), (0.0, 1.0),
                  (-1.0, 1.0), (0.0, 1.0), (2.05, NU_MAX)]
    bounds = [b for b, f in zip(bounds_all, free) if f]
    idx = {n: i for i, n in enumerate([n for n, f in zip(NAMES, free) if f])}

    cons = [{"type": "ineq", "fun": lambda th: 1 - STAT_MARGIN - th[idx["alpha"]] - th[idx["beta"]]
             - (th[idx["asym"]] / 2 if asym else 0.0)}]
    if asym:
        cons.append({"type": "ineq", "fun": lambda th: th[idx["alpha"]] + th[idx["asym"]]})

    best = None
    starts = []
    for a, g, b in [(0.05, 0.10, 0.88), (0.02, 0.15, 0.88), (0.08, 0.00, 0.90), (0.10, 0.05, 0.80),
                    (0.03, -0.02, 0.95)]:
        if not asym:
            g = 0.0
        p = a + g / 2 + b
        th0 = np.array([x.mean(), var * (1 - p), a, g, b, 6.0])
        starts.append(th0[np.array(free)])
    for th0 in starts:
        res = optimize.minimize(negll, th0, method="SLSQP", bounds=bounds, constraints=cons,
                                options={"maxiter": 500, "ftol": 1e-10})
        if best is None or (np.isfinite(res.fun) and res.fun < best.fun):
            best = res
    th_hat = full(best.x)

    # standard errors on the free parameters
    xf = best.x
    h = np.maximum(np.abs(xf), 1e-3) * 1e-4
    Hm = _num_hessian(negll, xf, h)
    scores = _num_scores(lambda th: _loglik_terms(full(th), x, dist, bc), xf, h)
    J = scores.T @ scores
    try:
        Hinv = np.linalg.inv(Hm)
        cov = Hinv
        cov_r = Hinv @ J @ Hinv
    except np.linalg.LinAlgError:
        cov = cov_r = np.full((len(xf), len(xf)), np.nan)

    at_bound = []
    for name, (lo, hi), v in zip([n for n, f in zip(NAMES, free) if f], bounds, xf):
        if min(abs(v - lo), abs(hi - v)) < 1e-6 * max(1.0, abs(v)):
            at_bound.append(name)
    if asym and abs(th_hat[2] + th_hat[3]) < 1e-6:
        at_bound.append("alpha+asym")
    if 1 - STAT_MARGIN - (th_hat[2] + th_hat[3] / 2 + th_hat[4]) < 1e-6:
        at_bound.append("stationarity")

    scale = {"mu": 1 / PCT, "omega": 1 / PCT ** 2, "alpha": 1, "asym": 1, "beta": 1, "nu": 1}
    est, se, se_r = {}, {}, {}
    j = 0
    for i, name in enumerate(NAMES):
        est[name] = float(th_hat[i]) * scale[name]
        if free[i]:
            se[name] = float(math.sqrt(cov[j, j])) * scale[name] if cov[j, j] > 0 else float("nan")
            se_r[name] = float(math.sqrt(cov_r[j, j])) * scale[name] if cov_r[j, j] > 0 else float("nan")
            j += 1
        else:
            se[name] = se_r[name] = float("nan")
    if dist == "normal":
        est["nu"] = float("inf")

    e = x - th_hat[0]
    _, s2_next = _variance(e, *th_hat[1:5], bc)
    ll_dec = -best.fun + len(x) * math.log(PCT)   # f(r) = 100 f_pct(100 r) for decimal r
    name = model or f"{'gjr' if asym else 'garch'}_{dist}"
    params = GarchParams(omega=est["omega"], alpha=est["alpha"], asym=est["asym"], beta=est["beta"],
                         nu=est["nu"], sigma1=math.sqrt(s2_next) / PCT, fit_start=_label(s, 0),
                         fit_end=_label(s, len(s) - 1), mu_fit=est["mu"])
    return GarchFit(model=name, params=params, est=est, se=se, se_robust=se_r, loglik=float(ll_dec),
                    n=len(x), converged=bool(best.success), message=str(best.message), at_bound=at_bound)


@dataclass
class ConstantFit:
    """Constant volatility: r_t = mu + sigma z_t, z normal or unit-variance Student-t."""
    model: str
    mu: float
    sigma: float      # daily, decimal
    nu: float         # inf for normal
    loglik: float
    n: int
    fit_start: str
    fit_end: str
    se: dict = field(default_factory=dict)

    def row(self) -> dict:
        return {"model": self.model, "fit_start": self.fit_start, "fit_end": self.fit_end, "n": self.n,
                "loglik": self.loglik, "converged": True, "mu": self.mu, "nu": self.nu,
                "uncond_sd": self.sigma, "sigma1": self.sigma,
                "uncond_vol_ann": self.sigma * math.sqrt(252), "sigma1_ann": self.sigma * math.sqrt(252),
                "mu_se": self.se.get("mu"), "nu_se": self.se.get("nu"), "sigma_se": self.se.get("sigma")}


def fit_constant(returns, dist: str = "normal") -> ConstantFit:
    s = _as_series(returns)
    r = s.to_numpy(float)
    n = len(r)
    if dist == "normal":
        mu, sd = float(r.mean()), float(r.std())   # maximum likelihood (divide by n)
        ll = float(np.sum(stats.norm.logpdf(r, mu, sd)))
        se = {"mu": sd / math.sqrt(n), "sigma": sd / math.sqrt(2 * n), "nu": float("nan")}
        return ConstantFit("const_normal", mu, sd, float("inf"), ll, n, _label(s, 0), _label(s, n - 1), se)

    x = r * PCT

    def negll(th):
        mu, lsd, nu = th
        return -float(np.sum(std_t_logpdf((x - mu) / math.exp(lsd), nu) - lsd))

    th0 = np.array([x.mean(), math.log(x.std()), 6.0])
    res = optimize.minimize(negll, th0, method="L-BFGS-B",
                            bounds=[(None, None), (None, None), (2.05, NU_MAX)])
    mu, lsd, nu = res.x
    H = _num_hessian(negll, res.x, np.maximum(np.abs(res.x), 1e-2) * 1e-4)
    try:
        cov = np.linalg.inv(H)
        se = {"mu": math.sqrt(cov[0, 0]) / PCT, "sigma": math.exp(lsd) * math.sqrt(cov[1, 1]) / PCT,
              "nu": math.sqrt(cov[2, 2])}
    except np.linalg.LinAlgError:
        se = {"mu": float("nan"), "sigma": float("nan"), "nu": float("nan")}
    ll = -float(res.fun) + n * math.log(PCT)      # decimal-return density
    return ConstantFit("const_t", float(mu / PCT), float(math.exp(lsd) / PCT), float(nu), ll, n,
                       _label(s, 0), _label(s, n - 1), se)


# --------------------------------------------------------------------------------------
# filtering
# --------------------------------------------------------------------------------------

def filter_variance(params: GarchParams, returns, mu: float | None = None) -> tuple[np.ndarray, float]:
    """Conditional SD of each return given earlier returns, and the forecast after the last one.

    Runs the recursion with the fitted parameters over the returns given (decimal), starting
    from a backcast of their first 75 residuals. Pass the fit window followed by later returns
    to filter forward with frozen parameters. mu defaults to params.mu_fit.
    """
    r = np.asarray(returns.dropna() if isinstance(returns, pd.Series) else returns, float)
    m = params.mu_fit if mu is None else mu
    e = (r - m) * PCT
    s2, s2_next = _variance(e, params.omega * PCT ** 2, params.alpha, params.asym, params.beta, backcast(e))
    return np.sqrt(s2) / PCT, math.sqrt(s2_next) / PCT


def standardized_residuals(params: GarchParams, returns, mu: float | None = None) -> np.ndarray:
    """z_t = (r_t - mu) / s_t; mean about 0 and variance about 1 if the model fits."""
    r = np.asarray(returns.dropna() if isinstance(returns, pd.Series) else returns, float)
    s, _ = filter_variance(params, r, mu)
    return (r - (params.mu_fit if mu is None else mu)) / s


def simulate_gjr_returns(params: GarchParams, n: int, rng: np.random.Generator, burn: int = 1000) -> np.ndarray:
    """Simulated daily returns from the fitted model (for testing the fit only; the path
    simulator for the contract is src/simulate.py)."""
    nu = params.nu
    if math.isfinite(nu):
        z = rng.standard_t(nu, n + burn) * math.sqrt((nu - 2) / nu)
    else:
        z = rng.standard_normal(n + burn)
    p = params.alpha + params.asym / 2 + params.beta
    s2 = params.omega / (1 - p)
    out = np.empty(n + burn)
    for t in range(n + burn):
        e = math.sqrt(s2) * z[t]
        out[t] = params.mu_fit + e
        s2 = params.omega + (params.alpha + params.asym * (e < 0)) * e * e + params.beta * s2
    return out[burn:]


# --------------------------------------------------------------------------------------
# one-step-ahead forecasts and scores
# --------------------------------------------------------------------------------------

@dataclass
class Forecast:
    """One-step-ahead predictive distribution for each holdout day."""
    model: str
    mu: np.ndarray          # predictive mean of r_t
    sd: np.ndarray          # predictive scale: conditional SD of r_t
    dist: str               # "t", "normal" or "empirical"
    nu: float = float("inf")
    resid: np.ndarray | None = None   # standardized residuals of the fit window ("empirical")

    def logpdf(self, r: np.ndarray) -> np.ndarray:
        z = (r - self.mu) / self.sd
        if self.dist == "t":
            return std_t_logpdf(z, self.nu) - np.log(self.sd)
        if self.dist == "normal":
            return stats.norm.logpdf(z) - np.log(self.sd)
        kde = stats.gaussian_kde(self.resid, bw_method="silverman")
        return np.log(kde(z)) - np.log(self.sd)

    def quantile(self, p: float) -> np.ndarray:
        if self.dist == "t":
            q = std_t_ppf(p, self.nu)
        elif self.dist == "normal":
            q = stats.norm.ppf(p)
        else:
            q = float(np.quantile(self.resid, p))
        return self.mu + self.sd * q

    def pit_z(self, r: np.ndarray) -> np.ndarray:
        """Holdout residual on the fitted scale (for QQ plots)."""
        return (r - self.mu) / self.sd


def forecast_from_fit(fit, fit_returns: pd.Series, holdout_returns: pd.Series, fhs: bool = False) -> Forecast:
    """Predictive distribution for each holdout return, parameters frozen at the fit.

    GARCH models filter the variance through the fit window and on through the holdout with
    realized returns, so each forecast uses returns up to the day before only.
    """
    h = holdout_returns.to_numpy(float)
    if isinstance(fit, ConstantFit):
        dist = "normal" if not math.isfinite(fit.nu) else "t"
        return Forecast(fit.model, np.full(len(h), fit.mu), np.full(len(h), fit.sigma), dist, fit.nu)
    allr = np.concatenate([fit_returns.to_numpy(float), h])
    s, _ = filter_variance(fit.params, allr)
    sd_h = s[-len(h):]
    mu = np.full(len(h), fit.params.mu_fit)
    if fhs:
        z = standardized_residuals(fit.params, fit_returns)
        z = (z - z.mean()) / z.std()
        return Forecast(f"fhs_{fit.model}", mu, sd_h, "empirical", resid=z)
    dist = "t" if math.isfinite(fit.params.nu) else "normal"
    return Forecast(fit.model, mu, sd_h, dist, fit.params.nu)


def kupiec(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Unconditional coverage LR test: (statistic, p-value), chi-square with 1 df."""
    n, x = len(hits), int(np.sum(hits))
    if n == 0:
        return float("nan"), float("nan")
    phat = x / n

    def ll(q):
        return (n - x) * math.log(1 - q) + (x * math.log(q) if x > 0 else 0.0) if 0 < q < 1 else \
            (0.0 if (q == 0 and x == 0) or (q == 1 and x == n) else -math.inf)
    lr = -2 * (ll(p) - ll(phat))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray) -> tuple[float, float]:
    """Independence LR test of a hit sequence (Christoffersen, 1998): (statistic, p-value)."""
    h = np.asarray(hits, int)
    a, b = h[:-1], h[1:]
    n00 = int(np.sum((a == 0) & (b == 0))); n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0))); n11 = int(np.sum((a == 1) & (b == 1)))

    def xlogy(x, y):
        return x * math.log(y) if x > 0 else 0.0
    pi0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(1, n00 + n01 + n10 + n11)
    l0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    l1 = xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    lr = max(0.0, -2 * (l0 - l1))
    return float(lr), float(stats.chi2.sf(lr, 1))


def var_scores(fc: Forecast, r: np.ndarray, levels=(0.01, 0.05)) -> dict:
    out = {}
    for p in levels:
        for tail, q, hits in [("left", p, r < fc.quantile(p)), ("right", 1 - p, r > fc.quantile(1 - p))]:
            key = f"{tail}{int(round(p * 100))}"
            _, p_uc = kupiec(hits, p)
            _, p_ind = christoffersen(hits)
            out[f"{key}_rate"] = float(np.mean(hits))
            out[f"{key}_hits"] = int(np.sum(hits))
            out[f"{key}_p_uc"] = p_uc
            out[f"{key}_p_ind"] = p_ind
    return out


def newey_west_se(d: np.ndarray, lags: int = 5) -> float:
    """Standard error of the mean of d with Bartlett-weighted autocovariances."""
    d = np.asarray(d, float) - np.mean(d)
    n = len(d)
    v = np.dot(d, d) / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * np.dot(d[k:], d[:-k]) / n
    return math.sqrt(max(v, 0) / n)


# --------------------------------------------------------------------------------------
# reading fitted parameters back (for T5 and later steps)
# --------------------------------------------------------------------------------------

def load_garch_params(fund: str, model: str = "gjr_t", window: str | None = None) -> GarchParams:
    """GarchParams written by scripts/03_fit_returns.py (outputs/tables/garch_fits.csv).

    window=None takes the window selected for the fund in config.toml [returns.window].
    """
    from src.config import CFG, PATHS
    path = PATHS["tables"] / "garch_fits.csv"
    tab = pd.read_csv(path)
    w = window or CFG["returns"]["window"][fund]
    row = tab[(tab["fund"] == fund) & (tab["model"] == model) & (tab["window"] == w)]
    if len(row) != 1:
        raise KeyError(f"no unique row for {fund}, {model}, {w} in {path}")
    r = row.iloc[0]
    nu = float(r["nu"]) if np.isfinite(float(r["nu"])) else float("inf")
    return GarchParams(omega=float(r["omega"]), alpha=float(r["alpha"]), asym=float(r["asym"]),
                       beta=float(r["beta"]), nu=nu, sigma1=float(r["sigma1"]),
                       fit_start=str(r["fit_start"]), fit_end=str(r["fit_end"]), mu_fit=float(r["mu"]))
