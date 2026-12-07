"""Past contracts for the historical test of handout item 4 (T12).

    past_trade_dates(fund, step, min_history_days, last_final)  trade dates t0 of past contracts
    build_contracts(fund, trade_dates) -> ContractSet            one stacked Paths, a column each
    contract_sigma(fund, contracts, params_for)                  the model's volatility at each close
    attach_sigma(contracts, params_for)                          the same, set on contracts.paths.sigma
    refit_dates(fund, trade_dates, months)                       the refit each trade date uses (T15)
    evaluate(contracts, H, ending, P, K, c)                      X = W - P per contract and its split
    run_policy(contracts, policy, rule, target, terms)           rule.end, policy.positions, evaluate
    block_bootstrap(x, block_len, n_boot, rng, stat)             circular block bootstrap
    summarize_backtest(table, block_len, n_boot, rng)            means and SDs with bootstrap SEs
    default_block_len(step)                                      contracts per block, from config.toml

A past contract (handout item 4; AGENTS.md, "Past-contract test"). Its trade date t0 is a
trading day in the fund's price file and its closes t = 0..N are that row and the next N = 251
rows of the file, so past dates use the trading days present in the data (config.toml
[calendar]). The final date is on or before 19 Nov 2026. With price rows j0..j0+N:

    I[t]      = 100 * close[j0 + t] / close[j0]      Yahoo Close: split-adjusted, not
                                                     distribution-adjusted (src.data.load_fund)
    dist[t]   = 100 * div[j0 + t] / close[j0]         on ex-dates t = 1..N; an ex-date on t0 is
                                                     not credited, since H_{-1} = 0
    growth[t] = exp(r[j0 + t - 1] * days(t - 1, t) / 365),   growth[0] = 1

where r[j] is FRED DTB3 converted to a continuously compounded rate (src.data.short_rate_cc),
the last rate published on or before the close of row j. The rate known at close t - 1 pays
interest from t - 1 to t, as a deposit fixed when it is placed. u_t = calendar days since t0 /
365, so u_N runs from 360/365 to 369/365 across contracts instead of being 1.

The account is the forward one (src.engine.run_account) with a per-contract cash index
G_t = growth[1] * ... * growth[t], and W = V_N / G_N: the final balance divided by what one
dollar of cash grew to over the contract's life (handout item 4). The engine's identity gives
the split of X = W - P that evaluate() reports and checks on every contract:

    X = gains_disc - payoff_disc - C_disc
    gains_disc  = sum_t H_{t-1} [(I_t + dist_t) / G_t - I_{t-1} / G_{t-1}]   hedging gains
    payoff_disc = (K - I_tau)^+ / G_tau                                       option payoff
    C_disc      = sum_t c I_t |H_t - H_{t-1}| / G_t                           trading costs

Realized prices carry risk premia, so mean gains_disc need not be zero on past contracts: a
short hedge in a rising fund loses the equity premium (AGENTS.md).

Volatility (contract_sigma). sigma[t, j] is the model's conditional SD of the return from close
t to t + 1, known at close t: the GJR-GARCH filter (src.models.filter_variance) run with the
parameters params_for(t0_j) over the fund's total returns from the fit window's first return to
close t. The parameters stay frozen over a contract's life, as the forward contract's are from
19 Nov 2026; only the filtered variance moves with realized returns. The filter's residual is
r - params.mu_fit, the mean from the same fit. By default the parameters must be fitted on data
ending on or before t0 (out of sample); allow_in_sample=True lifts this for a run labelled
in-sample.

Standard errors (block_bootstrap). Contracts are ordered by trade date and a contract shares
most of its life with its neighbours, so the X of nearby contracts are strongly correlated and
the effective sample is near the number of years, not the number of contracts. The circular
block bootstrap (Politis and Romano, 1992, "A circular block-resampling procedure for stationary
data") resamples blocks of consecutive contracts, wrapping from the last to the first, so every
contract is equally likely to be drawn. The default block is one year of trade dates, the span
over which two contracts' lives overlap (config.toml [backtest] block_days).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.config import CFG, CONTRACT, CUTOFF, fund as fund_terms
from src.data import load_fund, short_rate_cc
from src.engine import run_account
from src.interfaces import ContractCalendar, Ending, GarchParams, Paths
from src.models import BACKCAST_N, filter_variance, newey_west_se
from src.trading_calendar import calendar_from_dates

N_LIFE = int(CONTRACT["N"])
DAY_COUNT = float(CONTRACT["day_count"])
BT = CFG.get("backtest", {})


class BacktestError(ValueError):
    pass


def _day(x) -> np.datetime64:
    return np.datetime64(pd.Timestamp(x).date(), "D")


def _fund_series(fund_name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """load_fund (cut at 19 Nov 2026) and its dates as a numpy datetime64[D] array.

    The day array is kept outside the DataFrame: pandas stores datetime64[D] as seconds.
    """
    df = load_fund(fund_name)
    return df, df["date"].to_numpy().astype("datetime64[D]")


def _cfg(key: str, value):
    if value is not None:
        return value
    if key not in BT:
        raise KeyError(f"config.toml [backtest] has no {key!r}")
    return BT[key]


def default_block_len(step: int | None = None) -> int:
    """Contracts per bootstrap block: config.toml [backtest] block_days / step, at least 1."""
    s = int(_cfg("step", step))
    return max(1, int(round(float(BT["block_days"]) / s)))


# ------------------------------------------------------------------------------------------
# Trade dates
# ------------------------------------------------------------------------------------------

def past_trade_dates(fund_name: str, *, step: int | None = None, min_history_days: int | None = None,
                     last_final=None) -> np.ndarray:
    """Trade dates t0 (datetime64[D], increasing) of past contracts on one fund.

    t0 is a trading day in the fund's price file such that
      - the contract's final date, the N-th trading day after t0 in the file (N = 251), is on or
        before last_final (default: the information cutoff, 19 Nov 2026);
      - at least min_history_days daily returns are known at close t0 (returns dated on or
        before t0; the fund's first close has none).
    Every step-th eligible day is kept, counted back from the latest eligible trade date, so the
    contract ending on the last trading day on or before last_final is always included.
    step and min_history_days default to config.toml [backtest].
    """
    step = int(_cfg("step", step))
    min_hist = int(_cfg("min_history_days", min_history_days))
    if step < 1 or min_hist < 0:
        raise ValueError("step must be >= 1 and min_history_days >= 0")
    lf = _day(CUTOFF if last_final is None else last_final)
    _, d = _fund_series(fund_name)
    rows = np.arange(len(d))
    final_row = rows + N_LIFE
    ok = (final_row < len(d)) & (rows >= min_hist)
    ok[ok] &= d[final_row[ok]] <= lf
    elig = rows[ok]
    if elig.size == 0:
        return np.array([], dtype="datetime64[D]")
    keep = elig[(elig[-1] - elig) % step == 0]
    return d[keep]


# ------------------------------------------------------------------------------------------
# Contracts
# ------------------------------------------------------------------------------------------

@dataclass
class ContractSet:
    """Past contracts on one fund, stacked as columns of one Paths.

    paths  Paths with I, dist, growth (N+1, n), dates (N+1, n), cal=None, sigma None until
           attach_sigma / with_sigma sets it
    info   one row per contract: trade_date, final_date, S0 (Close at t0, USD on today's split
           basis), n_ex_dates, sum_dist (reference units), G_N (cash growth over the life),
           r_avg (log G_N / u_N), u_N (calendar days / 365); attach_sigma adds fit_start,
           fit_end, in_sample
    rows   (N+1, n) row of each close in src.data.load_fund(fund)
    """
    fund: str
    paths: Paths
    info: pd.DataFrame
    rows: np.ndarray

    @property
    def n(self) -> int:
        return self.paths.n

    @property
    def N(self) -> int:
        return self.paths.N

    @property
    def trade_dates(self) -> np.ndarray:
        return self.paths.dates[0]

    @property
    def u(self) -> np.ndarray:
        """(N+1, n) calendar days since each contract's trade date / 365."""
        d = self.paths.dates
        return (d - d[0]).astype(np.int64) / DAY_COUNT

    def calendar(self, j: int) -> ContractCalendar:
        """Contract j's own calendar (for T10's q_schedule or a per-contract lattice)."""
        return calendar_from_dates(self.paths.dates[:, j])

    def subset(self, idx) -> "ContractSet":
        """The contracts selected by a boolean mask or integer index, in trade-date order."""
        idx = np.asarray(idx)
        cols = np.flatnonzero(idx) if idx.dtype == bool else np.sort(idx.astype(int))
        p = self.paths
        paths = Paths(I=p.I[:, cols], dist=p.dist[:, cols], growth=p.growth[:, cols],
                      sigma=None if p.sigma is None else p.sigma[:, cols], cal=None,
                      dates=p.dates[:, cols])
        return ContractSet(self.fund, paths, self.info.iloc[cols].reset_index(drop=True),
                           self.rows[:, cols])

    def with_sigma(self, sigma: np.ndarray, **info_cols) -> "ContractSet":
        """A copy with paths.sigma set (shape (N+1, n)) and extra info columns."""
        paths = dataclasses.replace(self.paths, sigma=np.asarray(sigma, dtype=float))
        info = self.info.copy()
        for k, v in info_cols.items():
            info[k] = v
        return ContractSet(self.fund, paths, info, self.rows)


def build_contracts(fund_name: str, trade_dates) -> ContractSet:
    """One past contract per trade date (see the module docstring for I, dist and growth).

    trade_dates must be strictly increasing trading days of the fund whose final date (N rows
    later) is in the price file, which ends on 19 Nov 2026.
    """
    td = np.asarray(trade_dates, dtype="datetime64[D]").ravel()
    if td.size == 0:
        raise BacktestError("no trade dates")
    if np.any(np.diff(td) <= np.timedelta64(0, "D")):
        raise BacktestError("trade dates must be strictly increasing")
    df, d = _fund_series(fund_name)
    close = df["close"].to_numpy(float)
    div = df["div"].to_numpy(float)
    j0 = np.searchsorted(d, td)
    if np.any(j0 >= len(d)) or np.any(d[np.minimum(j0, len(d) - 1)] != td):
        bad = td[(j0 >= len(d)) | (d[np.minimum(j0, len(d) - 1)] != td)][0]
        raise BacktestError(f"{fund_name}: {bad} is not a trading day in the price file")
    if np.any(j0 + N_LIFE >= len(d)):
        bad = td[j0 + N_LIFE >= len(d)][0]
        raise BacktestError(f"{fund_name}: a contract traded on {bad} ends after the last close "
                            f"in the data ({d[-1]})")

    rows = j0[None, :] + np.arange(N_LIFE + 1)[:, None]          # (N+1, n)
    S0 = close[j0]
    I = 100.0 * close[rows] / S0
    I[0] = 100.0                                                 # exactly, not 100 c / c in floats
    dist = 100.0 * div[rows] / S0
    dist[0] = 0.0                                                # H_{-1} = 0: nothing credited at t0

    r = short_rate_cc(df["date"]).to_numpy(float)                # rate known at each close
    days = np.diff(d).astype(np.int64)
    g_all = np.ones(len(d))
    g_all[1:] = np.exp(r[:-1] * days / DAY_COUNT)                # close j-1 -> j at the rate of j-1
    growth = g_all[rows]
    growth[0] = 1.0

    dates = d[rows]
    paths = Paths(I=I, dist=dist, growth=growth, sigma=None, cal=None, dates=dates)
    G_N = np.prod(growth, axis=0)
    u_N = (dates[-1] - dates[0]).astype(np.int64) / DAY_COUNT
    info = pd.DataFrame({
        "trade_date": pd.to_datetime(dates[0]),
        "final_date": pd.to_datetime(dates[-1]),
        "S0": S0,
        "n_ex_dates": (dist[1:] > 0).sum(axis=0),
        "sum_dist": dist.sum(axis=0),
        "G_N": G_N,
        "r_avg": np.log(G_N) / u_N,
        "u_N": u_N,
    })
    return ContractSet(fund_name, paths, info, rows)


# ------------------------------------------------------------------------------------------
# Volatility at each close
# ------------------------------------------------------------------------------------------

def _fit_dates(p: GarchParams) -> tuple[np.datetime64, np.datetime64]:
    try:
        return _day(p.fit_start), _day(p.fit_end)
    except (ValueError, TypeError, AttributeError):
        raise BacktestError("GarchParams need fit_start and fit_end dates (YYYY-MM-DD); got "
                            f"{p.fit_start!r}, {p.fit_end!r}") from None


def contract_sigma(fund_name: str, contracts: ContractSet,
                   params_for: Callable[[np.datetime64], GarchParams], *,
                   allow_in_sample: bool = False, returns: pd.Series | None = None) -> np.ndarray:
    """sigma[t, j], shape (N+1, n): the model's daily volatility for the step from close t to
    t + 1, known at close t, with contract j's parameters params_for(trade_date_j).

    params_for receives a numpy datetime64[D] trade date. Contracts that share a parameter set
    share one filter run. The filter starts at the parameters' fit_start (the fit window's first
    return) and its backcast uses that window's first 75 returns, so each close of a contract
    must come at least 75 returns after fit_start; this holds whenever the fit window ends
    before t0. Raises BacktestError if a contract's parameters were fitted on data after its
    trade date, unless allow_in_sample=True.

    returns: daily total returns indexed by date, replacing load_fund's (tests use it to
    change returns after a close and check that sigma at that close does not move).
    """
    if contracts.fund != fund_name:
        raise BacktestError(f"contracts are on {contracts.fund}, not {fund_name}")
    return _sigma_and_params(contracts, params_for, allow_in_sample, returns)[0]


def _sigma_and_params(contracts: ContractSet, params_for, allow_in_sample: bool,
                      returns: pd.Series | None) -> tuple[np.ndarray, list[GarchParams]]:
    """contract_sigma's work; also returns each contract's parameters (params_for is called
    once per contract, since a caller may fit on demand)."""
    df, d = _fund_series(contracts.fund)
    if returns is None:
        ret = df["total_ret"].to_numpy(float)
    else:
        ret = pd.Series(returns).reindex(pd.DatetimeIndex(df["date"])).to_numpy(float)
        if np.any(~np.isfinite(ret[1:])):
            raise BacktestError("returns must cover every close of the fund after the first")

    td = contracts.trade_dates
    groups: dict[GarchParams, list[int]] = {}
    plist: list[GarchParams] = []
    for j, t0 in enumerate(td):
        p = params_for(t0)
        if not isinstance(p, GarchParams):
            raise BacktestError(f"params_for({t0}) returned {type(p).__name__}, not GarchParams")
        plist.append(p)
        if not allow_in_sample and _fit_dates(p)[1] > t0:
            raise BacktestError(f"parameters for the contract traded on {t0} were fitted to "
                                f"{p.fit_end}: in-sample (pass allow_in_sample=True and label it)")
        groups.setdefault(p, []).append(j)

    sigma = np.empty((contracts.N + 1, contracts.n))
    for p, cols in groups.items():
        a = max(1, int(np.searchsorted(d, _fit_dates(p)[0])))    # first return of the fit window
        s, s_next = filter_variance(p, ret[a:])
        sig = np.append(s, s_next)          # sig[k]: SD of return row a + k, known at row a + k - 1
        rows = contracts.rows[:, cols]
        if np.any(rows[0] + 1 - a < BACKCAST_N):
            bad = td[cols][np.argmax(rows[0] + 1 - a < BACKCAST_N)]
            raise BacktestError(f"contract traded on {bad} starts within {BACKCAST_N} returns of the "
                                f"fit window's start ({p.fit_start}); the backcast would look ahead")
        sigma[:, cols] = sig[rows + 1 - a]
    return sigma, plist


def attach_sigma(contracts: ContractSet, params_for: Callable[[np.datetime64], GarchParams], *,
                 allow_in_sample: bool = False, returns: pd.Series | None = None) -> ContractSet:
    """contracts with paths.sigma = contract_sigma(...), and info columns fit_start, fit_end
    and in_sample (the parameters were fitted on data after the trade date)."""
    sigma, ps = _sigma_and_params(contracts, params_for, allow_in_sample, returns)
    fit_end = pd.to_datetime([p.fit_end for p in ps])
    return contracts.with_sigma(
        sigma, fit_start=pd.to_datetime([p.fit_start for p in ps]), fit_end=fit_end,
        in_sample=np.asarray(fit_end > contracts.info["trade_date"].to_numpy()))


def refit_dates(fund_name: str, trade_dates, *, months: int | None = None) -> np.ndarray:
    """For each trade date, the date of the refit it uses: the latest period-end on or before it.

    Period ends are the fund's last trading day of each block of `months` calendar months,
    aligned to the calendar year (months = 3: the last trading day of March, June, September
    and December). A trade date that is itself a period end uses its own close, since a
    decision at close t may use data up to and including close t. months defaults to
    config.toml [backtest] refit_months. Raises if a trade date precedes the first period end.
    """
    m = int(_cfg("refit_months", months))
    if m < 1 or 12 % m:
        raise ValueError("months must divide 12")
    df, d = _fund_series(fund_name)
    dates = pd.DatetimeIndex(df["date"])
    period = np.asarray(dates.year * (12 // m) + (dates.month - 1) // m)
    # last close of each period; for the incomplete period at the cutoff this is 19 Nov 2026,
    # which no earlier trade date can map to
    last = np.r_[period[1:] != period[:-1], True]
    ends = d[last]
    td = np.asarray(trade_dates, dtype="datetime64[D]")
    k = np.searchsorted(ends, td, side="right") - 1
    if np.any(k < 0):
        raise BacktestError(f"trade date {td[k < 0][0]} is before the first refit date {ends[0]}")
    return ends[k]


# ------------------------------------------------------------------------------------------
# Running a hedge on past contracts
# ------------------------------------------------------------------------------------------

def evaluate(contracts: ContractSet, H: np.ndarray, ending: Ending, P: float, K: float,
             c: float) -> pd.DataFrame:
    """Per-contract results of the handout's account (src.engine.run_account).

    Columns: trade_date, final_date, end_date (date of tau), tau, knocked_out, exercised,
    I_tau, payoff (undiscounted), payoff_disc, gains_disc, C_disc, C (undiscounted), W, X.
    All in dollars per contract, discounted to the trade date with the contract's DTB3 cash
    index. Raises BacktestError if X = gains_disc - payoff_disc - C_disc fails on any contract.
    """
    p = contracts.paths
    res = run_account(p, H, ending, P, K, c)
    X = res.W - P
    split = res.gains_disc - res.payoff_disc - res.C_disc
    err = np.abs(X - split)
    tol = 1e-9 * (1.0 + np.abs(X) + np.abs(res.gains_disc))
    if np.any(err > tol):
        j = int(np.argmax(err - tol))
        raise BacktestError(f"X split fails on the contract traded on {contracts.trade_dates[j]}: "
                            f"X = {X[j]}, gains - payoff - costs = {split[j]}")
    cols = np.arange(p.n)
    tau = ending.tau
    return pd.DataFrame({
        "trade_date": contracts.info["trade_date"].to_numpy(),
        "final_date": contracts.info["final_date"].to_numpy(),
        "end_date": pd.to_datetime(p.dates[tau, cols]),
        "tau": tau,
        "knocked_out": ending.knocked_out,
        "exercised": ending.exercised,
        "I_tau": p.I[tau, cols],
        "payoff": res.payoff,
        "payoff_disc": res.payoff_disc,
        "gains_disc": res.gains_disc,
        "C_disc": res.C_disc,
        "C": res.C,
        "W": res.W,
        "X": X,
    })


def run_policy(contracts: ContractSet, policy, rule, target, terms: dict | None = None) -> pd.DataFrame:
    """ending = rule.end(paths, B, K); H = policy.positions(paths, ending, target); evaluate.

    terms: B, K, P and c; default src.config.fund(contracts.fund). Adds columns policy and rule.
    """
    t = fund_terms(contracts.fund) if terms is None else terms
    ending = rule.end(contracts.paths, t["B"], t["K"])
    H = policy.positions(contracts.paths, ending, target)
    out = evaluate(contracts, H, ending, t["P"], t["K"], t["c"])
    out.insert(0, "rule", rule.name)
    out.insert(0, "policy", policy.name)
    return out


# ------------------------------------------------------------------------------------------
# Standard errors
# ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BootstrapResult:
    """estimate = stat(x); se = SD of the draws; draws has shape (n_boot,) or (n_boot, k)."""
    estimate: float | np.ndarray
    se: float | np.ndarray
    draws: np.ndarray
    block_len: int
    n: int


def block_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """One circular-block resample of 0..n-1: ceil(n / block_len) blocks of consecutive
    indices, each starting at a uniform random index and wrapping past n - 1 to 0, cut to n."""
    n_blocks = -(-n // block_len)
    starts = rng.integers(0, n, size=n_blocks)
    return ((starts[:, None] + np.arange(block_len)[None, :]) % n).ravel()[:n]


def block_bootstrap(x, *, block_len: int, n_boot: int, rng: np.random.Generator,
                    stat: Callable = np.mean) -> BootstrapResult:
    """Circular block bootstrap of stat over x, ordered in time (rows of x are resampled).

    x: shape (n,) or (n, k). stat maps a resampled array of the same shape to a number or a
    1-d array (several statistics on the same draws). block_len = 1 is the iid bootstrap.
    With few blocks (n / block_len below about 10) the SE is biased down; say so when quoting it.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    block_len = int(block_len)
    if not 1 <= block_len <= n:
        raise ValueError(f"block_len must be in 1..{n}; got {block_len}")
    if n_boot < 2:
        raise ValueError("n_boot must be at least 2")
    est = stat(x)
    draws = np.array([stat(x[block_indices(n, block_len, rng)]) for _ in range(int(n_boot))])
    se = np.std(draws, axis=0, ddof=1)
    if np.ndim(est) == 0:
        return BootstrapResult(float(est), float(se), draws, block_len, n)
    return BootstrapResult(np.asarray(est, float), se, draws, block_len, n)


SUMMARY_COLS = ["X", "payoff_disc", "gains_disc", "C_disc", "C"]


def _summary_stats(a: np.ndarray) -> np.ndarray:
    m = a.mean(axis=0)
    return np.array([m[0], a[:, 0].std(ddof=1), m[1], m[2], m[3], m[4]])


def summarize_backtest(table: pd.DataFrame, *, block_len: int, n_boot: int,
                       rng: np.random.Generator) -> dict:
    """Headline statistics of one policy on past contracts, with circular-block-bootstrap SEs.

    table: evaluate()'s output, one row per contract, in trade-date order. All statistics are
    computed on the same bootstrap draws. Returns n_contracts, first_trade_date,
    last_trade_date, block_len, n_boot, n_blocks (contracts / block_len, about the number of
    independent years), and value and se_ for mean_X, sd_X, mean_payoff (discounted),
    mean_gains (discounted), mean_costs (discounted) and mean_C (undiscounted costs). Also
    se_mean_X_iid (as if contracts were independent) and se_mean_X_nw (Newey-West with
    block_len lags) for comparison, and the fractions knocked out and exercised.
    T15 registers mean_X, sd_X, mean_payoff, mean_gains, mean_costs and n_contracts.
    """
    td = pd.to_datetime(table["trade_date"])
    if not td.is_monotonic_increasing or td.duplicated().any():
        raise BacktestError("table must be in strictly increasing trade-date order")
    a = table[SUMMARY_COLS].to_numpy(float)
    n = len(a)
    b = block_bootstrap(a, block_len=block_len, n_boot=n_boot, rng=rng, stat=_summary_stats)
    names = ["mean_X", "sd_X", "mean_payoff", "mean_gains", "mean_costs", "mean_C"]
    out = {"n_contracts": n,
           "first_trade_date": str(td.iloc[0].date()), "last_trade_date": str(td.iloc[-1].date()),
           "block_len": int(block_len), "n_boot": int(n_boot), "n_blocks": n / block_len}
    for i, k in enumerate(names):
        out[k] = float(b.estimate[i])
        out[f"se_{k}"] = float(b.se[i])
    out["se_mean_X_iid"] = float(a[:, 0].std(ddof=1) / np.sqrt(n))
    out["se_mean_X_nw"] = float(newey_west_se(a[:, 0], lags=min(int(block_len), n - 1)))
    out["frac_knocked_out"] = float(np.mean(table["knocked_out"]))
    out["frac_exercised"] = float(np.mean(table["exercised"]))
    return out
