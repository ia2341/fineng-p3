"""Out-of-sample refits and model predictions for the past-contract test (T15).

    settings(quick=None)                       config.toml [backtest_run], quick keys applied
    returns_upto(fund, R)                      total returns loaded with cutoff=R (asserted)
    rate_at(R)                                 DTB3, continuously compounded, known at close R
    model_calendar(fund, R)                    the N + 1 trading days from R in the price file
    build_refit(fund, R, ...) -> Refit         GJR-GARCH-t, exercise rule and lattice target at R
    predict_contract(refit, policy, ...)       the model's distribution of W for one contract
    run_fund(fund, trade_dates, spec, ...)     every refit and contract of one fund
    cash_growth_check(contracts)               G_N recomputed from DTB3, independently of T12

Design (DECISIONS.md, 2026-12-07, T15 entries; proposed). A past contract traded on t0 uses the
refit at R = src.backtest.refit_dates(t0): the last quarter end on or before t0. At R, with data
loaded through src.data.load_fund(fund, cutoff=R) and DTB3 through short_rate_cc(cutoff=R):

  - GJR-GARCH-t is refitted by maximum likelihood (src.models.fit_gjr) on the fund's total
    returns from its first return to R (the "full" window of config.toml [returns]).
  - The holder's exercise rule is refitted: LSMC (src.exercise.LSMCRule.fit) with the frozen
    forward rule's basis, on n_lsmc GJR-GARCH-t paths simulated from R's parameters, R's DTB3
    rate and the distribution schedule as of R (src.distributions.q_schedule(asof=R)).
  - The lattice delta table is rebuilt for R's calendar, DTB3 rate and distribution schedule
    (target = "refit"), or T2's forward table is used as a stated approximation
    (target = "forward").
  - The hedge is the chosen HedgeSpec built with R's parameters (spec.policy(params_R)), so
    GarchAverageVol forecasts with what was known at R. The hedge's family and its k and w are
    T14's, chosen with information to 19 Nov 2026: that one choice is in sample.

The model calendar at R is the dates of the next N rows of the price file: trading days only,
no prices. The exchange sets its holidays years ahead; the rare unscheduled closures (Hurricane
Sandy, national days of mourning) move a step length by a day.

Model prediction (predict_contract). For contract j the model at its trade date predicts the
distribution of W: n_predict GJR-GARCH-t paths with R's parameters started at sigma_t0 (the
filtered volatility known at close t0), on the contract's own calendar, at DTB3 known at t0 held
constant (the forward model's constant r), with q_schedule(asof=t0); R's exercise rule, R's
target and the same hedge, through the account engine. Its mean, SD and quantiles of X = W - P
and the share of model paths below the realized W (the probability integral transform) say
where the realized X falls in the model's predicted distribution.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import backtest as BT
from src.config import CFG, CONTRACT, quick_mode, rng
from src.config import fund as fund_terms
from src.data import load_fund, short_rate_cc
from src.distributions import q_schedule
from src.engine import run_account
from src.exercise import LSMCRule
from src.interfaces import ContractCalendar, GarchParams
from src.lattice import LatticeTarget, build_target, load_target, table_settings
from src.models import GarchFit, fit_gjr
from src.policies import GarchAverageVol, Unhedged
from src.simulate import simulate_paths_with_info
from src.trading_calendar import calendar_from_dates

N_LIFE = int(CONTRACT["N"])
TARGETS = ("refit", "forward")
TABLE_SETTINGS = ("full", "quick")


class RefitError(RuntimeError):
    pass


def settings(quick: bool | None = None) -> dict:
    """config.toml [backtest_run]; in quick mode the keys of [backtest_run.quick] replace the
    full-size ones."""
    q = quick_mode() if quick is None else quick
    sec = CFG["backtest_run"]
    out = {k: v for k, v in sec.items() if k != "quick"}
    out.setdefault("n_boot", CFG["backtest"]["n_boot"])
    out.setdefault("block_days", CFG["backtest"]["block_days"])
    if q:
        out.update(sec.get("quick", {}))
    out["quick"] = bool(q)
    if out["target"] not in TARGETS:
        raise ValueError(f"[backtest_run] target must be one of {TARGETS}")
    if out["target_settings"] not in TABLE_SETTINGS:
        raise ValueError(f"[backtest_run] target_settings must be one of {TABLE_SETTINGS}")
    return out


def _day(x) -> np.datetime64:
    return np.datetime64(pd.Timestamp(x).date(), "D")


def _date(x) -> dt.date:
    return pd.Timestamp(x).date()


def _days(x) -> int:
    """Days since 1970-01-01, for seed offsets."""
    return int(_day(x).astype(np.int64))


# ------------------------------------------------------------------------------------------
# Data known at a refit date
# ------------------------------------------------------------------------------------------

def returns_upto(fund_name: str, R) -> pd.Series:
    """Daily total returns of the fund up to and including close R, indexed by date.

    Loaded with src.data.load_fund(fund, cutoff=R); raises RefitError if any row after R
    reached the result or if R is not a close of the fund.
    """
    cut = _date(R)
    df = load_fund(fund_name, cutoff=cut)
    if df.empty or df["date"].max() > pd.Timestamp(cut):
        raise RefitError(f"{fund_name}: data after the refit date {cut} reached the fit")
    if df["date"].iloc[-1] != pd.Timestamp(cut):
        raise RefitError(f"{fund_name}: {cut} is not a close of the fund")
    return df.set_index("date")["total_ret"].dropna()


def rate_at(R) -> float:
    """DTB3 as a continuously compounded rate, the last value published on or before R,
    loaded with cutoff=R."""
    cut = _date(R)
    s = short_rate_cc([pd.Timestamp(cut)], cutoff=cut)
    return float(s.iloc[0])


def model_calendar(fund_name: str, R) -> ContractCalendar:
    """Close R and the next N trading days of the fund's price file (dates only)."""
    d = load_fund(fund_name)["date"].to_numpy().astype("datetime64[D]")
    j = int(np.searchsorted(d, _day(R)))
    if j >= len(d) or d[j] != _day(R) or j + N_LIFE >= len(d):
        raise RefitError(f"{fund_name}: no {N_LIFE} trading days after {R} in the price file")
    return calendar_from_dates(d[j:j + N_LIFE + 1])


# Largest alpha + asym < 0 treated as the optimizer's constraint tolerance. SLSQP's ftol does not
# bound how far it misses an inequality constraint. Under Python 3.13 GLD's 2007-2008 fits missed
# by about 1e-10; in the pinned 3.12 rebuild the 2008-03-31 fit missed by 5.9e-8. A miss of
# 1e-6 changes the next variance by at most 1e-6 * e^2, a relative change of 1e-6 * z^2.
PROJECT_TOL = 1e-6


def fit_params(fund_name: str, R) -> GarchFit:
    """GJR-GARCH-t fitted on every total return of the fund up to close R.

    SLSQP meets the constraint alpha + asym >= 0 only to its tolerance: GLD's fits to 2007 and
    2008 sit on it with alpha + asym between -1e-10 and -6e-8, which the simulator refuses. A shortfall
    below PROJECT_TOL is projected onto the constraint (asym = -alpha) and flagged in
    at_bound as "asym_projected"; a larger one raises.
    """
    fit = fit_gjr(returns_upto(fund_name, R), asym=True, dist="t")
    if _day(fit.params.fit_end) != _day(R):
        raise RefitError(f"{fund_name}: fit ends {fit.params.fit_end}, not at the refit date {R}")
    p = fit.params
    if p.alpha + p.asym < 0:
        if p.alpha + p.asym < -PROJECT_TOL:
            raise RefitError(f"{fund_name} at {R}: alpha + asym = {p.alpha + p.asym:.2e} < 0")
        fit.params = dataclasses.replace(p, asym=-p.alpha)
        fit.est["asym"] = -p.alpha
        fit.at_bound.append("asym_projected")
    return fit


def build_table(fund_name: str, cal: ContractCalendar, r: float, q: np.ndarray,
                which: str = "full") -> LatticeTarget:
    """The lattice delta table for a calendar, rate and distribution schedule, at the
    [lattice] settings (which="full") or [lattice.quick] (which="quick")."""
    t = fund_terms(fund_name)
    K, B = float(t["K"]), float(t["B"])
    S = table_settings(which == "quick")
    return build_target(K, B, r, cal, S["sigmas"], q_sched=q, american=True,
                        base_sigma=float(S["base_sigma"]), n_I=int(S["n_I"]),
                        I_lo=float(S["I_lo_frac"]) * K, nodes_per_sd=int(S["nodes_per_sd"]),
                        width_sd=float(S["width_sd"]))


# ------------------------------------------------------------------------------------------
# A refit
# ------------------------------------------------------------------------------------------

@dataclass
class Refit:
    """Everything the desk would have fitted at close R."""
    fund: str
    date: np.datetime64
    fit: GarchFit
    r: float
    cal: ContractCalendar
    q: np.ndarray
    rule: LSMCRule
    target: LatticeTarget
    target_kind: str
    seconds: dict = field(default_factory=dict)
    n_nonpositive_level: int = 0

    @property
    def params(self) -> GarchParams:
        return self.fit.params

    def row(self) -> dict:
        p = self.params
        ex = np.flatnonzero(self.q)
        return {"fund": self.fund, "refit_date": pd.Timestamp(self.date), "fit_start": p.fit_start,
                "fit_end": p.fit_end, "n_returns": self.fit.n, "converged": self.fit.converged,
                "at_bound": ";".join(self.fit.at_bound),
                "omega": p.omega, "alpha": p.alpha, "asym": p.asym, "beta": p.beta, "nu": p.nu,
                "mu": p.mu_fit, "persistence": self.fit.persistence,
                "sigma_R_ann": p.sigma1 * np.sqrt(252),
                "longrun_vol_ann": self.fit.uncond_sd * np.sqrt(252),
                "r_dtb3_cc": self.r, "n_ex_dates": int(ex.size),
                "q_per_event": float(self.q[ex[0]]) if ex.size else 0.0,
                "rule_basis": self.rule.basis, "rule_sigma_scale": self.rule.sigma_scale,
                "rule_n_paths": int(self.rule.meta.get("n_paths_fit", 0)),
                "rule_in_sample_value": self.rule.in_sample_value,
                "target": self.target_kind, "lsmc_n_nonpositive_level": self.n_nonpositive_level,
                **{f"seconds_{k}": round(v, 3) for k, v in self.seconds.items()}}


def build_refit(fund_name: str, R, *, basis: str, n_lsmc: int, target: str = "refit",
                target_settings: str = "full", lsmc_extra: int = 0,
                forward_target: LatticeTarget | None = None) -> Refit:
    """Fit the return model, the exercise rule and (target="refit") the lattice table at R.

    lsmc paths: rng("lsmc", fund, extra=lsmc_extra + days since 1970 of R), so each refit date
    has its own stream, apart from the forward lsmc set (extra 0).
    """
    t = fund_terms(fund_name)
    K, B = float(t["K"]), float(t["B"])
    R = _day(R)
    sec = {}
    t0 = time.time()
    fit = fit_params(fund_name, R)
    sec["fit"] = time.time() - t0
    r = rate_at(R)
    cal = model_calendar(fund_name, R)
    q = q_schedule(fund_name, cal, asof=R)
    t0 = time.time()
    paths, info = simulate_paths_with_info(n_lsmc, cal, r, q, fit.params,
                                           rng("lsmc", fund_name, extra=lsmc_extra + _days(R)))
    rule = LSMCRule.fit(paths, B, K, basis=basis,
                        meta={"fund": fund_name, "refit_date": str(R), "fit_end": fit.params.fit_end})
    del paths
    sec["lsmc"] = time.time() - t0
    t0 = time.time()
    if target == "refit":
        tg = build_table(fund_name, cal, r, q, target_settings)
        kind = f"refit_{target_settings}"
    elif target == "forward":
        tg = forward_target if forward_target is not None else load_target(fund_name)
        kind = "forward"
    else:
        raise ValueError(f"target must be one of {TARGETS}")
    sec["target"] = time.time() - t0
    return Refit(fund_name, R, fit, r, cal, q, rule, tg, kind, sec, info.n_nonpositive_level)


# ------------------------------------------------------------------------------------------
# The model's prediction for one past contract
# ------------------------------------------------------------------------------------------

def predict_contract(refit: Refit, policy, cal: ContractCalendar, sigma0: float, r0: float,
                     q: np.ndarray, n: int, gen: np.random.Generator) -> dict:
    """The model's W on n simulated paths for one contract, as known at its trade date.

    Returns W (n,), gains_disc (n,) and n_nonpositive_level.
    """
    t = fund_terms(refit.fund)
    K, B, P, c = float(t["K"]), float(t["B"]), float(t["P"]), float(t["c"])
    params = dataclasses.replace(refit.params, sigma1=float(sigma0))
    paths, info = simulate_paths_with_info(n, cal, r0, q, params, gen)
    ending = refit.rule.end(paths, B, K)
    H = policy.positions(paths, ending, refit.target)
    res = run_account(paths, H, ending, P, K, c)
    return {"W": res.W, "gains_disc": res.gains_disc, "n_nonpositive_level": info.n_nonpositive_level}


def predictive_stats(W_model: np.ndarray, W_real: float, P: float, quantiles=(0.05, 0.95)) -> dict:
    """Mean, SD and quantiles of the model's X = W - P, and where the realized X falls."""
    X = W_model - P
    sd = float(np.std(X, ddof=1))
    out = {"model_mean_X": float(X.mean()), "model_sd_W": sd,
           "model_se_mean_X": sd / np.sqrt(len(X)),
           "pit": float(np.mean(W_model <= W_real)),
           "z_model": (W_real - P - float(X.mean())) / sd if sd > 0 else np.nan}
    for p in quantiles:
        out[f"model_q{int(round(100 * p)):02d}_X"] = float(np.quantile(X, p))
    return out


# ------------------------------------------------------------------------------------------
# One fund
# ------------------------------------------------------------------------------------------

def clamp_counts(contracts: BT.ContractSet, ending, refit: Refit, vol_input: str) -> tuple[int, int]:
    """(clamped, live) (close, contract) states for the volatility the hedge reads."""
    N = contracts.N
    avg = GarchAverageVol(refit.params)
    lo, hi = refit.target.sigma_range
    clamped = live = 0
    for t in range(N):
        idx = np.flatnonzero(ending.tau > t)
        if idx.size == 0:
            break
        s = contracts.paths.sigma[t, idx]
        v = avg(t, s, N) if vol_input == "garch_avg" else s
        clamped += int(np.sum((v < lo) | (v > hi)))
        live += idx.size
    return clamped, live


@dataclass
class FundRun:
    fund: str
    contracts: pd.DataFrame          # one row per contract, full precision
    refits: pd.DataFrame             # one row per refit date
    gains_model: np.ndarray          # mean discounted gains of each contract's model paths
    max_split_err: float
    max_unhedged_err: float
    clamped: int
    live: int
    n_nonpositive_level: int


def run_fund(fund_name: str, trade_dates, spec, S: dict, *, log=print) -> FundRun:
    """Every refit and past contract of one fund (S from settings()).

    spec: the chosen src.hedge_choice.HedgeSpec. Contracts are processed one refit group at a
    time, so one lattice table is in memory at once.
    """
    terms = fund_terms(fund_name)
    B, K, P = float(terms["B"]), float(terms["K"]), float(terms["P"])
    td = np.asarray(trade_dates, dtype="datetime64[D]")
    rd = BT.refit_dates(fund_name, td, months=int(S["refit_months"]))
    contracts = BT.build_contracts(fund_name, td)
    from src.exercise import load_frozen_rule
    basis = load_frozen_rule(fund_name).basis
    fwd = load_target(fund_name) if S["target"] == "forward" else None
    r0_all = short_rate_cc(pd.to_datetime(td)).to_numpy(float)   # each the last value on or before t0

    rows, refit_rows, gains_model = [], [], []
    max_err = max_unh = 0.0
    clamped = live = n_bad = 0
    for R in np.unique(rd):
        t_start = time.time()
        idx = np.flatnonzero(rd == R)
        ref = build_refit(fund_name, R, basis=basis, n_lsmc=int(S["n_lsmc"]), target=S["target"],
                          target_settings=S["target_settings"], lsmc_extra=int(S["lsmc_extra"]),
                          forward_target=fwd)
        n_bad += ref.n_nonpositive_level
        sub = BT.attach_sigma(contracts.subset(idx), lambda t0, p=ref.params: p)
        if sub.info["in_sample"].any():
            raise RefitError(f"{fund_name}: a contract uses parameters fitted after its trade date")
        policy = spec.policy(ref.params)
        hedged = BT.run_policy(sub, policy, ref.rule, ref.target)
        unh = BT.run_policy(sub, Unhedged(), ref.rule, None)
        split = hedged["gains_disc"] - hedged["payoff_disc"] - hedged["C_disc"]
        max_err = max(max_err, float(np.max(np.abs(hedged["X"] - split))))
        max_unh = max(max_unh, float(np.max(np.abs(unh["X"] + hedged["payoff_disc"]))))
        ending = ref.rule.end(sub.paths, B, K)
        c, lv = clamp_counts(sub, ending, ref, spec.vol_input)
        clamped += c
        live += lv

        t_pred = time.time()
        for k, j in enumerate(idx):
            t0 = td[j]
            cal_j = sub.calendar(k)
            q_j = q_schedule(fund_name, cal_j, asof=t0)
            s0 = float(sub.paths.sigma[0, k])
            gen = rng("backtest", fund_name, extra=int(S["predict_extra"]) + _days(t0))
            pr = predict_contract(ref, policy, cal_j, s0, float(r0_all[j]), q_j,
                                  int(S["n_predict"]), gen)
            n_bad += pr["n_nonpositive_level"]
            gains_model.append(pr["gains_disc"])
            h = hedged.iloc[k]
            rows.append({
                "fund": fund_name, "trade_date": h["trade_date"], "final_date": h["final_date"],
                "refit_date": pd.Timestamp(R), "fit_end": sub.info["fit_end"].iloc[k],
                "S0": sub.info["S0"].iloc[k], "sigma_t0_ann": s0 * np.sqrt(252),
                "r_t0": float(r0_all[j]), "r_avg": sub.info["r_avg"].iloc[k],
                "G_N": sub.info["G_N"].iloc[k], "u_N": sub.info["u_N"].iloc[k],
                "n_ex_dates": int(sub.info["n_ex_dates"].iloc[k]),
                "sum_dist": sub.info["sum_dist"].iloc[k],
                "end_date": h["end_date"], "tau": int(h["tau"]), "knocked_out": bool(h["knocked_out"]),
                "exercised": bool(h["exercised"]), "I_tau": h["I_tau"],
                "payoff": h["payoff"], "payoff_disc": h["payoff_disc"], "gains_disc": h["gains_disc"],
                "C_disc": h["C_disc"], "C": h["C"], "W": h["W"], "X": h["X"],
                "X_unhedged": float(unh["X"].iloc[k]),
                **predictive_stats(pr["W"], float(h["W"]), P, tuple(S["quantiles"])),
            })
        row = ref.row()
        row.update({"n_contracts": int(idx.size), "first_trade_date": pd.Timestamp(td[idx[0]]),
                    "last_trade_date": pd.Timestamp(td[idx[-1]]),
                    "seconds_predict": round(time.time() - t_pred, 3),
                    "seconds_total": round(time.time() - t_start, 3)})
        refit_rows.append(row)
        log(f"  {fund_name} refit {R}: {idx.size} contracts, persistence "
            f"{ref.fit.persistence:.4f}, r {ref.r:.4f}, {row['seconds_total']:.1f} s")
        del ref, sub, hedged, unh
    g = np.array([x.mean() for x in gains_model])
    return FundRun(fund_name, pd.DataFrame(rows), pd.DataFrame(refit_rows), g, max_err, max_unh,
                   clamped, live, n_bad)


# ------------------------------------------------------------------------------------------
# Independent check of the cash growth
# ------------------------------------------------------------------------------------------

def cash_growth_check(contracts_table: pd.DataFrame, fund_name: str) -> float:
    """Largest relative gap between each contract's G_N and the product of DTB3 growth factors
    recomputed here from the raw file: rate known at close t - 1 times calendar days / 365."""
    d = load_fund(fund_name)["date"]
    days = d.to_numpy().astype("datetime64[D]")
    r = short_rate_cc(d).to_numpy(float)
    logg = np.r_[0.0, r[:-1] * np.diff(days).astype(np.int64) / float(CONTRACT["day_count"])]
    cum = np.cumsum(logg)
    j0 = np.searchsorted(days, contracts_table["trade_date"].to_numpy().astype("datetime64[D]"))
    G = np.exp(cum[j0 + N_LIFE] - cum[j0])
    return float(np.max(np.abs(G / contracts_table["G_N"].to_numpy(float) - 1.0)))
