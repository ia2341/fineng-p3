"""T12: past contracts, their volatility, the split of X, and block-bootstrap standard errors
(src/backtest.py)."""
import math
import time

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import backtest as BT
from src.config import CONTRACT, CUTOFF, fund, rng
from src.data import load_dividends, load_fund
from src.data_io import load_raw_csv
from src.exercise import EuropeanRule, LSMCRule, knockout_time
from src.interfaces import GarchParams
from src.models import filter_variance
from src.policies import DailyDelta, Unhedged
from src.simulate import simulate_paths
from src.trading_calendar import contract_calendar

N = int(CONTRACT["N"])
CUT = np.datetime64(CUTOFF, "D")


def fund_days(f):
    return load_fund(f)["date"].to_numpy().astype("datetime64[D]")


class BSTarget:
    """Black-Scholes put delta at a constant daily volatility (a stand-in target, no barrier)."""

    def __init__(self, sigma=0.012, K=85.0, N=N):
        self.sigma, self.K, self.N = sigma, K, N

    def _d1(self, t, I, sigma):
        s = self.sigma if sigma is None else np.asarray(sigma, float)
        m = max(self.N - t, 0.5)
        return (np.log(I / self.K) + 0.5 * s * s * m) / (s * math.sqrt(m)), s, m

    def opt_delta(self, t, I, sigma=None):
        d1, _, _ = self._d1(t, I, sigma)
        return stats.norm.cdf(d1) - 1.0

    def opt_gamma(self, t, I, sigma=None):
        d1, s, m = self._d1(t, I, sigma)
        return stats.norm.pdf(d1) / (I * s * math.sqrt(m))


@pytest.fixture(scope="module")
def vti():
    return BT.build_contracts("VTI", BT.past_trade_dates("VTI", step=20, min_history_days=0))


# ------------------------------------------------------------------ trade dates

def test_past_trade_dates_respect_N_cutoff_step_and_history():
    d = fund_days("GLD")
    td = BT.past_trade_dates("GLD", step=5, min_history_days=300)
    rows = np.searchsorted(d, td)
    assert np.all(d[rows] == td)
    assert np.all(np.diff(rows) == 5)
    assert rows[0] >= 300 and rows[0] - 5 < 300            # no eligible date skipped at the start
    assert np.all(d[rows + N] <= CUT)
    assert d[rows[-1] + N] == d[d <= CUT][-1]               # latest contract ends on the last close
    assert td[-1] == np.datetime64("2025-11-19")            # 251 closes before 19 Nov 2026

    lf = np.datetime64("2020-06-30")
    td2 = BT.past_trade_dates("GLD", step=1, min_history_days=0, last_final=lf)
    r2 = np.searchsorted(d, td2)
    assert r2[0] == 0 and np.all(np.diff(r2) == 1)
    assert d[r2[-1] + N] <= lf < d[r2[-1] + N + 1]
    # the defaults come from config.toml [backtest]
    assert np.array_equal(BT.past_trade_dates("GLD"),
                          BT.past_trade_dates("GLD", step=BT.BT["step"],
                                              min_history_days=BT.BT["min_history_days"]))


# ------------------------------------------------------------------ contracts

@pytest.mark.parametrize("f", ["VTI", "GLD", "XLK"])
def test_contracts_are_valid_paths(f):
    td = BT.past_trade_dates(f, step=97, min_history_days=0)
    cs = BT.build_contracts(f, td)
    p = cs.paths
    p.validate()
    assert p.I.shape == (N + 1, len(td)) and p.growth.shape == p.I.shape and p.cal is None
    assert np.all(p.I[0] == 100.0)
    assert np.all(p.dates[0] == td) and np.all(p.dates[-1] <= CUT)
    assert np.all(np.diff(p.dates, axis=0) > np.timedelta64(0, "D"))
    assert np.all(pd.to_datetime(p.dates[-1]) == cs.info["final_date"])
    d = fund_days(f)
    close = load_fund(f)["close"].to_numpy()
    j = len(td) // 2
    rows = np.searchsorted(d, p.dates[:, j])
    assert np.allclose(p.I[:, j], 100 * close[rows] / close[rows[0]], rtol=0, atol=1e-12)
    assert cs.calendar(j).N == N and np.isclose(cs.calendar(j).u[-1], cs.info["u_N"][j])
    assert np.allclose(cs.u[-1], cs.info["u_N"]) and cs.info["u_N"].between(0.98, 1.02).all()
    sub = cs.subset(np.arange(cs.n) % 2 == 0)
    assert sub.n == (cs.n + 1) // 2 and np.array_equal(sub.paths.I, p.I[:, ::2])


def test_vti_distribution_on_its_ex_date_only():
    dv = load_dividends("VTI")
    ex = dv["date"].to_numpy().astype("datetime64[D]")
    amt = dv["div"].to_numpy()
    t0 = np.datetime64("2024-03-22")                        # itself an ex-date (0.911 a share)
    assert t0 in ex
    cs = BT.build_contracts("VTI", [np.datetime64("2023-06-01"), t0])
    S0 = cs.info["S0"].to_numpy()
    for j in range(2):
        dates, dist = cs.paths.dates[:, j], cs.paths.dist[:, j]
        on = np.isin(dates, ex)
        on[0] = False                                       # H_{-1} = 0: t0's distribution is not ours
        expect = np.zeros(N + 1)
        expect[on] = 100 * amt[np.searchsorted(ex, dates[on])] / S0[j]
        assert np.array_equal(dist, expect)
        assert cs.info["n_ex_dates"][j] == on.sum() >= 3
    assert cs.paths.dist[0, 1] == 0.0
    assert not np.isclose(cs.paths.dist[:, 1], 100 * 0.911 / S0[1]).any()
    # 2023-06-23 (0.827) is the first ex-date of the first contract
    t = int(np.flatnonzero(cs.paths.dates[:, 0] == np.datetime64("2023-06-23"))[0])
    assert math.isclose(cs.paths.dist[t, 0], 100 * 0.827 / S0[0], rel_tol=1e-12)


def test_gld_has_no_distributions():
    cs = BT.build_contracts("GLD", BT.past_trade_dates("GLD", step=50, min_history_days=0))
    assert np.all(cs.paths.dist == 0) and np.all(cs.info["n_ex_dates"] == 0)


def test_xlk_contract_through_the_split_has_no_jump():
    # XLK split 2-for-1, trading split-adjusted from 5 Dec 2025 (AGENTS.md); the contract traded
    # 19 Nov 2025 runs to 19 Nov 2026 and spans it
    cs = BT.build_contracts("XLK", [np.datetime64("2025-11-19")])
    dates, I = cs.paths.dates[:, 0], cs.paths.I[:, 0]
    t = int(np.flatnonzero(dates == np.datetime64("2025-12-05"))[0])
    assert abs(I[t] / I[t - 1] - 1) < 0.02                  # a missed split would be -50%
    assert np.max(np.abs(np.diff(np.log(I)))) < 0.15
    assert 100 < cs.info["S0"][0] < 200                     # post-split basis (handout S0 160.69)
    # the whole price series is continuous at the split too
    df = load_fund("XLK")
    k = int(np.flatnonzero(df["date"] == pd.Timestamp("2025-12-05"))[0])
    assert abs(df["close"][k] / df["close"][k - 1] - 1) < 0.02


def test_growth_matches_dtb3_by_hand():
    # Fri 11 Oct 2024 -> Mon 14 Oct (Columbus Day: stocks open, DTB3 blank) -> Tue 15 Oct
    cs = BT.build_contracts("VTI", [np.datetime64("2024-10-11")])
    g, dates = cs.paths.growth[:, 0], cs.paths.dates[:, 0]
    assert dates[1] == np.datetime64("2024-10-14") and dates[2] == np.datetime64("2024-10-15")
    raw = load_raw_csv("DTB3").set_index("date")["DTB3"]
    assert pd.isna(raw[pd.Timestamp("2024-10-14")])

    def cc(d_pct):
        return -math.log(1 - d_pct / 100 * 91 / 360) * 365 / 91

    r_fri = cc(4.53)
    assert raw[pd.Timestamp("2024-10-11")] == 4.53
    assert g[0] == 1.0
    assert math.isclose(g[1], math.exp(r_fri * 3 / 365), rel_tol=0, abs_tol=1e-15)
    assert math.isclose(g[2], math.exp(r_fri * 1 / 365), rel_tol=0, abs_tol=1e-15)  # 14 Oct blank
    assert math.isclose(g[3], math.exp(cc(4.52) * 1 / 365), rel_tol=0, abs_tol=1e-15)
    # Wed 27 Nov -> Fri 29 Nov 2024 (Thanksgiving): two days at the rate of the 27th
    t = int(np.flatnonzero(dates == np.datetime64("2024-11-29"))[0])
    assert dates[t - 1] == np.datetime64("2024-11-27")
    assert math.isclose(g[t], math.exp(cc(4.40) * 2 / 365), rel_tol=0, abs_tol=1e-15)
    assert math.isclose(cs.info["G_N"][0], float(np.prod(g)), rel_tol=1e-14)
    assert math.isclose(cs.paths.cash_index()[-1, 0], cs.info["G_N"][0], rel_tol=1e-14)


# ------------------------------------------------------------------ the account and the split of X

def test_unhedged_european_gives_minus_discounted_payoff(vti):
    terms = fund("VTI")
    B, K, P, c = terms["B"], terms["K"], terms["P"], terms["c"]
    tab = BT.run_policy(vti, Unhedged(), EuropeanRule(), None)
    p = vti.paths
    alive = knockout_time(p.I, B) > N
    pay = np.where(alive & (p.I[N] < K), K - p.I[N], 0.0) / p.cash_index()[N]
    assert np.allclose(tab["X"], -pay, rtol=0, atol=1e-12)
    assert np.allclose(tab["X"], -tab["payoff_disc"], rtol=0, atol=1e-12)
    assert np.all(tab["C"] == 0) and np.all(tab["gains_disc"] == 0)
    assert np.allclose(tab["W"], P - tab["payoff_disc"])
    assert (tab["payoff"] > 0).any() and tab["knocked_out"].any()
    assert list(tab["policy"].unique()) == ["unhedged"] and list(tab["rule"].unique()) == ["european"]


def _scalar_account(I, dist, g, H, tau, payoff, P, c):
    """The handout's recursion for one contract, written out with its own cash growth."""
    M = P - H[0] * I[0] - c * I[0] * abs(H[0])
    for t in range(1, len(I)):
        dH = H[t] - H[t - 1]
        M = g[t] * M + H[t - 1] * dist[t] - dH * I[t] - c * I[t] * abs(dH)
        if t == tau:
            M -= payoff
    return M / np.prod(g)


def test_daily_delta_and_constant_hedge_satisfy_the_split(vti):
    terms = fund("VTI")
    B, K, P, c = terms["B"], terms["K"], terms["P"], terms["c"]
    p = vti.paths
    ending = EuropeanRule().end(p, B, K)
    H_dd = DailyDelta().positions(p, ending, BSTarget())
    H_const = np.where(np.arange(N + 1)[:, None] < ending.tau[None, :], -0.3, 0.0)
    for H in (H_dd, H_const):
        tab = BT.evaluate(vti, H, ending, P, K, c)
        assert np.allclose(tab["X"], tab["gains_disc"] - tab["payoff_disc"] - tab["C_disc"],
                           rtol=0, atol=1e-10)
        assert (tab["C"] > 0).all() and (tab["C_disc"] < tab["C"]).all()
        for j in (0, vti.n // 2, vti.n - 1):
            W = _scalar_account(p.I[:, j], p.dist[:, j], p.growth[:, j], H[:, j],
                                ending.tau[j], tab["payoff"][j], P, c)
            assert math.isclose(W, tab["W"][j], rel_tol=0, abs_tol=1e-10)
    # a short hedge pays the distributions it is short over: they enter gains_disc
    assert (vti.info["n_ex_dates"] > 0).all()


def test_evaluate_rejects_a_position_after_tau(vti):
    terms = fund("VTI")
    ending = EuropeanRule().end(vti.paths, terms["B"], terms["K"])
    H = np.full((N + 1, vti.n), -0.1)
    with pytest.raises(ValueError):
        BT.evaluate(vti, H, ending, terms["P"], terms["K"], terms["c"])


# ------------------------------------------------------------------ volatility at each close

GLD_FIT_START = "2004-11-19"     # GLD's first total return


def _params(fit_end="2007-06-29", **kw):
    base = dict(omega=6e-7, alpha=0.05, asym=-0.02, beta=0.94, nu=8.0, sigma1=0.012,
                fit_start=GLD_FIT_START, fit_end=fit_end, mu_fit=3e-4)
    base.update(kw)
    return GarchParams(**base)


@pytest.fixture(scope="module")
def gld_sparse():
    return BT.build_contracts("GLD", BT.past_trade_dates("GLD", step=150, min_history_days=756))


def test_contract_sigma_is_the_filter_forecast_through_close_t(gld_sparse):
    p1, p2 = _params(), _params(fit_end="2015-12-31", alpha=0.04, beta=0.95)
    split = np.datetime64("2016-01-01")
    params_for = (lambda t0: p1 if t0 < split else p2)
    sig = BT.contract_sigma("GLD", gld_sparse, params_for)
    assert sig.shape == gld_sparse.paths.I.shape and np.all(sig > 0)
    r = load_fund("GLD").set_index("date")["total_ret"].dropna()
    for j in (0, gld_sparse.n - 1):
        p = params_for(gld_sparse.trade_dates[j])
        for t in (0, 1, 120, N):
            upto = r[(r.index >= pd.Timestamp(p.fit_start))
                     & (r.index <= pd.Timestamp(gld_sparse.paths.dates[t, j]))]
            assert math.isclose(sig[t, j], filter_variance(p, upto)[1], rel_tol=1e-12)


def test_contract_sigma_has_no_look_ahead(gld_sparse):
    params_for = (lambda t0: _params())
    base = BT.contract_sigma("GLD", gld_sparse, params_for)
    r = load_fund("GLD").set_index("date")["total_ret"]
    j, t = 3, 100
    cut = gld_sparse.paths.dates[t, j]
    later = r.index > pd.Timestamp(cut)
    noise = rng("backtest", "GLD", extra=12).standard_normal(int(later.sum())) * 0.05
    r2 = r.copy()
    r2[later] = noise
    moved = BT.contract_sigma("GLD", gld_sparse, params_for, returns=r2)
    known = gld_sparse.paths.dates <= cut                    # every (close, contract) up to that date
    assert known.sum() > N and np.array_equal(moved[known], base[known])
    assert moved[t + 1, j] != base[t + 1, j]                 # and later closes do see the change


def test_contract_sigma_refuses_in_sample_parameters_unless_asked(gld_sparse):
    late = _params(fit_end="2026-11-19")
    with pytest.raises(BT.BacktestError, match="in-sample"):
        BT.contract_sigma("GLD", gld_sparse, lambda t0: late)
    cs = BT.attach_sigma(gld_sparse, lambda t0: late, allow_in_sample=True)
    assert cs.paths.sigma is not None and cs.info["in_sample"].all()
    calls = []
    ok = BT.attach_sigma(gld_sparse, lambda t0: calls.append(t0) or _params())
    assert len(calls) == gld_sparse.n                       # one call per contract
    assert not ok.info["in_sample"].any()
    assert (ok.info["fit_end"] == pd.Timestamp("2007-06-29")).all()
    with pytest.raises(BT.BacktestError, match="fit_start"):
        BT.contract_sigma("GLD", gld_sparse, lambda t0: _params(fit_end=""))


def test_lsmc_rule_with_volatility_runs_on_past_contracts(gld_sparse):
    terms = fund("GLD")
    p = _params()
    cs = BT.attach_sigma(gld_sparse, lambda t0: p)
    sim = simulate_paths(3000, contract_calendar(), CONTRACT["r"], np.zeros(N + 1), p,
                         rng("lsmc", "GLD", extra=12))
    rule = LSMCRule.fit(sim, terms["B"], terms["K"], basis="x3_sigma")
    tab = BT.run_policy(cs, Unhedged(), rule, None)
    assert len(tab) == cs.n and np.allclose(tab["X"], -tab["payoff_disc"])
    with pytest.raises(ValueError, match="sigma"):
        rule.end(gld_sparse.paths, terms["B"], terms["K"])   # no volatility attached


def test_refit_dates_are_the_last_quarter_end_on_or_before_the_trade_date():
    td = np.array(["2015-02-10", "2014-12-31", "2015-04-01", "2015-03-31"], dtype="datetime64[D]")
    rd = BT.refit_dates("GLD", td, months=3)
    assert list(rd.astype(str)) == ["2014-12-31", "2014-12-31", "2015-03-31", "2015-03-31"]
    assert np.all(rd <= td)
    rd12 = BT.refit_dates("GLD", td[:1], months=12)
    assert rd12[0] == np.datetime64("2014-12-31")
    with pytest.raises(BT.BacktestError):
        BT.refit_dates("GLD", [np.datetime64("2004-12-01")], months=3)


# ------------------------------------------------------------------ block bootstrap

def test_block_bootstrap_on_iid_data_gives_the_iid_standard_error():
    g = rng("backtest", None, extra=1)
    x = g.standard_normal(4000)
    iid = x.std(ddof=1) / math.sqrt(len(x))
    for L in (1, 40):
        b = BT.block_bootstrap(x, block_len=L, n_boot=1000, rng=g)
        assert b.estimate == pytest.approx(x.mean())
        assert b.se == pytest.approx(iid, rel=0.15)
        assert b.draws.shape == (1000,)


def test_block_bootstrap_on_autocorrelated_data_gives_a_larger_standard_error():
    g = rng("backtest", None, extra=2)
    phi, n = 0.95, 4000
    e = g.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / math.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    iid = x.std(ddof=1) / math.sqrt(n)
    long_run = iid * math.sqrt((1 + phi) / (1 - phi))       # about 6.2 times the iid SE
    blk = BT.block_bootstrap(x, block_len=200, n_boot=1000, rng=g)
    one = BT.block_bootstrap(x, block_len=1, n_boot=1000, rng=g)
    assert blk.se > 3 * iid and blk.se == pytest.approx(long_run, rel=0.35)
    assert one.se == pytest.approx(iid, rel=0.15)


def test_block_indices_are_circular_blocks():
    g = rng("backtest", None, extra=3)
    idx = BT.block_indices(23, 5, g)
    assert idx.shape == (23,) and idx.min() >= 0 and idx.max() < 23
    blocks = idx[:20].reshape(4, 5)
    assert np.all(np.diff(blocks, axis=1) % 23 == 1)
    with pytest.raises(ValueError):
        BT.block_bootstrap(np.arange(5.0), block_len=6, n_boot=10, rng=g)


# ------------------------------------------------------------------ end to end

def test_smoke_all_gld_contracts_unhedged_european():
    start = time.perf_counter()
    td = BT.past_trade_dates("GLD", step=5)                 # min history from config.toml
    cs = BT.build_contracts("GLD", td)
    tab = BT.run_policy(cs, Unhedged(), EuropeanRule(), None)
    s = BT.summarize_backtest(tab, block_len=BT.default_block_len(5), n_boot=500,
                              rng=rng("backtest", "GLD"))
    elapsed = time.perf_counter() - start
    assert elapsed < 5.0
    assert s["n_contracts"] == len(td) == cs.n > 800
    assert s["block_len"] == 50 and s["last_trade_date"] == "2025-11-19"
    assert s["mean_X"] == pytest.approx(-s["mean_payoff"], abs=1e-12)
    assert s["mean_gains"] == 0 and s["mean_costs"] == 0 and s["mean_C"] == 0
    assert s["sd_X"] > 0 and s["se_sd_X"] > 0
    # overlapping lives: the block SE is several times the SE that treats contracts as independent
    assert s["se_mean_X"] > 2 * s["se_mean_X_iid"]
    assert s["se_mean_X"] == pytest.approx(s["se_mean_X_nw"], rel=0.5)
    assert 0 < s["frac_knocked_out"] < 1 and 0 < s["frac_exercised"] < 1
    with pytest.raises(BT.BacktestError):
        BT.summarize_backtest(tab.iloc[::-1], block_len=50, n_boot=10, rng=rng("backtest", "GLD"))
