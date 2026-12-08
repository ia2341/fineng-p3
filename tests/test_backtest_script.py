"""T15: out-of-sample refits and model predictions for past contracts (src/backtest_run.py) and
the helpers of scripts/08_backtest.py. Small samples and the quick lattice table; about 15 s."""
import importlib.util
import math

import numpy as np
import pandas as pd
import pytest

from src import backtest as BT
from src import backtest_run as BR
from src.config import CONTRACT, PATHS, fund
from src.data_io import load_raw_csv
from src.hedge_choice import HedgeSpec

N = int(CONTRACT["N"])
R_VTI = np.datetime64("2012-06-29")          # a quarter end; DTB3 near zero, VTI pays quarterly


def small_settings(**kw):
    S = BR.settings(quick=True)
    S.update(n_lsmc=2000, n_predict=100, target="refit", target_settings="quick")
    S.update(kw)
    return S


# ------------------------------------------------------------------ settings

def test_settings_quick_keys_replace_full_ones():
    full, quick = BR.settings(quick=False), BR.settings(quick=True)
    assert full["step"] == 5 and full["refit_months"] == 3 and full["target"] == "refit"
    assert set(full["min_history_days"]) == {"VTI", "GLD", "XLK"}
    assert quick["n_lsmc"] < full["n_lsmc"] and quick["n_predict"] < full["n_predict"]
    assert quick["target_settings"] == "quick" and "trade_start" in quick and "trade_start" not in full
    assert full["n_boot"] == BT.BT["n_boot"]                     # falls back to [backtest]


# ------------------------------------------------------------------ information at a refit date

def test_refit_loads_data_only_up_to_its_date(monkeypatch):
    seen = []
    real = BR.load_fund

    def spy(name, *, cutoff=None, record=None):
        seen.append(cutoff)
        return real(name, cutoff=cutoff, record=record)

    monkeypatch.setattr(BR, "load_fund", spy)
    r = BR.returns_upto("VTI", R_VTI)
    assert seen == [pd.Timestamp(R_VTI).date()]
    assert r.index.max() == pd.Timestamp(R_VTI)
    captured = {}

    class Stop(Exception):
        pass

    def fake_fit(x, **kw):
        captured["x"] = x
        raise Stop

    monkeypatch.setattr(BR, "fit_gjr", fake_fit)
    with pytest.raises(Stop):
        BR.fit_params("VTI", R_VTI)
    assert captured["x"].index.max() == pd.Timestamp(R_VTI)
    assert captured["x"].index.min() == pd.Timestamp("2001-06-18")      # VTI's first return
    with pytest.raises(BR.RefitError):
        BR.returns_upto("VTI", np.datetime64("2012-06-30"))              # a Saturday: no close


def test_rate_at_is_dtb3_known_at_the_close():
    # Mon 14 Oct 2024 (Columbus Day): DTB3 blank, so the rate is Friday 11 Oct's 4.53
    raw = load_raw_csv("DTB3").set_index("date")["DTB3"]
    assert pd.isna(raw[pd.Timestamp("2024-10-14")])
    expect = -math.log(1 - 4.53 / 100 * 91 / 360) * 365 / 91
    assert math.isclose(BR.rate_at("2024-10-14"), expect, rel_tol=1e-14)


def test_model_calendar_is_the_next_N_closes():
    cal = BR.model_calendar("VTI", R_VTI)
    assert cal.N == N and cal.dates[0] == R_VTI
    d = BT._fund_series("VTI")[1]
    j = np.searchsorted(d, R_VTI)
    assert np.array_equal(cal.dates, d[j:j + N + 1])


def test_gld_fit_on_the_bound_is_projected_and_flagged():
    fit = BR.fit_params("GLD", "2007-12-31")
    p = fit.params
    assert p.fit_end == "2007-12-31"
    assert p.alpha + p.asym >= 0 and "asym_projected" in fit.at_bound
    assert "stationarity" in fit.at_bound and p.alpha + p.asym / 2 + p.beta < 1


# ------------------------------------------------------------------ a refit and one fund's run

@pytest.fixture(scope="module")
def vti_refit():
    return BR.build_refit("VTI", R_VTI, basis="x3_sigma", n_lsmc=2000, target="refit",
                          target_settings="quick", lsmc_extra=1500000)


def test_build_refit_uses_the_date_s_model_rate_and_schedule(vti_refit):
    ref = vti_refit
    assert ref.params.fit_end == "2012-06-29" and ref.rule.basis == "x3_sigma"
    assert ref.rule.N == N and ref.rule.meta["refit_date"] == "2012-06-29"
    assert ref.target.N == N and math.isclose(ref.target.r, BR.rate_at(R_VTI))
    assert ref.r < 0.01                                          # T-bills near zero in 2012
    ex = np.flatnonzero(ref.q)
    assert ex.size == 4 and np.all(ref.q[ex] == ref.q[ex[0]]) and ref.q[0] == 0
    assert ref.row()["target"] == "refit_quick"


def test_predicted_gains_average_zero(vti_refit):
    # the refitted model obeys the drift condition: discounted hedging gains have mean zero
    spec = HedgeSpec("scaled_target", "garch_avg", k=1.1, w=0.08)
    from src.config import rng
    out = BR.predict_contract(vti_refit, spec.policy(vti_refit.params), vti_refit.cal, 0.012,
                              vti_refit.r, vti_refit.q, 4000, rng("backtest", "VTI", extra=99))
    g = out["gains_disc"]
    assert abs(g.mean()) < 3.5 * g.std(ddof=1) / math.sqrt(len(g))
    assert out["W"].shape == (4000,)


@pytest.fixture(scope="module")
def vti_run():
    td = BT.past_trade_dates("VTI", step=5, min_history_days=756)
    td = td[(td > np.datetime64("2012-06-20")) & (td <= np.datetime64("2012-07-20"))]
    spec = HedgeSpec("scaled_target", "garch_avg", k=1.15, w=0.10)
    return BR.run_fund("VTI", td, spec, small_settings(), log=lambda *a: None)


def test_run_fund_is_out_of_sample_and_keeps_the_identities(vti_run):
    c, rf = vti_run.contracts, vti_run.refits
    assert len(rf) == 2 and list(rf["refit_date"].dt.strftime("%Y-%m-%d")) == ["2012-03-30", "2012-06-29"]
    assert (pd.to_datetime(c["fit_end"]) <= c["trade_date"]).all()
    assert (c["refit_date"] <= c["trade_date"]).all()
    assert c["trade_date"].is_monotonic_increasing
    assert np.allclose(c["X"], c["gains_disc"] - c["payoff_disc"] - c["C_disc"], rtol=0, atol=1e-10)
    assert np.allclose(c["X_unhedged"], -c["payoff_disc"], rtol=0, atol=1e-10)
    assert vti_run.max_split_err < 1e-9 and vti_run.max_unhedged_err < 1e-9
    assert c["pit"].between(0, 1).all() and (c["model_sd_W"] > 0).all()
    assert (c["model_q05_X"] < c["model_mean_X"]).all() and (c["model_mean_X"] < c["model_q95_X"]).all()
    assert (c["C"] > 0).all()
    assert BR.cash_growth_check(c, "VTI") < 1e-12
    bad = c.assign(G_N=c["G_N"] * 1.001)
    assert BR.cash_growth_check(bad, "VTI") > 9e-4               # the check sees a wrong G_N


def test_forward_target_option_runs(vti_run):
    td = vti_run.contracts["trade_date"].to_numpy().astype("datetime64[D]")[-2:]
    spec = HedgeSpec("scaled_target", "garch_avg", k=1.15, w=0.10)
    fr = BR.run_fund("VTI", td, spec, small_settings(target="forward", n_predict=20),
                     log=lambda *a: None)
    assert (fr.refits["target"] == "forward").all() and len(fr.contracts) == 2
    with pytest.raises(ValueError):
        BR.build_refit("VTI", R_VTI, basis="x3", n_lsmc=200, target="other")


def test_predictive_stats_on_a_known_sample():
    W = np.arange(1000) / 100.0                                  # 0.00 .. 9.99
    s = BR.predictive_stats(W, W_real=2.0, P=1.0)
    assert s["pit"] == pytest.approx(0.201)
    assert s["model_mean_X"] == pytest.approx(W.mean() - 1.0)
    assert s["model_q05_X"] < s["model_mean_X"] < s["model_q95_X"]


# ------------------------------------------------------------------ the script's helpers

def _script():
    path = PATHS["root"] / "scripts" / "08_backtest.py"
    spec = importlib.util.spec_from_file_location("backtest_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_report_row_has_no_commas_and_summaries_have_ses(vti_run):
    mod = _script()
    c = vti_run.contracts
    s = BT.summarize_backtest(c, block_len=2, n_boot=50, rng=np.random.default_rng(1))
    su = BT.summarize_backtest(mod.unhedged_table(c), block_len=2, n_boot=50,
                               rng=np.random.default_rng(1))
    assert su["mean_gains"] == 0 and su["mean_X"] == pytest.approx(-s["mean_payoff"])
    s.update(share_below=0.25, se_share_below=0.1)
    row = mod.report_row("VTI", s, su, 2.0857)
    assert all("," not in str(v) for v in row.values()) and all("," not in k for k in row)
    for k in ("mean_X", "sd_X", "mean_gains", "mean_costs"):   # no payoff in July 2012
        assert np.isfinite(s[f"se_{k}"]) and s[f"se_{k}"] > 0
    assert fund("VTI")["P"] == 3.20
