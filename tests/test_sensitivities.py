"""T17: helpers in src/sensitivities.py and the pairing claims scripts/10_sensitivities.py relies on."""
import dataclasses
import importlib.util
import math

import numpy as np
import pandas as pd
import pytest

from src.config import CFG, ROOT, fund, rng
from src.data import load_fund
from src.distributions import SCALE_UP, q_schedule
from src.engine import influence_L
from src.interfaces import GarchParams
from src.sensitivities import (L_of, batch_means_se_L, bootstrap_se_L, independent_diff,
                               paired_diff, simulate_paths_with_gap, worst_day)
from src.simulate import simulate_paths_with_info
from src.trading_calendar import contract_calendar

GAMMA = float(CFG["contract"]["gamma"])
R = float(CFG["contract"]["r"])
PARAMS = GarchParams(omega=2e-6, alpha=0.02, asym=0.15, beta=0.88, nu=7.0, sigma1=0.018,
                     fit_start="", fit_end="", mu_fit=0.0)
CAL = contract_calendar()
N_SIM = 2000


def load_script():
    spec = importlib.util.spec_from_file_location("sens", ROOT / "scripts" / "10_sensitivities.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def innovations(paths) -> np.ndarray:
    """z_t recovered from (I_t + dist_t) = I_{t-1} growth_t (1 + sigma_{t-1} z_t), t = 1..N."""
    g = paths.growth[1:, None]
    return ((paths.I[1:] + paths.dist[1:]) / (paths.I[:-1] * g) - 1.0) / paths.sigma[:-1]


@pytest.fixture(scope="module")
def q_vti():
    return q_schedule("VTI", CAL)


# ------------------------------------------------------------------ gap simulator

def test_gap_none_is_the_base_simulator(q_vti):
    a, ia = simulate_paths_with_info(N_SIM, CAL, R, q_vti, PARAMS, rng("test", "VTI"))
    b, ib = simulate_paths_with_gap(N_SIM, CAL, R, q_vti, PARAMS, rng("test", "VTI"))
    assert np.array_equal(a.I, b.I) and np.array_equal(a.sigma, b.sigma) and ia == ib


@pytest.mark.parametrize("t_gap, g", [(1, -0.05), (10, -0.05), (21, -0.05), (251, -0.05),
                                      (10, -0.17)])   # 21 is a VTI ex-date
def test_gap_paths_match_base_except_the_gap(q_vti, t_gap, g):
    base, _ = simulate_paths_with_info(N_SIM, CAL, R, q_vti, PARAMS, rng("test", "VTI"))
    gap, info = simulate_paths_with_gap(N_SIM, CAL, R, q_vti, PARAMS, rng("test", "VTI"), t_gap, g)
    # identical up to the close before the gap, bit for bit
    assert np.array_equal(gap.I[:t_gap], base.I[:t_gap])
    assert np.array_equal(gap.sigma[:t_gap], base.sigma[:t_gap])
    assert np.array_equal(gap.dist[:t_gap], base.dist[:t_gap])
    # the forced total return on every path, the distribution still q * I_{t-1}
    tot = (gap.I[t_gap] + gap.dist[t_gap]) / gap.I[t_gap - 1] - 1.0
    assert np.allclose(tot, g, rtol=0, atol=1e-13)
    assert np.allclose(gap.dist[t_gap], q_vti[t_gap] * gap.I[t_gap - 1], rtol=1e-15, atol=0)
    # the GARCH recursion sees the gap as its shock
    e = (1.0 + g) / gap.growth[t_gap] - 1.0
    s2 = gap.sigma[t_gap - 1] ** 2
    want = np.sqrt(PARAMS.omega + (PARAMS.alpha + PARAMS.asym) * e * e + PARAMS.beta * s2)
    assert np.allclose(gap.sigma[t_gap], want, rtol=1e-13)
    # same innovations at every other close (paired with the base run)
    if g > -0.1:
        assert info.n_nonpositive_level == 0
    if info.n_nonpositive_level == 0:
        za, zb = innovations(base), innovations(gap)
        keep = np.arange(1, CAL.N + 1) != t_gap
        assert np.allclose(za[keep], zb[keep], rtol=0, atol=1e-8)


def test_gap_refuses_bad_inputs(q_vti):
    with pytest.raises(ValueError):
        simulate_paths_with_gap(10, CAL, R, q_vti, PARAMS, rng("test", "VTI"), 0, -0.1)
    with pytest.raises(ValueError):
        simulate_paths_with_gap(10, CAL, R, q_vti, PARAMS, rng("test", "VTI"), 5, -1.0)
    with pytest.raises(TypeError):
        simulate_paths_with_gap(10, CAL, R, q_vti, 0.01, rng("test", "VTI"), 5, -0.1)


# ------------------------------------------------------------------ pairing claims of script 10

def test_vol_and_distribution_runs_share_the_base_innovations(q_vti):
    base, _ = simulate_paths_with_info(N_SIM, CAL, R, q_vti, PARAMS, rng("test", "VTI"))
    up, iu = simulate_paths_with_info(N_SIM, CAL, R, q_vti,
                                      dataclasses.replace(PARAMS, sigma1=1.25 * PARAMS.sigma1),
                                      rng("test", "VTI"))
    dist, idist = simulate_paths_with_info(N_SIM, CAL, R, q_schedule("VTI", CAL, scale=SCALE_UP),
                                           PARAMS, rng("test", "VTI"))
    assert iu.n_nonpositive_level == 0 and idist.n_nonpositive_level == 0
    z = innovations(base)
    assert np.allclose(innovations(up), z, rtol=0, atol=1e-8)
    assert np.allclose(innovations(dist), z, rtol=0, atol=1e-8)
    assert np.allclose(up.sigma[0], 1.25 * base.sigma[0])
    assert not np.allclose(up.I[-1], base.I[-1])


# ------------------------------------------------------------------ standard errors

def test_paired_diff_matches_engine_compare_formula():
    g = np.random.default_rng(1)
    a = g.normal(1.0, 2.0, 5000)
    b = a + g.normal(0.1, 0.3, 5000)
    d, se = paired_diff(a, b, GAMMA)
    assert d == pytest.approx(L_of(a, GAMMA) - L_of(b, GAMMA), abs=1e-14)
    x = influence_L(a, GAMMA) - influence_L(b, GAMMA)
    assert se == pytest.approx(np.std(x, ddof=1) / math.sqrt(len(x)), rel=1e-12)
    with pytest.raises(ValueError):
        paired_diff(a, b[:-1], GAMMA)


def test_independent_diff():
    d, se = independent_diff(1.0, 0.03, 0.4, 0.04)
    assert d == pytest.approx(0.6) and se == pytest.approx(0.05)


def test_batch_and_bootstrap_se_agree_with_delta_method():
    g = np.random.default_rng(7)
    W = 1.0 + 2.0 * g.standard_t(6, 100_000)              # fat tails, as W has
    se_delta = np.std(influence_L(W, GAMMA), ddof=1) / math.sqrt(len(W))
    se_b, Lb = batch_means_se_L(W, GAMMA, 50)
    assert Lb.shape == (50,)
    assert abs(se_b / se_delta - 1) < 0.35
    se_boot = bootstrap_se_L(W[:20_000], GAMMA, 200, np.random.default_rng(3))
    se_d20 = np.std(influence_L(W[:20_000], GAMMA), ddof=1) / math.sqrt(20_000)
    assert abs(se_boot / se_d20 - 1) < 0.2
    with pytest.raises(ValueError):
        batch_means_se_L(W[:10], GAMMA, 50)


def test_worst_day_is_before_the_cutoff_and_the_minimum():
    for f in ("VTI", "GLD", "XLK"):
        date, ret = worst_day(f)
        df = load_fund(f)
        assert pd.Timestamp(date) <= pd.Timestamp(CFG["data"]["cutoff"])
        assert ret == pytest.approx(float(df["total_ret"].min()))
        assert -0.5 < ret < 0


# ------------------------------------------------------------------ script pieces

def test_script_pairing_and_report_cells():
    mod = load_script()
    g = np.random.default_rng(5)
    W0 = g.normal(0.5, 2.0, 4000)

    def item(W):
        s = {"L": L_of(W, GAMMA), "se_L": float(np.std(influence_L(W, GAMMA), ddof=1) / math.sqrt(len(W)))}
        return {"W": W, "summary": s}

    out = {"base": item(W0), "vol_up": item(W0 * 1.1), "fhs": item(g.normal(0.4, 2.0, 4000)),
           "fhs_frozen_rule": item(g.normal(0.4, 2.0, 4000))}
    d = mod.diffs(out, GAMMA)
    assert d["base"] == (0.0, 0.0, "base")
    assert d["vol_up"][:2] == pytest.approx(paired_diff(W0 * 1.1, W0, GAMMA))
    s_f, s_b = out["fhs"]["summary"], out["base"]["summary"]
    assert d["fhs"][1] == pytest.approx(math.hypot(s_f["se_L"], s_b["se_L"]))
    assert d["fhs_frozen_rule"][2] == "fhs"
    for key, (label, group, pairing) in mod.RUNS.items():
        assert "," not in label and group in mod.GROUP_COLOUR and pairing in ("same", "paired", "independent")
    assert set(mod.REPORTED) <= set(mod.RUNS)
    assert {"vol_up", "vol_down", "fhs", "european", "dist_half", "dist_up"} <= set(mod.REPORTED)


def test_report_table_has_no_commas_in_cells():
    mod = load_script()
    rows = []
    for key in ["base"] + mod.REPORTED:
        rows.append({"run": key, "label": mod.RUNS[key][0], "pairing": mod.RUNS[key][2],
                     "dPstar_vs_reference": 0.1234, "se_dPstar": 0.01, "Pstar": 2.5, "se_Pstar": 0.008,
                     "L": -0.7, "SD_W": 2.1, "E_C": 0.37, "unhedged_Pstar": 5.0})
    tab = mod.pretty_rows(rows)
    assert len(tab) == len(rows)
    assert not tab.astype(str).apply(lambda c: c.str.contains(",")).any().any()
    assert tab.iloc[0]["P* minus base (SE)"] == "0"
    assert tab.set_index("Change").loc[mod.RUNS["fhs"][0], "P* minus base (SE)"].endswith("ind.")


def test_config_section():
    sc = CFG["sensitivities"]
    assert sc["vol_scale_up"] > 1 > sc["vol_scale_down"] > 0
    assert 1 <= sc["gap_close"] <= int(fund("VTI")["N"])
    assert sc["gap_multiple"] > 1
