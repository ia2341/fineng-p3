"""Tests for the review-fix scripts 13 (past contracts by the objective) and 14 (multi-day
variance forecasts). Both scripts are loaded as modules; nothing here reads outputs/."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S13 = _load("13_backtest_objective")
S14 = _load("14_variance_horizon")


def _sample(n=400, seed=1):
    g = np.random.default_rng(seed)
    X = g.normal(-1.0, 1.5, n)
    Xu = g.normal(-0.5, 4.0, n)
    gains = g.normal(-0.8, 0.5, n)
    mX = g.normal(-1.2, 0.1, n)
    mS = np.abs(g.normal(1.8, 0.2, n))
    return np.column_stack([X, Xu, gains, mX, mS])


def test_objective_stats_match_hand_formulas():
    a = _sample()
    P, gamma = 3.2, 0.2
    out = dict(zip(S13.STATS, S13.objective_stats(a, P, gamma)))
    X, Xu, g, mX, mS = a.T
    L_h = -(X + P).mean() + gamma / 2 * np.var(X + P, ddof=1)
    L_u = -(Xu + P).mean() + gamma / 2 * np.var(Xu + P, ddof=1)
    assert out["L_hedged"] == pytest.approx(L_h, abs=1e-12)
    assert out["L_unhedged"] == pytest.approx(L_u, abs=1e-12)
    assert out["dL"] == pytest.approx(L_h - L_u, abs=1e-12)
    # removing the realized premia: X - mean(gains), spread unchanged
    Xx = X - g.mean()
    L_x = -(Xx + P).mean() + gamma / 2 * np.var(Xx, ddof=1)
    assert out["L_hedged_ex_premia"] == pytest.approx(L_x, abs=1e-12)
    assert out["dL_ex_premia"] == pytest.approx(L_x - L_u, abs=1e-12)
    assert out["mean_gains"] == pytest.approx(g.mean(), abs=1e-12)
    L_m = np.mean(-(mX + P) + gamma / 2 * mS ** 2)
    assert out["L_model"] == pytest.approx(L_m, abs=1e-12)
    assert out["L_hedged_minus_model"] == pytest.approx(L_h - L_m, abs=1e-12)


def test_objective_stats_premium_shift():
    """L = P* - P: raising P by 1 lowers every L by 1 and leaves differences unchanged."""
    a = _sample(seed=3)
    o1 = dict(zip(S13.STATS, S13.objective_stats(a, 3.0, 0.2)))
    o2 = dict(zip(S13.STATS, S13.objective_stats(a, 4.0, 0.2)))
    for k in ("L_hedged", "L_unhedged", "L_hedged_ex_premia", "L_model"):
        assert o2[k] == pytest.approx(o1[k] - 1.0, abs=1e-12)
    for k in ("dL", "dL_ex_premia", "L_hedged_minus_model"):
        assert o2[k] == pytest.approx(o1[k], abs=1e-12)


def test_horizon_forecast_matches_recursion():
    s2 = np.array([1e-4, 4e-4, 2.5e-5])
    omega, p, h = 2e-6, 0.98, 30
    got = S14.horizon_forecast(s2, omega, p, h)
    for j, v0 in enumerate(s2):
        v, tot = v0, 0.0
        for _ in range(h):
            tot += v
            v = omega + p * v
        assert got[j] == pytest.approx(tot, rel=1e-12)


def test_horizon_forecast_at_long_run_level_is_flat():
    omega, p, h = 2e-6, 0.98, 63
    lr = omega / (1 - p)
    assert S14.horizon_forecast(np.array([lr]), omega, p, h)[0] == pytest.approx(h * lr, rel=1e-12)


def test_qlike_minimum_at_truth():
    rv = np.array([2.0])
    fs = np.linspace(0.5, 4.0, 351)
    losses = [S14.qlike(rv, np.array([f]))[0] for f in fs]
    assert fs[int(np.argmin(losses))] == pytest.approx(2.0, abs=0.01)
    assert S14.qlike(rv, rv)[0] == pytest.approx(0.0, abs=1e-15)


def test_kappa_half_for_symmetric_residuals():
    """kappa = mean(z^2 1{z<0}) is 1/2 for symmetric shocks: GJR-t's persistence uses 1/2."""
    from src.interfaces import GarchParams
    g = np.random.default_rng(7)
    r = g.standard_normal(20000) * 0.01
    p = GarchParams(omega=1e-6, alpha=0.05, asym=0.0, beta=0.93, nu=math.inf, sigma1=0.01,
                    fit_start="", fit_end="", mu_fit=0.0)
    assert S14.kappa_of(p, r) == pytest.approx(0.5, abs=0.02)
