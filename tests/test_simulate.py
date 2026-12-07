"""src/simulate.py: the drift condition at every close, bad-draw handling, seeds, and the
GJR-GARCH recursion (TASKS.md, T5); filtered historical simulation (task A5, 7 Dec 2026)."""
import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from src import data as D
from src import models as M
from src.config import CONTRACT, CUTOFF, PATHS, rng
from src.interfaces import GarchParams, Paths
from src.trading_calendar import calendar_from_dates, contract_calendar
from src.simulate import (FHSVol, SimInfo, fhs_vol, garch_next_variance, simulate_paths,
                          simulate_paths_with_info, standardize_residuals,
                          standardized_residual_set, standardized_t)

R = CONTRACT["r"]
GARCH = GarchParams(omega=2e-6, alpha=0.03, asym=0.12, beta=0.88, nu=6.0, sigma1=0.012,
                    fit_start="2000-01-03", fit_end="2026-11-19")
Z_TOL = 5.0  # standard errors


CAL = contract_calendar()
N = CAL.N


def _q_sched(level=0.004, every=21):
    q = np.zeros(N + 1)
    q[every::every] = level
    return q


def _small_cal(N_small=6):
    """The first N_small closes of the contract calendar."""
    return calendar_from_dates(CAL.dates[: N_small + 1])


def _gross_ratio(p: Paths) -> np.ndarray:
    """(I[t] + dist[t]) / (growth[t] I[t-1]) for t = 1..N, shape (N, n)."""
    return (p.I[1:] + p.dist[1:]) / (p.growth[1:, None] * p.I[:-1])


@pytest.mark.parametrize("vol", [0.012, GARCH], ids=["constant", "garch"])
def test_drift_condition_at_every_close(vol):
    n = 20000
    q = _q_sched()
    p, info = simulate_paths_with_info(n, CAL, R, q, vol, rng("test", "VTI"))
    ratio = _gross_ratio(p)
    mean = ratio.mean(axis=1)
    se = ratio.std(axis=1, ddof=1) / np.sqrt(n)
    zscore = (mean - 1.0) / se
    assert np.all(np.abs(zscore) < Z_TOL), (np.argmax(np.abs(zscore)) + 1, zscore.max())
    # Pooled over all closes, the standardized innovations have mean 0 and variance 1.
    z = (ratio - 1.0) / p.sigma[:-1]
    assert abs(z.mean()) < Z_TOL * z.std() / np.sqrt(z.size)
    # Unit variance catches a mis-scaled t or a sigma applied with the wrong lag or units.
    nu = GARCH.nu if isinstance(vol, GarchParams) else np.inf
    kurt = 3.0 + (6.0 / (nu - 4.0) if np.isfinite(nu) else 0.0)
    assert abs(z.var() - 1.0) < Z_TOL * np.sqrt((kurt - 1.0) / z.size), z.var()
    # Constant daily vol of 1.2% never gives a bad draw. GJR-GARCH-t can: a run of large
    # negative t shocks pushes sigma above 0.2 a day on rare paths (one draw in 5 million
    # with these parameters and this seed). Bad draws must stay rare.
    if isinstance(vol, float):
        assert info.n_nonpositive_level == 0
    assert info.n_nonpositive_level < 1e-5 * info.n_draws
    assert info.model == ("constant" if isinstance(vol, float) else "gjr-garch-t")


@pytest.mark.parametrize("vol", [0.012, GARCH], ids=["constant", "garch"])
def test_shapes_growth_dist_and_validate(vol):
    n = 50
    q = _q_sched()
    p = simulate_paths(n, CAL, R, q, vol, rng("test", "GLD"))
    assert isinstance(p, Paths)
    assert p.I.shape == p.dist.shape == p.sigma.shape == (N + 1, n)
    assert p.growth.shape == (N + 1,)
    assert p.cal is CAL and p.dates is None
    p.validate()
    assert p.growth[0] == 1.0
    np.testing.assert_allclose(p.growth[1:], np.exp(R * np.diff(CAL.u)), rtol=0, atol=1e-15)
    # Drift uses calendar time: a weekend step earns 3 days, a weekend next to a holiday 4.
    days = np.rint(np.log(p.growth[1:]) / R * 365).astype(int)
    assert sorted(set(days)) == [1, 2, 3, 4]
    np.testing.assert_allclose(p.dist[1:], q[1:, None] * p.I[:-1], rtol=1e-14)
    assert np.all(p.dist[0] == 0) and np.all(p.I[0] == 100.0)
    assert np.all(p.sigma > 0)
    if isinstance(vol, float):
        assert np.all(p.sigma == vol)
    else:
        assert np.all(p.sigma[0] == GARCH.sigma1)


@pytest.mark.parametrize("vol", [0.012, GARCH], ids=["constant", "garch"])
def test_zero_q_gives_zero_dist(vol):
    p = simulate_paths(100, CAL, R, np.zeros(N + 1), vol, rng("test", "XLK"))
    assert np.all(p.dist == 0)


def test_per_path_q_sched_accepted():
    n = 7
    q = np.zeros((N + 1, n))
    q[50] = np.linspace(0, 0.01, n)
    p = simulate_paths(n, CAL, R, q, 0.01, rng("test", "VTI"))
    np.testing.assert_allclose(p.dist[50], q[50] * p.I[49])


@pytest.mark.parametrize("bad_q", [np.zeros(N), np.r_[0.01, np.zeros(N)], np.full(N + 1, -0.01)])
def test_bad_q_sched_rejected(bad_q):
    with pytest.raises(ValueError):
        simulate_paths(10, CAL, R, bad_q, 0.01, rng("test", "VTI"))


@pytest.mark.parametrize("vol", [0.012, GARCH], ids=["constant", "garch"])
def test_same_rng_call_same_paths(vol):
    q = _q_sched()
    a = simulate_paths(200, CAL, R, q, vol, rng("test", "VTI"))
    b = simulate_paths(200, CAL, R, q, vol, rng("test", "VTI"))
    c = simulate_paths(200, CAL, R, q, vol, rng("test", "GLD"))
    for name in ("I", "dist", "growth", "sigma"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.I, c.I)


def test_common_random_numbers_across_constant_vols():
    """Two constant vols on the same rng call share their innovations z."""
    q = _q_sched()
    a = simulate_paths(300, CAL, R, q, 0.01, rng("test", "VTI"))
    b = simulate_paths(300, CAL, R, q, 0.02, rng("test", "VTI"))
    za = (_gross_ratio(a) - 1) / 0.01
    zb = (_gross_ratio(b) - 1) / 0.02
    np.testing.assert_allclose(za, zb, rtol=0, atol=1e-9)


def test_garch_next_variance_by_hand():
    p = GarchParams(omega=1e-6, alpha=0.05, asym=0.10, beta=0.90, nu=np.inf, sigma1=0.01,
                    fit_start="", fit_end="")
    # Negative shock: 1e-6 + (0.05 + 0.10) * 0.02^2 + 0.9 * 1e-4 = 1.51e-4
    assert garch_next_variance(p, 1e-4, -0.02) == pytest.approx(1.51e-4, rel=1e-12)
    # Positive shock: 1e-6 + 0.05 * 0.02^2 + 0.9 * 1e-4 = 1.11e-4
    assert garch_next_variance(p, 1e-4, 0.02) == pytest.approx(1.11e-4, rel=1e-12)
    # Zero shock is not negative: 1e-6 + 0.9 * 1e-4
    assert garch_next_variance(p, 1e-4, 0.0) == pytest.approx(9.1e-5, rel=1e-12)


def test_garch_path_recursion_by_hand():
    """Recover z from the paths and redo the recursion with plain floats for a few steps."""
    cal = _small_cal(6)
    q = np.zeros(cal.N + 1)
    q[3] = 0.005
    p = simulate_paths(4, cal, R, q, GARCH, rng("test", "XLK"))
    for j in range(4):
        s2 = GARCH.sigma1 ** 2
        assert p.sigma[0, j] == GARCH.sigma1
        for t in range(1, cal.N + 1):
            gross = (p.I[t, j] + p.dist[t, j]) / (p.growth[t] * p.I[t - 1, j])
            e = gross - 1.0  # = sigma_{t-1} z_t
            ind = 1.0 if e < 0 else 0.0
            s2 = GARCH.omega + (GARCH.alpha + GARCH.asym * ind) * e * e + GARCH.beta * s2
            assert p.sigma[t, j] == pytest.approx(np.sqrt(s2), rel=1e-10), (t, j)


def test_standardized_t_unit_variance():
    g = np.random.default_rng(0)
    for nu in (8.0, np.inf):
        z = standardized_t(g, nu, 200_000)
        kurt = 3 + (6 / (nu - 4) if np.isfinite(nu) else 0)
        se_var = np.sqrt((kurt - 1) / z.size)
        assert abs(z.mean()) < Z_TOL / np.sqrt(z.size)
        assert abs(z.var() - 1) < Z_TOL * se_var
    with pytest.raises(ValueError):
        standardized_t(g, 2.0, 10)


def test_bad_draws_counted_and_redrawn():
    """At sigma = 0.6 a normal draw has 1 + sigma z <= 0 with probability Phi(-1/0.6)."""
    from math import erf, sqrt
    sig, n = 0.6, 400
    q = _q_sched(level=0.02, every=5)
    p, info = simulate_paths_with_info(n, CAL, R, q, sig, rng("train", "VTI"))
    assert isinstance(info, SimInfo)
    prob = 0.5 * (1 + erf(-1 / sig / sqrt(2)))
    expected = prob * N * n
    assert abs(info.n_bad - expected) < Z_TOL * np.sqrt(expected * (1 - prob))
    assert info.n_nonpositive_level >= info.n_bad > 0
    assert info.n_draws == N * n and info.bad_steps and info.n_redraw_rounds >= 1
    assert 0 < info.bad_fraction < 0.1
    # Every level is positive after redraws and Paths.validate passed.
    assert np.all(p.I > 0)
    assert np.all(_gross_ratio(p) * p.growth[1:, None] > q[1:, None])
    # Same rng call, same counts and paths.
    p2, info2 = simulate_paths_with_info(n, CAL, R, q, sig, rng("train", "VTI"))
    assert info2 == info
    np.testing.assert_array_equal(p.I, p2.I)


def test_invalid_vol_rejected():
    q = np.zeros(N + 1)
    for vol in (0.0, -0.01, np.nan):
        with pytest.raises(ValueError):
            simulate_paths(5, CAL, R, q, vol, rng("test", "VTI"))
    bad = GarchParams(omega=0.0, alpha=0.05, asym=0.1, beta=0.9, nu=6, sigma1=0.01,
                      fit_start="", fit_end="")
    with pytest.raises(ValueError):
        simulate_paths(5, CAL, R, q, bad, rng("test", "VTI"))


# ---------------------------------------------------------------------------------------------
# Regression: constant-volatility and GJR-t paths are unchanged by the FHS mode (A5, 7 Dec 2026)
# ---------------------------------------------------------------------------------------------

# Values from main at 91243c0 (before the FHS mode), rng("test", "VTI"), 50 paths, _q_sched().
# In that container the sha256 of the I, sigma and dist arrays also matched before and after the
# edit; the stored values allow 1e-12 relative for platform libm differences in the last bit.
MAIN_REFERENCE = {
    "constant": {"I_N": [99.82992580630759, 139.07693629265057, 103.84791605550095],
                 "I_125_7": 104.14863469937914, "sigma_N": [0.012, 0.012, 0.012]},
    "garch": {"I_N": [107.51870312056474, 92.88931863450678, 91.10848225368115],
              "I_125_7": 87.52754993599507,
              "sigma_N": [0.006348341241325013, 0.006232847995839002, 0.007938249774305366]},
}


@pytest.mark.parametrize("vol", [0.012, GARCH], ids=["constant", "garch"])
def test_constant_and_garch_paths_match_main(vol):
    ref = MAIN_REFERENCE["constant" if isinstance(vol, float) else "garch"]
    p, info = simulate_paths_with_info(50, CAL, R, _q_sched(), vol, rng("test", "VTI"))
    np.testing.assert_allclose(p.I[N, :3], ref["I_N"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(p.I[125, 7], ref["I_125_7"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(p.sigma[N, :3], ref["sigma_N"], rtol=1e-12, atol=0)
    assert info.n_bad == 0


# ---------------------------------------------------------------------------------------------
# Filtered historical simulation (FHS)
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def xlk_returns():
    df = D.load_fund("XLK")
    return df.dropna(subset=["total_ret"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def xlk_params(xlk_returns):
    """XLK's GJR-GARCH-t estimates to 3 figures (DECISIONS.md, 2026-12-05) on its full window,
    so these tests do not need outputs/tables/garch_fits.csv (run_all.py --clean deletes it
    before the tests run)."""
    return GarchParams(omega=1.78e-6, alpha=0.0234, asym=0.134, beta=0.904, nu=7.94,
                       sigma1=0.0297, mu_fit=0.000836,
                       fit_start=str(xlk_returns["date"].iloc[0].date()), fit_end=str(CUTOFF))


@pytest.fixture(scope="module")
def xlk_fhs(xlk_params):
    return fhs_vol("XLK", params=xlk_params)


def test_residual_set_is_the_filter_over_the_fit_window(xlk_returns, xlk_params):
    dates, z_raw, info = standardized_residual_set("XLK", params=xlk_params, standardize=False)
    r = xlk_returns["total_ret"].to_numpy(float)
    # every return of the window enters, in order, and nothing after the cutoff
    assert z_raw.size == r.size == info["count"] == dates.size
    np.testing.assert_array_equal(dates, xlk_returns["date"].to_numpy().astype("datetime64[D]"))
    assert dates.max() == np.datetime64(CUTOFF) and str(dates[0]) == xlk_params.fit_start
    # the same filter and units as the holdout: (r - mu_fit) / s in decimal
    np.testing.assert_allclose(z_raw, M.standardized_residuals(xlk_params, r), rtol=0, atol=0)
    s, s_next = M.filter_variance(xlk_params, r)
    np.testing.assert_allclose(z_raw * s + xlk_params.mu_fit, r, rtol=0, atol=1e-15)
    assert info["sigma1_filter"] == pytest.approx(s_next, rel=1e-15)
    # standardized: mean 0 and variance 1 exactly (population), as forecast_from_fit(fhs=True)
    _, z, info2 = standardized_residual_set("XLK", params=xlk_params)
    assert abs(z.mean()) < 1e-12 and abs(z.var() - 1.0) < 1e-12
    np.testing.assert_allclose(z, (z_raw - z_raw.mean()) / z_raw.std(), rtol=0, atol=1e-14)
    assert info2["raw_mean"] == pytest.approx(z_raw.mean(), rel=1e-12)
    assert info2["raw_sd"] == pytest.approx(z_raw.std(), rel=1e-12)


def test_fhs_vol_standardization_and_validation(xlk_fhs):
    z = xlk_fhs.resid
    assert z.ndim == 1 and z.size == xlk_fhs.count
    assert abs(z.mean()) < 1e-12 and abs(z.var() - 1.0) < 1e-12
    assert not z.flags.writeable
    with pytest.raises(ValueError):
        z[0] = 0.0
    raw = z * 1.01 + 0.02
    with pytest.raises(ValueError, match="mean 0 and variance 1"):
        FHSVol(params=xlk_fhs.params, resid=raw)
    v = FHSVol.from_residuals(xlk_fhs.params, raw, fund="XLK")
    assert abs(v.resid.var() - 1.0) < 1e-12 and v.raw_sd == pytest.approx(1.01 * z.std(), rel=1e-12)
    assert v.fit_end == xlk_fhs.params.fit_end and v.count == z.size
    for bad in (z.reshape(-1, 2)[:, :1].ravel()[:100], np.r_[z[:-1], np.nan], z.reshape(2, -1)):
        with pytest.raises(ValueError):
            FHSVol(params=xlk_fhs.params, resid=bad)
    with pytest.raises(ValueError):
        FHSVol(params=xlk_fhs.params, resid=z, count=z.size + 1)
    with pytest.raises(ValueError):
        standardize_residuals(np.ones(10))


def test_residual_set_refuses_data_after_the_cutoff(monkeypatch, xlk_params):
    with pytest.raises(ValueError, match="after the information cutoff"):
        standardized_residual_set("XLK", params=dataclasses.replace(xlk_params, fit_end="2026-11-20"))
    real = D.load_fund

    def leaky(name, **kw):
        df = real(name, **kw)
        extra = df.iloc[[-1]].copy()
        extra["date"] = pd.Timestamp("2026-11-20")
        return pd.concat([df, extra], ignore_index=True)

    monkeypatch.setattr(D, "load_fund", leaky)
    with pytest.raises(AssertionError, match="after the information cutoff"):
        standardized_residual_set("XLK", params=xlk_params)


def test_residual_set_ends_at_an_earlier_fit_end(xlk_returns, xlk_params):
    """A refit that ends before the cutoff (T15) gets residuals through its own last return only."""
    early = dataclasses.replace(xlk_params, fit_end="2021-11-19")
    dates, z, info = standardized_residual_set("XLK", params=early)
    inside = xlk_returns["date"] <= pd.Timestamp("2021-11-19")
    assert dates.max() == np.datetime64("2021-11-19") and z.size == int(inside.sum()) == info["count"]
    assert info["source"] == "params given"


def test_residual_set_window_must_match_the_fit(xlk_params):
    # a fit window that starts on a day with no return (a Sunday) is refused
    with pytest.raises(ValueError, match="the fit"):
        standardized_residual_set("XLK", params=dataclasses.replace(xlk_params, fit_start="1999-01-03"))
    with pytest.raises(ValueError, match="GARCH-type"):
        standardized_residual_set("XLK", model="const_t")


@pytest.mark.skipif(not (PATHS["tables"] / "garch_fits.csv").exists(),
                    reason="needs outputs/tables/garch_fits.csv from scripts/03_fit_returns.py")
@pytest.mark.parametrize("fund_name", ["VTI", "GLD", "XLK"])
def test_fhs_vol_from_the_fit_table(fund_name):
    """Default path: the confirmed gjr_t full-history fit. standardized_residual_set itself
    asserts that the count equals the fit's n and that its filter reproduces sigma1."""
    v = fhs_vol(fund_name)
    p = M.load_garch_params(fund_name)
    assert v.params == p and v.fund == fund_name and v.model == "gjr_t" and v.window == "full"
    assert v.fit_end == str(CUTOFF) and v.count > 5000
    assert abs(v.resid.mean()) < 1e-12 and abs(v.resid.var() - 1.0) < 1e-12
    assert abs(v.raw_mean) < 0.05 and abs(v.raw_sd - 1.0) < 0.01
    m = fhs_vol(fund_name, match_persistence=True)
    assert m.persistence == pytest.approx(m.fitted_persistence, abs=1e-12)
    assert m.sim_params.asym == pytest.approx(p.asym * m.asym_scale, rel=1e-15)


def test_fhs_persistence_is_the_mean_variance_update(xlk_fhs):
    """E over the residual set of the next variance equals omega + persistence * s2, exactly."""
    for v in (xlk_fhs, dataclasses.replace(xlk_fhs, asym_scale=0.5 / xlk_fhs.left_moment)):
        p = v.sim_params
        for s2 in (1e-4, 9e-4):
            nxt = garch_next_variance(p, s2, math.sqrt(s2) * v.resid)
            assert nxt.mean() == pytest.approx(p.omega + v.persistence * s2, rel=1e-12)
    m = dataclasses.replace(xlk_fhs, asym_scale=0.5 / xlk_fhs.left_moment)
    assert m.persistence == pytest.approx(m.fitted_persistence, abs=1e-12)
    # the skewed residuals put more than half of E[z^2] below zero, so plain FHS persists longer
    assert xlk_fhs.left_moment > 0.5 and xlk_fhs.persistence > xlk_fhs.fitted_persistence


def test_fhs_drift_condition_at_every_close(xlk_fhs):
    n = 20000
    q = _q_sched()
    p, info = simulate_paths_with_info(n, CAL, R, q, xlk_fhs, rng("test", "XLK"))
    assert info.model == "fhs" and math.isnan(info.nu) and info.n_draws == N * n
    ratio = _gross_ratio(p)
    zscore = (ratio.mean(axis=1) - 1.0) / (ratio.std(axis=1, ddof=1) / np.sqrt(n))
    assert np.all(np.abs(zscore) < Z_TOL), (np.argmax(np.abs(zscore)) + 1, np.abs(zscore).max())
    z = (ratio - 1.0) / p.sigma[:-1]
    kurt = float(np.mean(xlk_fhs.resid ** 4))
    assert abs(z.mean()) < Z_TOL * z.std() / np.sqrt(z.size)
    assert abs(z.var() - 1.0) < Z_TOL * np.sqrt((kurt - 1.0) / z.size), z.var()
    np.testing.assert_allclose(p.dist[1:], q[1:, None] * p.I[:-1], rtol=1e-14)
    assert np.all(p.sigma[0] == xlk_fhs.params.sigma1)
    assert info.n_nonpositive_level < 1e-4 * info.n_draws


def test_fhs_innovations_are_residuals_drawn_in_order(xlk_fhs):
    """Every recovered innovation is a member of the residual set, and the main stream draws
    one rng.integers(0, m, n) per step (after the spawn for redraws). The only entries that
    differ from the main-stream draw are the bad draws, which were redrawn."""
    n = 400
    q = _q_sched()
    p, info = simulate_paths_with_info(n, CAL, R, q, xlk_fhs, rng("test", "GLD"))
    z_rec = ((p.I[1:] + p.dist[1:]) / (p.growth[1:, None] * p.I[:-1]) - 1.0) / p.sigma[:-1]
    srt = np.sort(xlk_fhs.resid)
    pos = np.clip(np.searchsorted(srt, z_rec), 1, srt.size - 1)
    near = np.minimum(np.abs(z_rec - srt[pos - 1]), np.abs(z_rec - srt[pos]))
    assert near.max() < 1e-9
    g = rng("test", "GLD")
    g.spawn(1)
    m = xlk_fhs.resid.size
    expect = np.stack([xlk_fhs.resid[g.integers(0, m, n)] for _ in range(N)])
    redrawn = np.abs(z_rec - expect) > 1e-9
    assert redrawn.sum() == info.n_nonpositive_level > 0      # this seed has some bad draws
    t_bad = np.flatnonzero(redrawn.any(axis=1)) + 1
    assert tuple(t_bad) == info.bad_steps
    first = p.growth[1:, None] * (1.0 + p.sigma[:-1] * expect) - q[1:, None]
    assert np.all(first[redrawn] <= 0.0) and np.all(first[~redrawn] > 0.0)


@pytest.mark.parametrize("match", [False, True], ids=["fitted", "matched"])
def test_fhs_variance_recursion_by_hand(xlk_fhs, match):
    v = dataclasses.replace(xlk_fhs, asym_scale=0.5 / xlk_fhs.left_moment) if match else xlk_fhs
    P = v.sim_params
    assert (P.asym != xlk_fhs.params.asym) == match
    cal = _small_cal(6)
    q = np.zeros(cal.N + 1)
    q[3] = 0.005
    p = simulate_paths(4, cal, R, q, v, rng("test", "XLK"))
    for j in range(4):
        s2 = v.params.sigma1 ** 2
        for t in range(1, cal.N + 1):
            e = (p.I[t, j] + p.dist[t, j]) / (p.growth[t] * p.I[t - 1, j]) - 1.0
            s2 = P.omega + (P.alpha + P.asym * (1.0 if e < 0 else 0.0)) * e * e + P.beta * s2
            assert p.sigma[t, j] == pytest.approx(np.sqrt(s2), rel=1e-10), (t, j)


def test_fhs_same_rng_call_same_paths(xlk_fhs):
    a, ia = simulate_paths_with_info(200, CAL, R, _q_sched(), xlk_fhs, rng("test", "VTI"))
    b, ib = simulate_paths_with_info(200, CAL, R, _q_sched(), xlk_fhs, rng("test", "VTI"))
    c = simulate_paths(200, CAL, R, _q_sched(), xlk_fhs, rng("test", "GLD"))
    for name in ("I", "dist", "growth", "sigma"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.I, c.I)
    same = [f.name for f in dataclasses.fields(SimInfo) if f.name != "nu"]
    assert all(getattr(ia, k) == getattr(ib, k) for k in same) and math.isnan(ib.nu)


def test_fhs_bad_draws_counted_and_redrawn():
    """sigma fixed at 0.5 (omega = 0.25, no ARCH terms): a draw is bad when z <= -2, which a
    standardized normal sample of 2,000 values has with frequency F = mean(z <= -2)."""
    z, _, _ = standardize_residuals(np.random.default_rng(7).standard_normal(2000))
    flat = GarchParams(omega=0.25, alpha=0.0, asym=0.0, beta=0.0, nu=np.inf, sigma1=0.5,
                       fit_start="", fit_end="")
    v = FHSVol(params=flat, resid=z)
    assert v.bad_sigma == pytest.approx(1.0 / abs(z.min()))
    n = 400
    q = _q_sched(level=0.02, every=5)
    p, info = simulate_paths_with_info(n, CAL, R, q, v, rng("train", "VTI"))
    assert np.all(p.sigma == 0.5)
    F = float(np.mean(1.0 + 0.5 * z <= 0.0))
    expected = F * N * n
    assert abs(info.n_bad - expected) < Z_TOL * np.sqrt(expected * (1 - F))
    assert info.n_nonpositive_level >= info.n_bad > 0 and info.n_redraw_rounds >= 1
    assert np.all(p.I > 0)
    # redrawn innovations are still residuals, and none leaves a non-positive level
    z_rec = (_gross_ratio(p) - 1.0) / 0.5
    srt = np.sort(z)
    pos = np.clip(np.searchsorted(srt, z_rec), 1, srt.size - 1)
    assert np.minimum(np.abs(z_rec - srt[pos - 1]), np.abs(z_rec - srt[pos])).max() < 1e-9
    assert np.all(p.growth[1:, None] * (1.0 + 0.5 * z_rec) > q[1:, None])
    p2, info2 = simulate_paths_with_info(n, CAL, R, q, v, rng("train", "VTI"))
    assert info2.n_bad == info.n_bad and info2.bad_steps == info.bad_steps
    np.testing.assert_array_equal(p.I, p2.I)


def test_exercise_rule_and_policy_run_on_fhs_paths(xlk_fhs):
    """Smoke test: an LSMC rule that reads sigma and a band policy that feeds paths.sigma to
    its target both run on FHS paths, and the account engine accepts the result."""
    from src.config import fund
    from src.engine import run_account
    from src.exercise import EuropeanRule, LSMCRule, option_value
    from src.policies import FixedBand
    from scipy.special import ndtr

    class SigmaTarget:
        """Black-Scholes put delta at the path's sigma, recording what it was given."""
        def __init__(self):
            self.seen = []

        def opt_delta(self, t, I, sigma=None):
            self.seen.append(sigma)
            sd = np.asarray(sigma) * np.sqrt(max(N - t, 1))
            return ndtr((np.log(I / 85.0) + 0.5 * sd * sd) / sd) - 1.0

        def opt_gamma(self, t, I, sigma=None):
            return np.zeros_like(I)

    terms = fund("XLK")
    B, K = terms["B"], terms["K"]
    fit = simulate_paths(3000, CAL, R, _q_sched(), xlk_fhs, rng("lsmc", "XLK"))
    ev = simulate_paths(3000, CAL, R, _q_sched(), xlk_fhs, rng("test", "XLK"))
    rule = LSMCRule.fit(fit, B, K, "x3_sigma")
    assert rule.cols[:, 4:].any()                         # volatility columns were used
    end = rule.end(ev, B, K)
    v_lsmc, se, _ = option_value(ev, end, K)
    v_eur, _, _ = option_value(ev, EuropeanRule().end(ev, B, K), K)
    assert v_lsmc > 0 and v_eur > 0 and np.isfinite(se)
    target = SigmaTarget()
    H = FixedBand(0.05).positions(ev, end, target)
    assert target.seen and all(s is not None for s in target.seen)
    np.testing.assert_array_equal(target.seen[0], ev.sigma[0, end.tau > 0])
    res = run_account(ev, H, end, terms["P"], K, terms["c"])
    assert res.W.shape == (ev.n,) and np.all(np.isfinite(res.W))
