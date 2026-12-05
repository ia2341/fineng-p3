"""src/simulate.py: the drift condition at every close, bad-draw handling, seeds, and the
GJR-GARCH recursion (TASKS.md, T5)."""
import numpy as np
import pytest

from src.config import CONTRACT, rng
from src.interfaces import GarchParams, Paths
from src.trading_calendar import calendar_from_dates, contract_calendar
from src.simulate import (SimInfo, garch_next_variance, simulate_paths,
                          simulate_paths_with_info, standardized_t)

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
