"""T2: the knock-out put lattice (src/lattice.py) against closed forms, Monte Carlo and itself."""
import numpy as np
import pytest
from scipy.stats import norm

from src.config import FUNDS, fund, rng
from src.interfaces import HedgeTarget
from src.lattice import (LatticeTarget, bs_put_forward, build_target, forward_factor,
                         lattice_value, solve_lattice)
from src.trading_calendar import contract_calendar

CAL = contract_calendar()
N = CAL.N
U = CAL.u
DT = np.diff(U, prepend=0.0)  # calendar step lengths, u_t - u_{t-1}
TERMS = fund(FUNDS[0])
K, R = float(TERMS["K"]), float(TERMS["r"])
BARRIERS = [float(fund(f)["B"]) for f in FUNDS]


def _q_sched(level=0.004, every=63):
    """A test distribution schedule: q on every 63rd close (about quarterly)."""
    q = np.zeros(N + 1)
    q[every::every] = level
    return q


def test_calendar_matches_handout():
    assert N == 251 and U[-1] == 1.0
    steps = np.round(np.diff(U) * 365).astype(int)
    assert sorted(np.unique(steps, return_counts=True)[1].tolist()) == [1, 9, 43, 198]


@pytest.mark.parametrize("sigma", [0.005, 0.01, 0.02, 0.03])
def test_european_no_barrier_matches_black_scholes(sigma):
    v = lattice_value(sigma, K, np.inf, R, CAL, american=False)
    bs = bs_put_forward(100.0 * np.exp(R * U[-1]), K, sigma * np.sqrt(N), np.exp(-R * U[-1]))
    assert abs(v - bs) < 1e-3, (v, bs)


@pytest.mark.parametrize("sigma", [0.01, 0.025])
def test_european_with_distributions_matches_adjusted_black_scholes(sigma):
    q = _q_sched(0.005)
    v = lattice_value(sigma, K, np.inf, R, CAL, q_sched=q, american=False)
    # E[I_t] = (exp(r dt_t) - q_t) I_{t-1} from E[I_t + q_t I_{t-1}] = exp(r dt_t) I_{t-1},
    # written out here rather than taken from src.lattice.forward_factor
    F = 100.0 * np.prod(np.exp(R * DT[1:]) - q[1:])
    bs = bs_put_forward(F, K, sigma * np.sqrt(N), np.exp(-R * U[-1]))
    v0 = lattice_value(sigma, K, np.inf, R, CAL, american=False)
    assert abs(v - bs) < 1e-3, (v, bs)
    assert v > v0 + 0.05  # distributions lower the expected level, so the put is worth more


def test_european_knockout_with_distributions_matches_monte_carlo():
    """Exact lognormal simulation of the same dynamics, barrier checked at closes t >= 1."""
    sigma, B = 0.02, BARRIERS[0]
    q = _q_sched(0.006)
    v = lattice_value(sigma, K, B, R, CAL, q_sched=q, american=False)
    g = np.exp(R * DT) - q  # written out independently of src.lattice.forward_factor
    n = 40_000
    gen = rng("test", None, extra=2002)
    I = np.full(n, 100.0)
    alive = np.ones(n, dtype=bool)
    for t in range(1, N + 1):
        I = I * g[t] * np.exp(-0.5 * sigma ** 2 + sigma * gen.standard_normal(n))
        alive &= I < B
    pay = np.exp(-R * U[-1]) * np.where(alive, np.maximum(K - I, 0.0), 0.0)
    se = pay.std(ddof=1) / np.sqrt(n)
    assert abs(v - pay.mean()) < 4.5 * se, (v, pay.mean(), se)
    # the check has power: the barrier is worth about 1.2 here, near 30 standard errors
    v_nob = lattice_value(sigma, K, np.inf, R, CAL, q_sched=q, american=False)
    assert abs(v_nob - pay.mean()) > 10 * se


@pytest.mark.parametrize("sigma", [0.01, 0.025])
def test_european_mid_life_value_delta_gamma_match_black_scholes(sigma):
    """At intermediate closes the remaining life is u_N - u_t in calendar time and N - t
    trading days of variance. A solver that stepped interest by trading days (u_t = t/N)
    would be off here by 3e-3 to 2e-2 even though it matches at t = 0, since u_N = 1."""
    sol = solve_lattice(sigma, K, np.inf, R, CAL, american=False)
    I = np.array([75.0, 85.0, 95.0, 105.0])
    for t in (60, 125, 200):
        tau = U[-1] - U[t]
        sd = sigma * np.sqrt(N - t)
        F = I * np.exp(R * tau)
        d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
        bs = np.exp(-R * tau) * (K * norm.cdf(-(d1 - sd)) - F * norm.cdf(-d1))
        bs_delta = -norm.cdf(-d1)
        bs_gamma = norm.pdf(d1) / (I * sd)
        assert np.allclose(sol.value(t, I), bs, atol=2e-4), (t, sol.value(t, I) - bs)
        assert np.allclose(sol.delta(t, I), bs_delta, atol=2e-3), (t, sol.delta(t, I), bs_delta)
        assert np.allclose(sol.gamma(t, I), bs_gamma, rtol=0.02, atol=2e-4), (t, sol.gamma(t, I))


def test_american_knockout_value_is_attained_by_its_exercise_boundary():
    """Exact simulation of the American knock-out put with distributions, using the
    lattice's own exercise region at each close t >= 1 and the knock-out from t = 1.

    The early-exercise premium (American minus European on the same paths) has a small
    standard error, so this checks the barrier, the exercise dates and the wait before
    ex-dates together. A lattice that overstated the premium, for example by exercising
    on the close before an ex-date, would fail."""
    sigma, B = 0.015, BARRIERS[1]
    q = _q_sched(0.006)
    am = solve_lattice(sigma, K, B, R, CAL, q_sched=q, american=True)
    eu = solve_lattice(sigma, K, B, R, CAL, q_sched=q, american=False)
    prem = float(am.value(0, 100.0) - eu.value(0, 100.0))
    n = 60_000
    gen = rng("test", None, extra=2004)
    I = np.full(n, 100.0)
    alive_am = np.ones(n, dtype=bool)
    alive_eu = np.ones(n, dtype=bool)
    pay_am = np.zeros(n)
    for t in range(1, N + 1):
        I = I * (np.exp(R * DT[t]) - q[t]) * np.exp(-0.5 * sigma ** 2 + sigma * gen.standard_normal(n))
        alive_am &= I < B
        alive_eu &= I < B
        stop = alive_am & (I < K) & ((am.value(t, I) <= K - I + 1e-12) | (t == N))
        pay_am[stop] = np.exp(-R * U[t]) * (K - I[stop])
        alive_am &= ~stop
    pay_eu = np.exp(-R * U[-1]) * np.where(alive_eu, np.maximum(K - I, 0.0), 0.0)
    diff = pay_am - pay_eu
    se = diff.std(ddof=1) / np.sqrt(n)
    assert prem > 5 * se                      # early exercise is worth something here
    assert abs(diff.mean() - prem) < 4.5 * se, (diff.mean(), prem, se)
    se_am = pay_am.std(ddof=1) / np.sqrt(n)
    assert abs(pay_am.mean() - am.value(0, 100.0)) < 4.5 * se_am


@pytest.mark.parametrize("B", BARRIERS)
@pytest.mark.parametrize("sigma", [0.005, 0.015, 0.03])
def test_american_at_least_european_and_barrier_lowers_value(B, sigma):
    am = solve_lattice(sigma, K, B, R, CAL, american=True)
    eu = solve_lattice(sigma, K, B, R, CAL, american=False)
    I = np.linspace(40.0, B - 0.01, 60)
    for t in (0, 100, N - 1):
        assert np.all(am.value(t, I) >= eu.value(t, I) - 1e-10)
        if t >= 1:
            assert np.all(am.value(t, I) >= np.maximum(K - I, 0.0) - 1e-10)
    v_nob = lattice_value(sigma, K, np.inf, R, CAL, american=False)
    assert eu.value(0, 100.0) <= v_nob + 1e-5  # two grids agree to about 1e-6


@pytest.mark.parametrize("american", [True, False])
def test_value_is_zero_at_and_above_barrier(american):
    B = BARRIERS[0]
    sol = solve_lattice(0.02, K, B, R, CAL, american=american)
    for t in (1, 50, N - 1, N):
        assert np.all(sol.value(t, np.array([B, B + 1e-9, B * 1.3])) == 0.0)
        assert np.all(sol.delta(t, np.array([B, B * 1.3])) == 0.0)
    # the value rises with the barrier level
    near = lattice_value(0.02, K, 100.5, R, CAL, american=american)
    far = lattice_value(0.02, K, B, R, CAL, american=american)
    assert near < far


@pytest.mark.parametrize("B", BARRIERS)
@pytest.mark.parametrize("sigma", [0.005, 0.03])
def test_grid_refinement_changes_value_by_less_than_a_cent(B, sigma):
    for american in (True, False):
        base = lattice_value(sigma, K, B, R, CAL, american=american)
        fine = lattice_value(sigma, K, B, R, CAL, american=american, nodes_per_sd=16,
                             width_sd=10.0)
        assert abs(fine - base) < 0.01, (american, base, fine)


@pytest.fixture(scope="module")
def target():
    sig = np.array([0.008, 0.012, 0.016, 0.02])
    return build_target(K, BARRIERS[0], R, CAL, sig, q_sched=_q_sched(0.004), n_I=400)


def test_target_implements_protocol_and_signs(target):
    assert isinstance(target, LatticeTarget)
    tgt: HedgeTarget = target  # structural typing
    I = np.linspace(10.0, 130.0, 500)
    for t in (0, 1, 63, 200, N - 1, N):
        d = tgt.opt_delta(t, I, None)
        assert d.shape == I.shape
        assert np.all(d <= 0.0) and np.all(d >= -1.0 - 1e-6)
        assert np.all(d[I >= target.B] == 0.0)
        assert np.all(tgt.opt_gamma(t, I, None)[I >= target.B] == 0.0)
    # below the table: deep in the money, exercised, delta -1
    assert np.allclose(target.opt_delta(10, np.array([5.0, 15.0]), None), -1.0)
    # per-path sigma arrays and clamping outside the sigma grid
    s = np.array([0.001, 0.01, 0.05])
    d = target.opt_delta(30, np.full(3, 95.0), s)
    assert np.isclose(d[0], target.opt_delta(30, np.array([95.0]), np.array([0.008]))[0])
    assert np.isclose(d[2], target.opt_delta(30, np.array([95.0]), np.array([0.02]))[0])


@pytest.mark.parametrize("t", [0, 40, 120])
def test_table_delta_and_gamma_match_finite_differences(target, t):
    sigma = 0.012                                   # on the table's sigma grid
    sol = solve_lattice(sigma, K, target.B, R, CAL, q_sched=_q_sched(0.004))
    I = np.array([80.0, 90.0, 100.0, 105.0])
    hI = 0.05
    fd = (sol.value(t, I + hI) - sol.value(t, I - hI)) / (2 * hI)
    d = target.opt_delta(t, I, np.full(I.shape, sigma))
    assert np.allclose(d, fd, atol=2e-3), (d, fd)
    fd2 = (sol.value(t, I + 0.5) - 2 * sol.value(t, I) + sol.value(t, I - 0.5)) / 0.25
    g = target.opt_gamma(t, I, np.full(I.shape, sigma))
    assert np.allclose(g, fd2, rtol=0.05, atol=2e-4), (g, fd2)


def test_sigma_interpolation_is_close_to_a_direct_solve(target):
    sigma = 0.014                                   # between grid points 0.012 and 0.016
    sol = solve_lattice(sigma, K, target.B, R, CAL, q_sched=_q_sched(0.004))
    I = np.array([85.0, 95.0, 100.0])
    d_direct = sol.delta(20, I)
    d_tab = target.opt_delta(20, I, np.full(3, sigma))
    assert np.allclose(d_tab, d_direct, atol=5e-3), (d_tab, d_direct)
    assert np.isclose(float(target.value(0, 100.0, sigma)), float(sol.value(0, 100.0)),
                      atol=0.02)


def test_save_and_load_round_trip(target, tmp_path):
    path = target.save(tmp_path / "grid.npz")
    back = LatticeTarget.load(path)
    I = np.array([70.0, 99.0, 111.0])
    for t in (0, 77, N):
        # tables are stored as float32
        assert np.allclose(back.opt_delta(t, I, None), target.opt_delta(t, I, None),
                           rtol=1e-6, atol=1e-7)
        assert np.allclose(back.opt_gamma(t, I, np.full(3, 0.019)),
                           target.opt_gamma(t, I, np.full(3, 0.019)), rtol=1e-6, atol=1e-7)
    assert back.B == target.B and back.base_sigma == target.base_sigma


def test_distribution_schedule_is_validated():
    good = _q_sched(0.004)
    assert np.allclose(forward_factor(U, R, good)[1:], np.exp(R * DT[1:]) - good[1:])
    bad_t0 = good.copy()
    bad_t0[0] = 0.01                 # no distribution may be credited at the trade date
    for bad in (good[:-1], bad_t0, -good):
        with pytest.raises(ValueError):
            forward_factor(U, R, bad)
