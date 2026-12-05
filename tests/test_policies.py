"""Hedge policies (T6): zeros from tau on, no look-ahead, band rules, formula checks, and an
end-to-end run with the lattice target (T2), the simulator (T5) and the engine (T1)."""
import numpy as np
import pytest
from scipy.special import ndtr

from src.engine import run_account, summarize
from src.interfaces import Ending, GarchParams, Paths
from src.lattice import build_target
from src.policies import (DailyDelta, FixedBand, FixedVol, GarchAverageVol, Leland,
                          ScaledTarget, Unhedged, WhalleyWilmottBand, current_vol)
from src.simulate import simulate_paths
from src.trading_calendar import cash_growth, contract_calendar


# ---------------------------------------------------------------------------------------------
# Stand-in target: European put without barrier, r = 0, daily vol, (N - t) trading days left.
# ---------------------------------------------------------------------------------------------
class BSPutTarget:
    def __init__(self, N, K=85.0, base_sigma=0.012):
        self.N, self.K, self.base_sigma = N, K, base_sigma
        self.calls = []

    def _d1(self, t, I, sigma):
        s = self.base_sigma if sigma is None else np.asarray(sigma, float)
        sd = s * np.sqrt(max(self.N - t, 1))
        return (np.log(I / self.K) + 0.5 * sd * sd) / sd, sd

    def opt_delta(self, t, I, sigma=None):
        self.calls.append((t, None if sigma is None else np.array(sigma, float, ndmin=1)))
        d1, _ = self._d1(t, I, sigma)
        return ndtr(d1) - 1.0

    def opt_gamma(self, t, I, sigma=None):
        d1, sd = self._d1(t, I, sigma)
        return np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (I * sd)


def _paths(n=300, N=40, sigma=0.015, seed=0, with_sigma=True):
    g = np.random.default_rng(seed)
    I = np.empty((N + 1, n))
    I[0] = 100.0
    for t in range(1, N + 1):
        I[t] = I[t - 1] * (1 + sigma * g.standard_normal(n))
    sig = np.full_like(I, sigma) if with_sigma else None
    return Paths(I=I, dist=np.zeros_like(I), growth=np.ones(N + 1), sigma=sig)


def _ending(paths, seed=1, all_to_N=False):
    n, N = paths.n, paths.N
    if all_to_N:
        tau = np.full(n, N)
    else:
        tau = np.random.default_rng(seed).integers(1, N + 1, n)
    ex = (tau < N) | (paths.I[N] < 85.0)
    return Ending(tau=tau, knocked_out=np.zeros(n, bool), exercised=ex)


ALL = [Unhedged(), DailyDelta(), FixedBand(0.05), WhalleyWilmottBand(1.0), Leland(),
       ScaledTarget(0.8, 0.03)]


@pytest.mark.parametrize("policy", ALL, ids=lambda p: p.name)
def test_zero_from_tau_and_shape(policy):
    paths = _paths()
    ending = _ending(paths)
    H = policy.positions(paths, ending, BSPutTarget(paths.N))
    assert H.shape == (paths.N + 1, paths.n)
    after = np.arange(paths.N + 1)[:, None] >= ending.tau[None, :]
    assert np.all(H[after] == 0.0)
    assert np.all(H <= 0)                             # never long the fund against a short put
    if not isinstance(policy, Unhedged):
        # (a band wider than |delta| can leave a path unhedged, so only ask for some positions)
        assert np.count_nonzero(H) > 0


@pytest.mark.parametrize("policy", ALL, ids=lambda p: p.name)
def test_no_look_ahead(policy):
    # Changing prices and volatilities after close t0 must not change any position up to t0.
    paths = _paths(seed=3)
    ending = _ending(paths, all_to_N=True)
    t0 = 17
    H = policy.positions(paths, ending, BSPutTarget(paths.N))
    I2, s2 = paths.I.copy(), paths.sigma.copy()
    g = np.random.default_rng(9)
    I2[t0 + 1:] *= np.exp(0.2 * g.standard_normal(I2[t0 + 1:].shape))
    s2[t0 + 1:] *= 1.5
    paths2 = Paths(I=I2, dist=paths.dist, growth=paths.growth, sigma=s2)
    H2 = policy.positions(paths2, ending, BSPutTarget(paths.N))
    np.testing.assert_array_equal(H[:t0 + 1], H2[:t0 + 1])
    if not isinstance(policy, Unhedged):
        assert not np.allclose(H[t0 + 2:], H2[t0 + 2:])    # the perturbation does matter later


def _band_check(H, centre, half, alive_rows, tol=1e-12):
    """Inside the band: hold. Outside: move to the nearest edge. Positions within tol of an
    edge (left there by the previous step's rounding) may be either."""
    n_out = 0
    for t in alive_rows:
        prev = H[t - 1] if t > 0 else np.zeros(H.shape[1])
        gap = np.abs(prev - centre[t]) - half[t]
        inside, out = gap < -tol, gap > tol
        np.testing.assert_array_equal(H[t][inside], prev[inside])
        np.testing.assert_allclose(np.abs(H[t][out] - centre[t][out]), half[t][out], rtol=1e-9, atol=1e-12)
        assert np.all(np.sign(H[t][out] - centre[t][out]) == np.sign(prev[out] - centre[t][out]))
        assert np.all(np.abs(H[t] - prev)[~inside & ~out] < 10 * tol)
        n_out += np.count_nonzero(out)
    assert n_out > 0                                   # the check exercised the trading branch


def _targets(paths, tgt, k=1.0):
    N = paths.N
    d = np.array([tgt.opt_delta(t, paths.I[t], paths.sigma[t]) for t in range(N + 1)])
    gm = np.array([tgt.opt_gamma(t, paths.I[t], paths.sigma[t]) for t in range(N + 1)])
    return k * d, gm


def test_fixed_band_trades_only_to_edge():
    paths = _paths(seed=4)
    ending = _ending(paths, all_to_N=True)
    tgt = BSPutTarget(paths.N)
    w = 0.04
    H = FixedBand(w).positions(paths, ending, tgt)
    d, _ = _targets(paths, tgt)
    _band_check(H, d, np.full_like(d, w), range(paths.N))
    # the band saves trading: fewer closes with a trade than daily delta
    trades = np.count_nonzero(np.diff(H[:-1], axis=0, prepend=0.0))
    assert trades < 0.5 * np.count_nonzero(np.diff(d[:-1], axis=0, prepend=0.0))


def test_whalley_wilmott_band_trades_only_to_edge():
    paths = _paths(seed=5)
    ending = _ending(paths, all_to_N=True)
    tgt = BSPutTarget(paths.N)
    pol = WhalleyWilmottBand(1.0)
    H = pol.positions(paths, ending, tgt)
    d, gm = _targets(paths, tgt)
    half = np.array([pol.half_width(paths.I[t], gm[t]) for t in range(paths.N + 1)])
    _band_check(H, d, half, range(paths.N))


def test_scaled_target_band():
    paths = _paths(seed=6)
    ending = _ending(paths, all_to_N=True)
    tgt = BSPutTarget(paths.N)
    H = ScaledTarget(0.7, 0.02).positions(paths, ending, tgt)
    d, _ = _targets(paths, tgt, k=0.7)
    _band_check(H, d, np.full_like(d, 0.02), range(paths.N))


def test_special_cases_reduce_to_daily_delta_or_zero():
    paths = _paths(seed=7)
    ending = _ending(paths)
    tgt = BSPutTarget(paths.N)
    dd = DailyDelta().positions(paths, ending, tgt)
    for p in (FixedBand(0.0), ScaledTarget(1.0, 0.0), WhalleyWilmottBand(1.0, c=0.0),
              Leland(c=0.0)):
        np.testing.assert_allclose(p.positions(paths, ending, tgt), dd, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(ScaledTarget(0.0, 0.0).positions(paths, ending, tgt), 0.0)


def test_whalley_wilmott_half_width_by_hand():
    # (3 c I Gamma^2 / (2 gamma))^(1/3) with c = 0.005, I = 100, Gamma = 0.02, gamma = 0.2:
    # 1.5 * 0.005 * 100 * 0.0004 / 0.2 = 0.0015, cube root 0.114471...
    pol = WhalleyWilmottBand(1.0, c=0.005, gamma=0.2)
    assert pol.half_width(np.array([100.0]), np.array([0.02]))[0] == pytest.approx(0.0015 ** (1 / 3), rel=1e-14)
    assert pol.half_width(np.array([100.0]), np.array([-0.02]))[0] == pytest.approx(0.0015 ** (1 / 3))
    # width grows as c^(1/3): eight times the cost, twice the width
    wide = WhalleyWilmottBand(1.0, c=0.04, gamma=0.2)
    assert wide.half_width(np.array([100.0]), np.array([0.02]))[0] == pytest.approx(2 * 0.0015 ** (1 / 3))


def test_leland_volatility_by_hand():
    # sigma = 1% a day, c = 0.5% one way, so k = 1% round trip and A = sqrt(2/pi) = 0.7979
    pol = Leland(c=0.005)
    assert pol.leland_number(np.array([0.01]))[0] == pytest.approx(np.sqrt(2 / np.pi), rel=1e-14)
    assert pol.leland_vol(np.array([0.01]))[0] == pytest.approx(0.01 * np.sqrt(1 + np.sqrt(2 / np.pi)))
    # positions equal daily delta read at the Leland volatility
    paths = _paths(seed=8, sigma=0.01)
    ending = _ending(paths)
    tgt = BSPutTarget(paths.N)
    lel = pol.positions(paths, ending, tgt)
    dd = DailyDelta(vol=FixedVol(0.01 * np.sqrt(1 + np.sqrt(2 / np.pi)))).positions(paths, ending, tgt)
    np.testing.assert_allclose(lel, dd, rtol=0, atol=1e-14)
    # higher volatility makes the out-of-the-money put's delta larger in size
    assert np.all(np.abs(lel[0]) > np.abs(DailyDelta().positions(paths, ending, tgt)[0]))


def test_leland_needs_a_volatility():
    paths = _paths(with_sigma=False)
    with pytest.raises(ValueError, match="volatility"):
        Leland().positions(paths, _ending(paths), BSPutTarget(paths.N))
    # with a fixed volatility it runs
    Leland(vol=FixedVol(0.012)).positions(paths, _ending(paths), BSPutTarget(paths.N))


def test_paths_without_sigma_use_the_targets_base_volatility():
    paths = _paths(with_sigma=False)
    tgt = BSPutTarget(paths.N)
    DailyDelta().positions(paths, _ending(paths), tgt)
    assert all(s is None for _, s in tgt.calls)


# ---------------------------------------------------------------------------------------------
# Volatility fed to the target
# ---------------------------------------------------------------------------------------------
ILLUSTRATIVE = GarchParams(omega=2e-6, alpha=0.03, asym=0.10, beta=0.90, nu=7.0, sigma1=0.02,
                           fit_start="", fit_end="")


def test_garch_average_vol_formula_edges():
    f = GarchAverageVol(ILLUSTRATIVE)
    assert f.phi == pytest.approx(0.98)
    s_bar = np.sqrt(2e-6 / 0.02)
    # one step left: the average is the current variance
    assert f(250, np.array([0.02]), 251)[0] == pytest.approx(0.02)
    # at the long-run level the forecast stays there
    assert f(0, np.array([s_bar]), 251)[0] == pytest.approx(s_bar)
    # between the current and long-run levels otherwise
    v = f(0, np.array([0.02]), 251)[0]
    assert s_bar < v < 0.02
    assert f(0, None, 251) is None


def test_garch_average_vol_matches_simulation():
    # E[mean of s2 over the remaining steps | s_t] is linear in s2_t, so averaging the formula
    # over simulated s_t must match the simulated average of future variances.
    cal = contract_calendar()
    N, n = cal.N, 40000
    paths = simulate_paths(n, cal, 0.0371, np.zeros(N + 1), ILLUSTRATIVE, np.random.default_rng(5))
    f = GarchAverageVol(ILLUSTRATIVE)
    for t in (0, 100, 200):
        realized = np.mean(paths.sigma[t:N] ** 2, axis=0)
        predicted = f(t, paths.sigma[t], N) ** 2
        se = realized.std(ddof=1) / np.sqrt(n)
        assert abs(realized.mean() - predicted.mean()) < 4 * se + 1e-3 * predicted.mean()


def test_vol_inputs_reach_the_target():
    paths = _paths(n=50, seed=10)
    ending = _ending(paths, all_to_N=True)
    tgt = BSPutTarget(paths.N)
    DailyDelta(vol=GarchAverageVol(ILLUSTRATIVE)).positions(paths, ending, tgt)
    t, s = tgt.calls[5]
    np.testing.assert_allclose(s, GarchAverageVol(ILLUSTRATIVE)(t, paths.sigma[t], paths.N))
    tgt.calls.clear()
    DailyDelta(vol=FixedVol(0.02)).positions(paths, ending, tgt)
    assert all(np.all(s == 0.02) for _, s in tgt.calls)
    row = paths.sigma[3]
    assert current_vol(3, row, paths.N) is row


def test_parameter_checks():
    for bad in (lambda: FixedBand(-0.1), lambda: WhalleyWilmottBand(-1.0),
                lambda: WhalleyWilmottBand(1.0, gamma=0.0), lambda: ScaledTarget(-1.0, 0.0),
                lambda: Leland(dt=0.0)):
        with pytest.raises(ValueError):
            bad()


# ---------------------------------------------------------------------------------------------
# End to end: lattice target, simulated paths, knock-out and expiry, engine. Sanity checks only;
# the reported comparison of policies is T14's job.
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def end_to_end():
    cal = contract_calendar()
    K, B, r, s = 85.0, 112.0, 0.0371, 0.012
    tgt = build_target(K, B, r, cal, [0.008, 0.012, 0.016], q_sched=None, american=True,
                       base_sigma=s, n_I=150, nodes_per_sd=6)
    paths = simulate_paths(3000, cal, r, np.zeros(cal.N + 1), s, np.random.default_rng(21))
    N, n = cal.N, paths.n
    hit = paths.I[1:] >= B
    ko = hit.any(axis=0)
    tau = np.where(ko, hit.argmax(axis=0) + 1, N)
    ending = Ending(tau=tau, knocked_out=ko, exercised=~ko & (paths.I[N] < K))
    results = {}
    for p in (Unhedged(), DailyDelta(), FixedBand(0.05), WhalleyWilmottBand(1.0), Leland(),
              ScaledTarget(0.8, 0.03)):
        H = p.positions(paths, ending, tgt)
        results[p.name] = summarize(run_account(paths, H, ending, 3.20, K, 0.005), 3.20, 0.2)
    return results


def test_end_to_end_runs_and_gains_average_zero(end_to_end):
    for name, s in end_to_end.items():
        assert abs(s["E_gains_disc"]) < 4 * s["se_E_gains_disc"] + 1e-12, name


def test_end_to_end_orderings(end_to_end):
    un, dd = end_to_end["unhedged"], end_to_end["daily_delta"]
    assert dd["SD_W"] < 0.5 * un["SD_W"]                       # hedging removes most of the risk
    assert end_to_end["fixed_band(w=0.05)"]["E_C"] < dd["E_C"]  # the band trades less
    assert end_to_end["whalley_wilmott(k=1)"]["E_C"] < dd["E_C"]
    assert un["E_C"] == 0.0
