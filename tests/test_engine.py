"""The account engine against a hand-worked example, a literal transcription of the handout,
the accounting identity, the martingale property of hedging gains, and its input checks."""
import math

import numpy as np
import pytest

from src.engine import AccountError, compare, run_account, summarize
from src.interfaces import Ending, Paths
from src.trading_calendar import calendar_from_dates, cash_growth

P, K, C_RATE, B = 3.0, 85.0, 0.005, 112.0

# ---------------------------------------------------------------------------------------------
# Hand-worked example: four paths, N = 4 closes after the trade date, r = 0 so every number can
# be checked with a calculator. Columns are paths A, B, C, D.
#
# A  ex-date while short, ends at N in the money (85 - 82 = 3 paid)
#    I = 100, 90, 84, 80, 82   dist = 1.0 at t = 2   H = -0.5, -0.8, -1.0, -0.9, 0
#    M0 = 3 + 50 - 0.25                                  = 52.75
#    M1 = 52.75 + 0.3*90 - 0.005*90*0.3                  = 79.615
#    M2 = 79.615 + (-0.8)(1.0) + 0.2*84 - 0.005*84*0.2   = 95.531   (the short pays the distribution)
#    M3 = 95.531 - 0.1*80 - 0.005*80*0.1                 = 87.491
#    M4 = 87.491 - 0.9*82 - 0.005*82*0.9 - 3             = 10.322   W = 10.322
#    costs 0.25 + 0.135 + 0.084 + 0.04 + 0.369 = 0.878
#    gains -0.5(90-100) - 0.8(84+1-90) - 1.0(80-84) - 0.9(82-80) = 5 + 4 + 4 - 1.8 = 11.2
# B  knocked out at t = 3 (I = 113 >= B = 112), pays nothing
#    I = 100, 105, 110, 113, 115   H = -0.3, -0.2, -0.1, 0, 0
#    M0 = 3 + 30 - 0.15 = 32.85;  M1 = 32.85 - 10.5 - 0.0525 = 22.2975
#    M2 = 22.2975 - 11 - 0.055 = 11.2425;  M3 = 11.2425 - 11.3 - 0.0565 = -0.114;  W = -0.114
#    costs 0.15 + 0.0525 + 0.055 + 0.0565 = 0.314;  gains -1.5 - 1.0 - 0.3 = -2.8
# C  exercised early at t = 2, pays 85 - 80 = 5
#    I = 100, 88, 80, 79, 78   H = -0.4, -0.7, 0, 0, 0
#    M0 = 3 + 40 - 0.2 = 42.8;  M1 = 42.8 + 26.4 - 0.132 = 69.068
#    M2 = 69.068 - 56 - 0.28 - 5 = 7.788;  W = 7.788
#    costs 0.2 + 0.132 + 0.28 = 0.612;  gains 4.8 + 5.6 = 10.4
# D  unhedged, alive and out of the money at N: W = P = 3
#    I = 100, 101, 99, 100, 102
# ---------------------------------------------------------------------------------------------
HAND_I = np.array([[100, 90, 84, 80, 82],
                   [100, 105, 110, 113, 115],
                   [100, 88, 80, 79, 78],
                   [100, 101, 99, 100, 102]], dtype=float).T
HAND_DIST = np.zeros_like(HAND_I)
HAND_DIST[2, 0] = 1.0
HAND_H = np.array([[-0.5, -0.8, -1.0, -0.9, 0],
                   [-0.3, -0.2, -0.1, 0, 0],
                   [-0.4, -0.7, 0, 0, 0],
                   [0, 0, 0, 0, 0]], dtype=float).T
HAND_END = Ending(tau=np.array([4, 3, 2, 4]),
                  knocked_out=np.array([False, True, False, False]),
                  exercised=np.array([True, False, True, False]))
HAND_W = [10.322, -0.114, 7.788, 3.0]
HAND_C = [0.878, 0.314, 0.612, 0.0]
HAND_PAYOFF = [3.0, 0.0, 5.0, 0.0]
HAND_GAINS = [11.2, -2.8, 10.4, 0.0]


def test_hand_worked_example():
    paths = Paths(I=HAND_I, dist=HAND_DIST, growth=np.ones(5))
    res = run_account(paths, HAND_H, HAND_END, P, K, C_RATE)
    np.testing.assert_allclose(res.W, HAND_W, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.C, HAND_C, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.payoff, HAND_PAYOFF, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.gains_disc, HAND_GAINS, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# Literal transcription of handout section 3 for one path, in scalar arithmetic with u_t.
# ---------------------------------------------------------------------------------------------
def reference_W(I, dist, H, tau, knocked_out, exercised, u, r, P, K, c):
    M = P - H[0] * I[0] - c * I[0] * abs(H[0])
    for t in range(1, tau + 1):
        M = (math.exp(r * (u[t] - u[t - 1])) * M + H[t - 1] * dist[t]
             - (H[t] - H[t - 1]) * I[t] - c * I[t] * abs(H[t] - H[t - 1]))
    payoff = 0.0 if knocked_out else (max(K - I[tau], 0.0) if exercised else 0.0)
    N = len(I) - 1
    V_N = math.exp(r * (u[N] - u[tau])) * (M - payoff)
    return math.exp(-r * u[N]) * V_N


def test_hand_example_with_interest_matches_reference():
    # Same paths on the contract's first closes: Thu 19, Fri 20, Mon 23, Tue 24, Wed 25 Nov 2026.
    cal = calendar_from_dates(np.array(["2026-11-19", "2026-11-20", "2026-11-23",
                                        "2026-11-24", "2026-11-25"], dtype="datetime64[D]"))
    r = 0.0371
    paths = Paths(I=HAND_I, dist=HAND_DIST, growth=cash_growth(cal, r), cal=cal)
    res = run_account(paths, HAND_H, HAND_END, P, K, C_RATE)
    for j in range(4):
        ref = reference_W(HAND_I[:, j], HAND_DIST[:, j], HAND_H[:, j], HAND_END.tau[j],
                          HAND_END.knocked_out[j], HAND_END.exercised[j], cal.u, r, P, K, C_RATE)
        assert res.W[j] == pytest.approx(ref, abs=1e-12)
    # interest changes the answer: cash of about 80 to 95 held for 6 days at 3.71%
    assert not np.allclose(res.W, HAND_W, atol=1e-3)


def _random_case(seed, n=60, N=12, per_path_growth=False):
    g = np.random.default_rng(seed)
    I = 100 * np.cumprod(np.vstack([np.ones(n), 1 + 0.03 * g.standard_normal((N, n))]), axis=0)
    dist = np.zeros_like(I)
    dist[[4, 9]] = 0.4 * g.random((2, n))
    if per_path_growth:
        growth = np.vstack([np.ones(n), np.exp(0.0002 * g.random((N, n)))])
    else:
        growth = np.r_[1.0, np.exp(0.0371 * g.integers(1, 5, N) / 365)]
    paths = Paths(I=I, dist=dist, growth=growth)
    kind = g.integers(0, 3, n)                       # 0 knock-out, 1 early exercise, 2 to N
    tau = np.where(kind == 2, N, g.integers(1, N + 1, n))
    knocked_out = kind == 0
    exercised = (kind == 1) | ((kind == 2) & (I[N, np.arange(n)] < K))
    ending = Ending(tau=tau, knocked_out=knocked_out, exercised=exercised)
    H = -g.random((N + 1, n))
    H[np.arange(N + 1)[:, None] >= tau[None, :]] = 0.0
    return paths, H, ending


def test_random_paths_match_reference():
    paths, H, ending = _random_case(1)
    days = np.r_[0, np.cumsum(np.round(np.log(paths.growth[1:]) * 365 / 0.0371))].astype(int)
    u = days / 365
    res = run_account(paths, H, ending, P, K, C_RATE)
    for j in range(paths.n):
        ref = reference_W(paths.I[:, j], paths.dist[:, j], H[:, j], ending.tau[j],
                          ending.knocked_out[j], ending.exercised[j], u, 0.0371, P, K, C_RATE)
        assert res.W[j] == pytest.approx(ref, abs=1e-10)


@pytest.mark.parametrize("per_path_growth", [False, True])
def test_accounting_identity(per_path_growth):
    # W = P - C_disc - payoff_disc + gains_disc, with gains computed from positions and prices alone
    paths, H, ending = _random_case(2, per_path_growth=per_path_growth)
    res = run_account(paths, H, ending, P, K, C_RATE)
    np.testing.assert_allclose(res.W, P - res.C_disc - res.payoff_disc + res.gains_disc,
                               rtol=0, atol=1e-10)
    assert np.all(res.C >= res.C_disc - 1e-15)


def test_unhedged_book():
    paths, _, ending = _random_case(3)
    res = run_account(paths, np.zeros((paths.N + 1, paths.n)), ending, P, K, C_RATE)
    assert np.all(res.C == 0)
    np.testing.assert_allclose(res.W, P - res.payoff_disc, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.gains_disc, 0.0)


# ---------------------------------------------------------------------------------------------
# Under the no-risk-premia dynamics, E_t[(I_{t+1} + dist_{t+1}) / G_{t+1}] = I_t / G_t, so any
# position that uses only information up to t earns zero discounted gains on average. A position
# that peeks at the next close does not, which shows the test can catch look-ahead.
# ---------------------------------------------------------------------------------------------
def _martingale_paths(n=40000, N=30, sigma=0.015, q=0.01, seed=11):
    g = np.random.default_rng(seed)
    growth = np.r_[1.0, np.exp(0.0371 * np.tile([1, 1, 3, 1, 1], N)[:N] / 365)]
    I = np.empty((N + 1, n))
    dist = np.zeros((N + 1, n))
    I[0] = 100.0
    for t in range(1, N + 1):
        gross = I[t - 1] * growth[t] * (1 + sigma * g.standard_normal(n))
        dist[t] = q * I[t - 1] if t == 15 else 0.0
        I[t] = gross - dist[t]
    return Paths(I=I, dist=dist, growth=growth)


def _ending_at_N(paths):
    n, N = paths.n, paths.N
    return Ending(tau=np.full(n, N), knocked_out=np.zeros(n, bool), exercised=paths.I[N] < K)


def test_adapted_hedge_gains_average_zero():
    paths = _martingale_paths()
    H = np.clip(-(110 - paths.I) / 30, -1, 0)          # depends on I_t only
    H[-1] = 0.0
    res = run_account(paths, H, _ending_at_N(paths), P, K, C_RATE)
    s = summarize(res, P, 0.2)
    assert abs(s["E_gains_disc"]) < 4 * s["se_E_gains_disc"]


def test_peeking_hedge_is_caught():
    paths = _martingale_paths()
    H = np.zeros_like(paths.I)
    H[:-1] = np.sign(paths.I[1:] - paths.I[:-1])        # knows the next close
    res = run_account(paths, H, _ending_at_N(paths), P, K, C_RATE)
    s = summarize(res, P, 0.2)
    assert s["E_gains_disc"] > 10 * s["se_E_gains_disc"]


# ---------------------------------------------------------------------------------------------
# summarize and compare
# ---------------------------------------------------------------------------------------------
def test_summary_identities_and_standard_errors():
    paths, H, ending = _random_case(4, n=4000, N=20)
    res = run_account(paths, H, ending, P, K, C_RATE)
    gamma = 0.2
    s = summarize(res, P, gamma)
    W = res.W
    assert s["L"] == pytest.approx(-W.mean() + gamma / 2 * W.var(ddof=1), abs=1e-12)
    assert s["Pstar"] - P == pytest.approx(s["L"], abs=1e-12)               # L = P* - P
    split = s["Pstar_payoff"] + s["Pstar_costs"] - s["E_gains_disc"] + s["Pstar_risk"]
    assert s["Pstar"] == pytest.approx(split, abs=1e-10)
    assert s["se_E_W"] == pytest.approx(W.std(ddof=1) / np.sqrt(len(W)))
    # delta-method SE of L against a bootstrap
    g = np.random.default_rng(0)
    boot = []
    for _ in range(400):
        Wb = W[g.integers(0, len(W), len(W))]
        boot.append(-Wb.mean() + gamma / 2 * Wb.var(ddof=1))
    assert s["se_L"] == pytest.approx(np.std(boot), rel=0.15)


def test_compare_paired():
    paths, H, ending = _random_case(5, n=3000)
    a = run_account(paths, H, ending, P, K, C_RATE)
    b = run_account(paths, np.zeros_like(H), ending, P, K, C_RATE)
    d = compare(a, b, 0.2)
    sa, sb = summarize(a, P, 0.2), summarize(b, P, 0.2)
    assert d["dL"] == pytest.approx(sa["L"] - sb["L"], abs=1e-12)
    assert compare(a, a, 0.2) == {"dL": 0.0, "se_dL": 0.0}


# ---------------------------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------------------------
def _hand_paths():
    return Paths(I=HAND_I, dist=HAND_DIST, growth=np.ones(5))


def test_position_after_tau_rejected():
    H = HAND_H.copy()
    H[3, 1] = -0.1                                       # path B still short at its knock-out close
    with pytest.raises(AccountError, match="from tau on"):
        run_account(_hand_paths(), H, HAND_END, P, K, C_RATE)


def test_unexplained_early_end_rejected():
    end = Ending(tau=np.array([4, 3, 2, 4]), knocked_out=np.array([False, False, False, False]),
                 exercised=np.array([True, False, True, False]))
    with pytest.raises(AccountError, match="before N"):
        run_account(_hand_paths(), HAND_H, end, P, K, C_RATE)


def test_missing_automatic_exercise_rejected():
    end = Ending(tau=np.array([4, 3, 2, 4]), knocked_out=np.array([False, True, False, False]),
                 exercised=np.array([False, False, True, False]))   # A is in the money at N
    with pytest.raises(AccountError, match="automatically"):
        run_account(_hand_paths(), HAND_H, end, P, K, C_RATE)


def test_wrong_shape_rejected():
    with pytest.raises(AccountError, match="shape"):
        run_account(_hand_paths(), HAND_H[:, :3], HAND_END, P, K, C_RATE)
