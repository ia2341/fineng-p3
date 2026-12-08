"""T7: the holder's exercise rules (src/exercise.py)."""
import math

import numpy as np
import pytest

from src import exercise as X
from src.config import rng
from src.engine import run_account
from src.interfaces import Ending, GarchParams, Paths
from src.lattice import solve_lattice
from src.simulate import simulate_paths
from src.trading_calendar import contract_calendar

CAL = contract_calendar()
N = CAL.N
R = 0.0371
K = 85.0
B = 114.0                        # GLD's knock-out level
SIGMA = 0.015                    # 1.5% a day, about 24% a year


def q_quarterly(level=0.006, every=63):
    q = np.zeros(N + 1)
    q[every::every] = level
    return q


# Illustrative GJR-GARCH-t parameters near the XLK fit (not read from outputs/, so the tests do
# not depend on a rebuild): long-run vol about 28% a year, persistence 0.994, start near 47%.
GARCH = GarchParams(omega=1.8e-6, alpha=0.023, asym=0.134, beta=0.9035, nu=7.9, sigma1=0.0297,
                    fit_start="", fit_end="", mu_fit=0.0)


def paired(a, b):
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


@pytest.fixture(scope="module")
def const_sets():
    """Constant-volatility paths with quarterly distributions: one set to fit, one to value."""
    q = q_quarterly()
    fit = simulate_paths(50_000, CAL, R, q, SIGMA, rng("lsmc", None, extra=7001))
    ev = simulate_paths(100_000, CAL, R, q, SIGMA, rng("test", None, extra=7002))
    return q, fit, ev


@pytest.fixture(scope="module")
def garch_sets():
    q = np.zeros(N + 1)
    fit = simulate_paths(20_000, CAL, R, q, GARCH, rng("lsmc", None, extra=7003))
    ev = simulate_paths(40_000, CAL, R, q, GARCH, rng("test", None, extra=7004))
    return q, fit, ev


# ------------------------------------------------------------------ endings by hand

def hand_paths():
    """Five paths over five closes, B = 114, K = 85, no interest."""
    I = np.array([
        [100, 115, 80, 70, 60, 50],     # knocked out at t = 1; stays dead though it ends deep in the money
        [100, 90, 50, 70, 80, 90],      # deep in the money at t = 2: the test rule exercises
        [100, 95, 100, 110, 113, 80],   # in the money only at N: exercised automatically
        [100, 99, 101, 102, 103, 104],  # out of the money at N: ends quietly at N
        [100, 84, 84, 120, 70, 60],     # in the money at 1 and 2 but not exercised; knocked out at 3
    ], dtype=float).T
    return Paths(I=I, dist=np.zeros_like(I), growth=np.ones(I.shape[0]))


def test_knockout_time():
    p = hand_paths()
    np.testing.assert_array_equal(X.knockout_time(p.I, 114.0), [1, 6, 6, 6, 3])


def test_forward_walk_by_hand():
    p = hand_paths()

    def decide(t, idx):                 # exercise only below 60
        return p.I[t, idx] < 60

    e = X._forward(p, 114.0, K, decide)
    np.testing.assert_array_equal(e.tau, [1, 2, 5, 5, 3])
    np.testing.assert_array_equal(e.knocked_out, [True, False, False, False, True])
    np.testing.assert_array_equal(e.exercised, [False, True, True, False, False])
    v, _, d = X.option_value(p, e, K)
    np.testing.assert_allclose(d, [0, 35, 5, 0, 0])
    assert v == pytest.approx(8.0)
    # the engine accepts the ending, and unhedged W = P - discounted payoff
    res = run_account(p, np.zeros_like(p.I), e, P=3.0, K=K, c=0.005)
    np.testing.assert_allclose(res.W, 3.0 - d, atol=1e-12)


def test_european_rule_by_hand():
    e = X.EuropeanRule().end(hand_paths(), 114.0, K)
    np.testing.assert_array_equal(e.tau, [1, 5, 5, 5, 3])
    np.testing.assert_array_equal(e.exercised, [False, False, True, False, False])


def test_first_itm_rule_by_hand():
    """Knock-out path, early exercise at the first in-the-money close, expiry exercise, a quiet
    end at N, and exercise at t = 1 (path 4 is in the money at once, so it never reaches its
    knock-out at t = 3)."""
    p = hand_paths()
    e = X.FirstInTheMoneyRule().end(p, 114.0, K)
    np.testing.assert_array_equal(e.tau, [1, 2, 5, 5, 1])
    np.testing.assert_array_equal(e.knocked_out, [True, False, False, False, False])
    np.testing.assert_array_equal(e.exercised, [False, True, True, False, True])
    v, _, d = X.option_value(p, e, K)
    np.testing.assert_allclose(d, [0, 35, 5, 0, 1])
    assert v == pytest.approx(41 / 5)


def test_first_itm_rule_is_strict_and_dead_options_stay_dead():
    """I_t = K is not in the money (payoff 0), so the holder waits; after a knock-out a later
    in-the-money close pays nothing."""
    I = np.array([
        [100, 85, 90, 84, 80, 70],      # at the strike at t = 1: waits; exercises at t = 3 (pays 1)
        [100, 105, 116, 80, 70, 60],    # knocked out at t = 2, before it is ever in the money
        [100, 85, 85, 85, 85, 85],      # at the strike every close: never exercised, ends at N
    ], dtype=float).T
    p = Paths(I=I, dist=np.zeros_like(I), growth=np.ones(I.shape[0]))
    e = X.FirstInTheMoneyRule().end(p, 114.0, K)
    np.testing.assert_array_equal(e.tau, [3, 2, 5])
    np.testing.assert_array_equal(e.knocked_out, [False, True, False])
    np.testing.assert_array_equal(e.exercised, [True, False, False])
    # every exercise pays a positive amount, and no alive close before tau was in the money
    cols = np.arange(p.n)
    assert np.all(K - p.I[e.tau[e.exercised], cols[e.exercised]] > 0)
    for j in range(p.n):
        assert not np.any(p.I[1:e.tau[j], j] < K)


def test_first_itm_rule_against_a_loop(garch_sets):
    """On GJR-GARCH paths the rule matches a plain per-path loop over the contract terms."""
    _, _, ev = garch_sets
    sub = Paths(I=ev.I[:, :500], dist=ev.dist[:, :500], growth=ev.growth, sigma=ev.sigma[:, :500],
                cal=ev.cal)
    e = X.FirstInTheMoneyRule().end(sub, B, K)
    for j in range(sub.n):
        tau, ko, ex = N, False, False
        for t in range(1, N + 1):
            x = sub.I[t, j]
            if x >= B:
                tau, ko = t, True
                break
            if x < K:
                tau, ex = t, True
                break
        assert (e.tau[j], e.knocked_out[j], e.exercised[j]) == (tau, ko, ex), j
    assert e.exercised.any() and e.knocked_out.any()


# ------------------------------------------------------------------ the lecture's 8-path example

def test_reproduces_longstaff_schwartz_example():
    """Longstaff and Schwartz (2001, pp. 116-120), as in course_kit/lsm/lsm_worked_example.py:
    K = 1.10, three exercise dates, 6% a period. Prices scaled by 100 (I_0 = 100), which leaves
    every decision unchanged and scales the value to 100 x 0.1144. No barrier."""
    S = np.array([
        [1.00, 1.09, 1.08, 1.34], [1.00, 1.16, 1.26, 1.54], [1.00, 1.22, 1.07, 1.03],
        [1.00, 0.93, 0.97, 0.92], [1.00, 1.11, 1.56, 1.52], [1.00, 0.76, 0.77, 0.90],
        [1.00, 0.92, 0.84, 1.01], [1.00, 0.88, 1.22, 1.34]])
    I = 100 * S.T
    p = Paths(I=I, dist=np.zeros_like(I), growth=np.array([1.0] + [math.exp(0.06)] * 3))
    rule = X.LSMCRule.fit(p, np.inf, 110.0, basis="x2", min_paths=3)
    e = rule.end(p, np.inf, 110.0)
    # stopping rule of their Table 4 (paper's paths 1..8): 4, 6, 7, 8 at t = 1; 3 at t = 3
    np.testing.assert_array_equal(e.exercised, [False, False, True, True, False, True, True, True])
    np.testing.assert_array_equal(e.tau, [3, 3, 3, 1, 3, 1, 1, 1])
    v, _, _ = X.option_value(p, e, 110.0)
    expect = (7 * math.exp(-0.18) + (17 + 34 + 18 + 22) * math.exp(-0.06)) / 8
    assert v == pytest.approx(expect, rel=1e-12)
    assert round(v / 100, 4) == 0.1144
    assert rule.in_sample_value == pytest.approx(v, rel=1e-12)


# ------------------------------------------------------------------ no look-ahead

class PeekingRule:
    """A deliberately wrong rule that exercises when the next close is higher. Used to show
    that the look-ahead check below can fail."""
    name = "peeking"

    def end(self, paths, B, K):
        I = paths.I
        return X._forward(paths, B, K, lambda t, idx: I[t + 1, idx] > I[t, idx])


def changed_after(paths: Paths, t0: int, seed: int) -> Paths:
    g = np.random.default_rng(seed)
    I = paths.I.copy()
    I[t0 + 1:] *= g.uniform(0.6, 1.5, size=I[t0 + 1:].shape)
    sig = None if paths.sigma is None else paths.sigma.copy()
    if sig is not None:
        sig[t0 + 1:] *= g.uniform(0.5, 2.0, size=sig[t0 + 1:].shape)
    dist = paths.dist.copy()
    dist[t0 + 1:] = 0.0
    return Paths(I=I, dist=dist, growth=paths.growth, sigma=sig, cal=paths.cal)


def decisions_agree_up_to(a: Ending, b: Ending, t0: int) -> bool:
    done = a.tau <= t0
    same = (np.array_equal(a.tau[done], b.tau[done])
            and np.array_equal(a.exercised[done], b.exercised[done])
            and np.array_equal(a.knocked_out[done], b.knocked_out[done]))
    return same and bool(np.all(b.tau[~done] > t0))


def test_no_decision_uses_later_prices(garch_sets):
    """Done criterion of T7: changing prices (and volatilities and distributions) after close t
    changes no decision at or before t, for every rule."""
    q, fit, ev = garch_sets
    sub = Paths(I=ev.I[:, :3000], dist=ev.dist[:, :3000], growth=ev.growth,
                sigma=ev.sigma[:, :3000], cal=ev.cal)
    rules = [X.EuropeanRule(), X.LSMCRule.fit(fit, B, K, "x3_sigma"), X.LSMCRule.fit(fit, B, K, "x3"),
             X.LatticeRule(solve_lattice(GARCH.sigma1, K, B, R, CAL, q_sched=q, american=True))]
    for rule in rules:
        base = rule.end(sub, B, K)
        assert base.exercised.any() or isinstance(rule, X.EuropeanRule)
        for k, t0 in enumerate([1, 20, 90, 180, N - 1]):
            moved = rule.end(changed_after(sub, t0, seed=100 + k), B, K)
            assert decisions_agree_up_to(base, moved, t0), (rule.name, t0)
    # the check has power: a rule that looks one close ahead fails it
    peek = PeekingRule()
    base = peek.end(sub, B, K)
    moved = peek.end(changed_after(sub, 90, seed=7), B, K)
    assert not decisions_agree_up_to(base, moved, 90)


def test_first_itm_rule_uses_no_later_prices(garch_sets):
    """Changing prices, volatilities and distributions after close t changes no decision of
    FirstInTheMoneyRule at or before t."""
    _, _, ev = garch_sets
    sub = Paths(I=ev.I[:, :3000], dist=ev.dist[:, :3000], growth=ev.growth,
                sigma=ev.sigma[:, :3000], cal=ev.cal)
    rule = X.FirstInTheMoneyRule()
    base = rule.end(sub, B, K)
    assert base.exercised.any() and np.any(base.exercised & (base.tau < N))
    for k, t0 in enumerate([1, 5, 20, 90, 180, N - 1]):
        moved = rule.end(changed_after(sub, t0, seed=200 + k), B, K)
        assert decisions_agree_up_to(base, moved, t0), t0


# ------------------------------------------------------------------ against the lattice

def test_lsmc_value_matches_lattice_american(const_sets):
    """Done criterion of T7: on constant-volatility paths (quarterly distributions, GLD's
    barrier) the LSMC rule, fitted on 50,000 paths and valued on 100,000 others, is worth the
    lattice's American value within two standard errors."""
    q, fit, ev = const_sets
    rule = X.LSMCRule.fit(fit, B, K, "x3")
    v, se, _ = X.option_value(ev, rule.end(ev, B, K), K)
    lattice = float(solve_lattice(SIGMA, K, B, R, CAL, q_sched=q, american=True).value(0, 100.0))
    assert abs(v - lattice) < 2 * se, (v, lattice, se)


def test_lsmc_close_to_the_exact_rule_and_above_european(const_sets):
    """On the same paths: European <= LSMC <= the lattice's exact rule, and LSMC gives up less
    than 1% of the value. A paired comparison is far more precise than the 2-SE test above."""
    q, fit, ev = const_sets
    rule = X.LSMCRule.fit(fit, B, K, "x3")
    _, _, d_lsmc = X.option_value(ev, rule.end(ev, B, K), K)
    sol = solve_lattice(SIGMA, K, B, R, CAL, q_sched=q, american=True)
    v_lat, _, d_lat = X.option_value(ev, X.LatticeRule(sol).end(ev, B, K), K)
    _, _, d_eu = X.option_value(ev, X.EuropeanRule().end(ev, B, K), K)
    gap, se_gap = paired(d_lsmc, d_lat)
    assert gap < 2 * se_gap                      # no better than the exact rule, within error
    assert -gap < 0.01 * v_lat                   # gives up less than 1% of the value
    prem, se_prem = paired(d_lsmc, d_eu)
    assert prem > 5 * se_prem                    # early exercise is worth something here


def test_in_sample_value_is_biased_up(const_sets):
    q, fit, ev = const_sets
    rule = X.LSMCRule.fit(fit, B, K, "x3")
    v, se, _ = X.option_value(ev, rule.end(ev, B, K), K)
    assert rule.in_sample_value > v


def test_sigma_basis_drops_to_x3_on_constant_volatility(const_sets):
    q, fit, ev = const_sets
    r3 = X.LSMCRule.fit(fit, B, K, "x3")
    rs = X.LSMCRule.fit(fit, B, K, "x3_sigma")
    assert not rs.cols[:, X.SIGMA_COLS["x3_sigma"]].any()
    e3, es = r3.end(ev, B, K), rs.end(ev, B, K)
    np.testing.assert_array_equal(e3.tau, es.tau)
    np.testing.assert_array_equal(e3.exercised, es.exercised)


def test_lsmc_boundary_near_the_lattice_boundary(const_sets):
    """Away from the closes just before an ex-date and the last close, the fitted boundary is
    within 3 index points of the lattice's."""
    q, fit, ev = const_sets
    rule = X.LSMCRule.fit(fit, B, K, "x3")
    sol = solve_lattice(SIGMA, K, B, R, CAL, q_sched=q, american=True)
    grid = np.linspace(0.2 * K, K, 2001)[:-1]
    for t in (200, 230):
        ex = sol.value(t, grid) <= K - grid + 1e-12
        assert abs(rule.boundary(t) - grid[ex].max()) < 3.0, t


# ------------------------------------------------------------------ volatility state

def test_volatility_in_the_basis_pays_on_garch_paths(garch_sets):
    """On GJR-GARCH paths the rule that sees sigma_t is worth more than the one that sees only
    I_t, on the same evaluation paths."""
    q, fit, ev = garch_sets
    _, _, d3 = X.option_value(ev, X.LSMCRule.fit(fit, B, K, "x3").end(ev, B, K), K)
    _, _, ds = X.option_value(ev, X.LSMCRule.fit(fit, B, K, "x3_sigma").end(ev, B, K), K)
    gain, se = paired(ds, d3)
    assert gain > 3 * se, (gain, se)


def test_endings_pass_the_engine(garch_sets):
    q, fit, ev = garch_sets
    sub = Paths(I=ev.I[:, :2000], dist=ev.dist[:, :2000], growth=ev.growth,
                sigma=ev.sigma[:, :2000], cal=ev.cal)
    for rule in (X.EuropeanRule(), X.LSMCRule.fit(fit, B, K, "x3_sigma")):
        e = rule.end(sub, B, K)
        v, _, d = X.option_value(sub, e, K)
        res = run_account(sub, np.zeros_like(sub.I), e, P=3.04, K=K, c=0.005)
        np.testing.assert_allclose(res.W, 3.04 - d, rtol=0, atol=1e-10)
        np.testing.assert_allclose(res.payoff_disc, d, rtol=0, atol=1e-10)


def test_first_itm_endings_pass_the_engine(garch_sets):
    """run_account accepts the rule's endings, unhedged and with a hedge that closes at tau,
    and the unhedged W is P minus the discounted payoff."""
    _, _, ev = garch_sets
    sub = Paths(I=ev.I[:, :2000], dist=ev.dist[:, :2000], growth=ev.growth,
                sigma=ev.sigma[:, :2000], cal=ev.cal)
    e = X.FirstInTheMoneyRule().end(sub, B, K)
    v, _, d = X.option_value(sub, e, K)
    res = run_account(sub, np.zeros_like(sub.I), e, P=3.04, K=K, c=0.005)
    np.testing.assert_allclose(res.W, 3.04 - d, rtol=0, atol=1e-10)
    np.testing.assert_allclose(res.payoff_disc, d, rtol=0, atol=1e-10)
    assert np.all(res.payoff[e.exercised] > 0)
    H = np.where(np.arange(N + 1)[:, None] < e.tau[None, :], -0.2, 0.0)
    hedged = run_account(sub, H, e, P=3.04, K=K, c=0.005)
    np.testing.assert_allclose(hedged.payoff_disc, d, rtol=0, atol=1e-10)
    assert np.all(hedged.C > 0)


# ------------------------------------------------------------------ storage and guards

def test_save_and_load_give_the_same_decisions(garch_sets, tmp_path):
    q, fit, ev = garch_sets
    rule = X.LSMCRule.fit(fit, B, K, "x3_sigma", meta={"fund": "test"})
    path = rule.save(tmp_path / "rule.npz")
    back = X.LSMCRule.load(path)
    assert back.basis == rule.basis and back.meta["fund"] == "test"
    a, b = rule.end(ev, B, K), back.end(ev, B, K)
    np.testing.assert_array_equal(a.tau, b.tau)
    np.testing.assert_array_equal(a.exercised, b.exercised)


def test_guards(garch_sets):
    q, fit, ev = garch_sets
    rule = X.LSMCRule.fit(fit, B, K, "x3_sigma")
    with pytest.raises(ValueError):
        rule.end(ev, 118.0, K)                  # fitted for another barrier
    no_sigma = Paths(I=ev.I, dist=ev.dist, growth=ev.growth)
    with pytest.raises(ValueError):
        rule.end(no_sigma, B, K)                # needs the volatility state
    with pytest.raises(ValueError):
        X.LSMCRule.fit(no_sigma, B, K, "x3_sigma")
    with pytest.raises(ValueError):
        X.LSMCRule.fit(fit, B, K, "laguerre")
    with pytest.raises(ValueError):
        X.LatticeRule(solve_lattice(SIGMA, K, B, R, CAL, american=False))


# ------------------------------------------------------------------ the frozen rule (T13)

def test_frozen_rule_round_trip_and_guards(garch_sets, tmp_path, monkeypatch):
    q, fit, ev = garch_sets
    monkeypatch.setattr(X, "frozen_rule_path", lambda f, quick=None: tmp_path / f"{f}.npz")
    with pytest.raises(FileNotFoundError):
        X.load_frozen_rule("GLD")
    rule = X.LSMCRule.fit(fit, B, K, "x3_sigma", meta={"fund": "GLD"})
    rule.save(tmp_path / "GLD.npz")
    back = X.load_frozen_rule("GLD")
    a, b = rule.end(ev, B, K), back.end(ev, B, K)
    np.testing.assert_array_equal(a.tau, b.tau)
    np.testing.assert_array_equal(a.exercised, b.exercised)
    rule.save(tmp_path / "VTI.npz")             # GLD's rule under VTI's name
    with pytest.raises(ValueError):
        X.load_frozen_rule("VTI")
    wrong = X.LSMCRule.fit(fit, 118.0, K, "x3", meta={"fund": "GLD"})
    wrong.save(tmp_path / "GLD.npz")            # XLK's barrier in GLD's file
    with pytest.raises(ValueError):
        X.load_frozen_rule("GLD")


def test_frozen_rule_path_names():
    assert X.frozen_rule_path("XLK", quick=False).name == "06_exercise_rule_XLK.npz"
    assert X.frozen_rule_path("XLK", quick=True).name == "06_exercise_rule_XLK_quick.npz"
