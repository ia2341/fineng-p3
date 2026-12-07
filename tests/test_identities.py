"""T11: identities that tie the simulator (T5), the lattice (T2), the exercise rules (T7), the
policies (T6) and the account engine (T1) together at constant volatility (AGENTS.md,
"Objective, and identities to test against").

The contract is VTI's (K, B, r, P, c and gamma from config.toml) at 1.2% a day with normal
innovations, under two distribution schedules: zero, and a synthetic one with four ex-dates at
0.4% of the level each (about quarterly). The synthetic schedule checks that the simulator,
the lattice and the engine treat distributions the same way, without depending on T10.

Path counts: 60,000 per schedule. At that size the Monte Carlo SE of the option value is about
0.014 and the checks below that should fail (distributions left out, wrong drift, a lattice
without the distributions) miss by 5 to 15 SE.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.config import fund, rng
from src.engine import run_account, summarize
from src.exercise import EuropeanRule, LatticeRule, option_value
from src.interfaces import Paths
from src.lattice import build_target, solve_lattice
from src.policies import DailyDelta, FixedBand, Unhedged
from src.simulate import simulate_paths_with_info
from src.trading_calendar import contract_calendar

CAL = contract_calendar()
N = CAL.N
TERMS = fund("VTI")
K, B, P = float(TERMS["K"]), float(TERMS["B"]), float(TERMS["P"])
R, C, GAMMA = float(TERMS["r"]), float(TERMS["c"]), float(TERMS["gamma"])
SIGMA = 0.012
N_PATHS = 60_000
EX_DATES = (20, 83, 146, 209)
Q_LEVEL = 0.004
Z_GAINS = 4.0      # mean discounted gains: |z| <= 4
Z_VALUE = 3.0      # lattice against Monte Carlo: |z| <= 3
TOL = 1e-10        # exact identities, in USD


def schedule(name: str) -> np.ndarray:
    q = np.zeros(N + 1)
    if name == "four":
        q[list(EX_DATES)] = Q_LEVEL
    return q


class ConstantHedge:
    """A fixed short position h while the option is alive, 0 from tau on."""

    def __init__(self, h: float):
        self.h = h
        self.name = f"constant({h:g})"

    def positions(self, paths, ending, target):
        alive = np.arange(paths.N + 1)[:, None] < ending.tau[None, :]
        return np.where(alive, self.h, 0.0)


def handout_pieces(paths: Paths, H: np.ndarray, ending) -> dict:
    """Per-path discounted payoff, costs and hedging gains written from the handout with
    exp(-r u_t) (not from the engine's cash index), for the E[W] identity."""
    disc = np.exp(-R * CAL.u)[:, None]
    cols = np.arange(paths.n)
    I, dist = paths.I, paths.dist
    pay = np.where(ending.exercised, np.maximum(K - I[ending.tau, cols], 0.0), 0.0)
    dH = np.diff(H, axis=0, prepend=0.0)                     # H_{-1} = 0
    costs = (C * I * np.abs(dH) * disc).sum(axis=0)
    gains = (H[:-1] * ((I[1:] + dist[1:]) * disc[1:] - I[:-1] * disc[:-1])).sum(axis=0)
    return {"payoff_disc": pay * disc[ending.tau, 0], "C_disc": costs, "gains_disc": gains}


@pytest.fixture(scope="module", params=["zero", "four"])
def case(request):
    name = request.param
    q = schedule(name)
    paths, info = simulate_paths_with_info(N_PATHS, CAL, R, q, SIGMA,
                                           rng("test", None, extra=1101 if name == "zero" else 1102))
    am = solve_lattice(SIGMA, K, B, R, CAL, q, american=True)
    eu = solve_lattice(SIGMA, K, B, R, CAL, q, american=False)
    target = build_target(K, B, R, CAL, [SIGMA], q_sched=q, american=True, base_sigma=SIGMA)
    endings = {"lattice": LatticeRule(am).end(paths, B, K), "european": EuropeanRule().end(paths, B, K)}
    out = SimpleNamespace(name=name, q=q, info=info, am=am, eu=eu, endings=endings, runs={},
                          pieces={}, values={})
    end = endings["lattice"]
    for pol in (Unhedged(), DailyDelta(), FixedBand(0.05), ConstantHedge(-0.1)):
        H = pol.positions(paths, end, target)
        res = run_account(paths, H, end, P, K, C)
        out.runs[pol.name] = res
        out.pieces[pol.name] = handout_pieces(paths, H, end)
        if pol.name == "daily_delta":
            # the same hedge, scored by an account that leaves out the distributions, and by
            # one that earns no interest: the gains check must catch both
            no_dist = Paths(I=paths.I, dist=np.zeros_like(paths.dist), growth=paths.growth)
            out.res_no_dist = run_account(no_dist, H, end, P, K, C)
            no_rate = Paths(I=paths.I, dist=paths.dist, growth=np.ones_like(paths.growth))
            out.res_no_rate = run_account(no_rate, H, end, P, K, C)
        del H
    out.runs["unhedged_european"] = run_account(paths, np.zeros_like(paths.I), endings["european"],
                                                P, K, C)
    for rule, ending in endings.items():
        out.values[rule] = option_value(paths, ending, K)
    out.lattice_no_q = float(solve_lattice(SIGMA, K, B, R, CAL, None, american=False).value(0, 100.0))
    return out


HEDGED = ["daily_delta", "fixed_band(w=0.05)", "constant(-0.1)"]


def test_no_bad_draws(case):
    assert case.info.n_nonpositive_level == 0 and case.info.n_bad == 0


# ------------------------------------------------------------------ discounted hedging gains

@pytest.mark.parametrize("policy", HEDGED)
def test_mean_discounted_gains_zero(case, policy):
    """Under the drift condition the discounted gains of any position fixed at close t-1 have
    mean zero. Equivalently, E[W] = P - E[payoff_disc] - E[C_disc] within Monte Carlo error."""
    res = case.runs[policy]
    s = summarize(res, P, GAMMA)
    assert s["se_E_gains_disc"] > 0
    assert abs(s["E_gains_disc"]) <= Z_GAINS * s["se_E_gains_disc"], (case.name, policy, s["E_gains_disc"],
                                                                      s["se_E_gains_disc"])
    gap = res.W.mean() - (P - res.payoff_disc.mean() - res.C_disc.mean())
    assert abs(gap) <= Z_GAINS * s["se_E_gains_disc"]


def test_gains_check_catches_a_wrong_drift_or_missing_distributions(case):
    s = summarize(case.res_no_rate, P, GAMMA)
    assert abs(s["E_gains_disc"]) > 5 * s["se_E_gains_disc"]      # interest left out
    s = summarize(case.res_no_dist, P, GAMMA)
    if case.name == "four":                                       # a short hedge must pay them
        assert s["E_gains_disc"] > 5 * s["se_E_gains_disc"]
    else:
        assert np.array_equal(case.res_no_dist.W, case.runs["daily_delta"].W)


def test_unhedged_gains_exactly_zero(case):
    assert np.all(case.runs["unhedged"].gains_disc == 0.0)


# ------------------------------------------------------------------ E[W] identity

@pytest.mark.parametrize("policy", ["unhedged"] + HEDGED)
def test_E_W_identity(case, policy):
    """mean W = P - mean payoff_disc - mean C_disc + mean gains_disc to 1e-10, with the pieces
    from the engine and, path by path, with the pieces written from the handout."""
    res = case.runs[policy]
    gap = res.W.mean() - (P - res.payoff_disc.mean() - res.C_disc.mean() + res.gains_disc.mean())
    assert abs(gap) <= TOL
    hp = case.pieces[policy]
    for k in ("payoff_disc", "C_disc", "gains_disc"):
        np.testing.assert_allclose(getattr(res, k), hp[k], rtol=1e-12, atol=1e-12, err_msg=k)
    per_path = res.W - (P - hp["payoff_disc"] - hp["C_disc"] + hp["gains_disc"])
    assert np.max(np.abs(per_path)) <= TOL


# ------------------------------------------------------------------ L = P* - P

@pytest.mark.parametrize("policy", ["unhedged"] + HEDGED)
def test_L_equals_Pstar_minus_P(case, policy):
    W = case.runs[policy].W
    L = -W.mean() + 0.5 * GAMMA * np.var(W, ddof=1)
    X = W - P
    Pstar = -X.mean() + 0.5 * GAMMA * np.var(X, ddof=1)
    assert abs(Pstar - P - L) <= TOL
    s = summarize(case.runs[policy], P, GAMMA)
    assert abs(s["L"] - L) <= TOL and abs(s["Pstar"] - Pstar) <= TOL
    split = s["Pstar_payoff"] + s["Pstar_costs"] - s["E_gains_disc"] + s["Pstar_risk"]
    assert abs(s["Pstar"] - split) <= TOL


# ------------------------------------------------------------------ unhedged book

@pytest.mark.parametrize("which", ["unhedged", "unhedged_european"])
def test_unhedged_identities(case, which):
    """H = 0: C = 0 and W = P - exp(-r u_tau) (K - I_tau)^+ on every path, under either rule."""
    res = case.runs[which]
    assert np.all(res.C == 0.0) and np.all(res.C_disc == 0.0)
    rule = "lattice" if which == "unhedged" else "european"
    _, _, disc_pay = case.values[rule]
    np.testing.assert_allclose(res.payoff_disc, disc_pay, rtol=1e-13, atol=1e-13)
    assert np.max(np.abs(res.W - (P - disc_pay))) <= TOL


# ------------------------------------------------------------------ lattice against Monte Carlo

def test_american_value_lattice_vs_monte_carlo(case):
    v, se, _ = case.values["lattice"]
    lat = float(case.am.value(0, 100.0))
    assert abs(v - lat) <= Z_VALUE * se, (case.name, v, lat, se)


def test_european_value_lattice_vs_monte_carlo(case):
    v, se, _ = case.values["european"]
    lat = float(case.eu.value(0, 100.0))
    assert abs(v - lat) <= Z_VALUE * se, (case.name, v, lat, se)
    if case.name == "four":
        # the check has power: a lattice without the distributions misses by many SE
        assert abs(v - case.lattice_no_q) > 5 * se, (v, case.lattice_no_q, se)


def test_early_exercise_premium_lattice_vs_monte_carlo(case):
    """The lattice rule's value minus European exercise, paired on the same paths, against the
    lattice's American minus European value."""
    d = case.values["lattice"][2] - case.values["european"][2]
    mc, se = d.mean(), d.std(ddof=1) / math.sqrt(len(d))
    lat = float(case.am.value(0, 100.0) - case.eu.value(0, 100.0))
    assert abs(mc - lat) <= Z_VALUE * se, (case.name, mc, lat, se)
    assert mc > Z_VALUE * se                                       # early exercise is worth something


# ------------------------------------------------------------------ step forms

def test_lattice_and_simulator_step_forms_agree():
    """The lattice steps the level lognormally; T5 steps the gross return 1 + sigma z. Both have
    the same conditional mean. On the same normal draws the two give European knock-out values
    within a small fraction of the Monte Carlo SE above, so the lattice checks measure T5's
    simulator and not the step form."""
    q = schedule("four")
    g = np.exp(R * CAL.dt) - q                     # expected price growth into close t
    growth = np.exp(R * CAL.dt)
    n = 100_000
    gen = rng("test", None, extra=1103)
    I_sim = np.full(n, 100.0)
    I_log = np.full(n, 100.0)
    alive_sim = np.ones(n, dtype=bool)
    alive_log = np.ones(n, dtype=bool)
    for t in range(1, N + 1):
        z = gen.standard_normal(n)
        I_sim = I_sim * (growth[t] * (1.0 + SIGMA * z) - q[t])
        I_log = I_log * g[t] * np.exp(-0.5 * SIGMA ** 2 + SIGMA * z)
        alive_sim &= I_sim < B
        alive_log &= I_log < B
    disc = math.exp(-R * CAL.u[-1])
    pay_sim = disc * np.where(alive_sim, np.maximum(K - I_sim, 0.0), 0.0)
    pay_log = disc * np.where(alive_log, np.maximum(K - I_log, 0.0), 0.0)
    d = pay_sim - pay_log
    se = d.std(ddof=1) / math.sqrt(n)
    assert se < 0.001                                              # the gap is measured precisely
    assert abs(d.mean()) < 0.005, (d.mean(), se)                   # about a third of the value SE
