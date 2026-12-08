"""Step 2: helpers in src/cost_risk.py and the claims scripts/12_cost_risk_sensitivities.py rests on:
P* at another gamma in closed form with its SE, the book's SE from saved moments, the account
rerun at another c, Whalley-Wilmott's dependence on c / gamma, and the retuning search being
07's search."""
import importlib.util
import math

import numpy as np
import pytest
from scipy.special import ndtr

from src import policies as Pol
from src.config import CFG, ROOT
from src.cost_risk import (Scenario, TrainScorer, at_grid_end, build_policy, c_breakeven,
                           gamma_breakeven, gamma_breakeven_from_moments, paired_dL, policy_key,
                           pstar_at_gamma, pstar_at_gamma_from_moments, search_family, ww_width_factor)
from src.engine import influence_L, run_account, summarize
from src.hedge_choice import HedgeSpec
from src.interfaces import Ending, GarchParams, Paths
from src.sensitivities import paired_diff

C0 = float(CFG["contract"]["c"])
G0 = float(CFG["contract"]["gamma"])
CR = CFG["cost_risk"]
HC = CFG["hedge"]
GRIDS = {k: HC[k] for k in ("fixed_band_w", "whalley_wilmott_k", "scaled_k", "scaled_w", "scaled_rounds")}
PARAMS = GarchParams(omega=2e-6, alpha=0.02, asym=0.15, beta=0.88, nu=7.0, sigma1=0.015,
                     fit_start="", fit_end="", mu_fit=0.0)
P_PREM, K = 3.20, 85.0


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BSPutTarget:
    """European put delta and gamma at r = 0 (as tests/test_policies.py)."""

    def __init__(self, N, K=85.0, base_sigma=0.015):
        self.N, self.K, self.base_sigma = N, K, base_sigma

    def _d1(self, t, I, sigma):
        s = self.base_sigma if sigma is None else np.asarray(sigma, float)
        sd = s * np.sqrt(max(self.N - t, 1))
        return (np.log(I / self.K) + 0.5 * sd * sd) / sd, sd

    def opt_delta(self, t, I, sigma=None):
        d1, _ = self._d1(t, I, sigma)
        return ndtr(d1) - 1.0

    def opt_gamma(self, t, I, sigma=None):
        d1, sd = self._d1(t, I, sigma)
        return np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (I * sd)


@pytest.fixture(scope="module")
def small():
    """400 paths of 40 closes at 2.5% a day, ending at N (exercised if in the money)."""
    n, N, s = 400, 40, 0.025
    g = np.random.default_rng(7)
    I = np.empty((N + 1, n))
    I[0] = 100.0
    for t in range(1, N + 1):
        I[t] = I[t - 1] * (1 + s * g.standard_normal(n))
    paths = Paths(I=I, dist=np.zeros_like(I), growth=np.ones(N + 1), sigma=np.full_like(I, s))
    tau = np.full(n, N)
    ending = Ending(tau=tau, knocked_out=np.zeros(n, bool), exercised=I[N] < K)
    return paths, ending, BSPutTarget(N, base_sigma=s)


def skewed_W(n=20000, seed=3):
    g = np.random.default_rng(seed)
    return 1.0 - np.exp(0.8 * g.standard_normal(n)) + 0.3 * g.standard_normal(n)


# ------------------------------------------------------------------ gamma in closed form

@pytest.mark.parametrize("gamma", [0.05, 0.1, 0.2, 0.4, 1.0])
def test_pstar_at_gamma_matches_summarize(small, gamma):
    paths, ending, tgt = small
    H = Pol.FixedBand(0.05).positions(paths, ending, tgt)
    res = run_account(paths, H, ending, P_PREM, K, C0)
    s = summarize(res, P_PREM, gamma)
    p, se = pstar_at_gamma(res.W, P_PREM, gamma)
    assert p == pytest.approx(s["Pstar"], abs=1e-12) and se == pytest.approx(s["se_Pstar"], abs=1e-12)


@pytest.mark.parametrize("gamma", [0.1, 0.2, 0.4, 0.73])
def test_book_se_from_saved_moments_is_exact(gamma):
    """09 saves mean, SD and their SEs and the SE of L at gamma0; the SE at any gamma follows."""
    W = skewed_W()
    n = len(W)
    d = W - W.mean()
    var = np.var(W, ddof=1)
    sd = math.sqrt(var)
    se = lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x)))  # noqa: E731
    saved = dict(E_W=float(W.mean()), SD_W=sd, se_E_W=se(W), se_SD_W=se((d * d - var) / (2 * sd)),
                 se_L0=se(influence_L(W, G0)), gamma0=G0, n=n)
    p, s = pstar_at_gamma_from_moments(12.67, gamma=gamma, **saved)
    p_ref, s_ref = pstar_at_gamma(W, 12.67, gamma)
    assert p == pytest.approx(p_ref, abs=1e-10)
    assert s == pytest.approx(s_ref, rel=1e-8)


def test_gamma_breakeven_point_and_se():
    W = skewed_W() + 2.0                       # mean above zero, so gamma* > 0
    g, se = gamma_breakeven(W)
    assert pstar_at_gamma(W, 3.0, g)[0] == pytest.approx(3.0, abs=1e-12)
    n = len(W)
    d = W - W.mean()
    var = np.var(W, ddof=1)
    sd = math.sqrt(var)
    sef = lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x)))  # noqa: E731
    g2, se2 = gamma_breakeven_from_moments(float(W.mean()), sd, sef(W), sef((d * d - var) / (2 * sd)),
                                           sef(influence_L(W, G0)), G0, n)
    assert g2 == pytest.approx(g, rel=1e-12) and se2 == pytest.approx(se, rel=1e-8)
    gen = np.random.default_rng(11)
    boot = [gamma_breakeven(W[gen.integers(0, n, n)])[0] for _ in range(300)]
    assert np.std(boot, ddof=1) == pytest.approx(se, rel=0.2)


def test_paired_dL_same_gamma_is_paired_diff():
    a, b = skewed_W(seed=1), skewed_W(seed=1) + 0.1 * skewed_W(seed=2)
    assert paired_dL(a, G0, b, G0) == pytest.approx(paired_diff(a, b, G0), abs=1e-14)


def test_paired_dL_across_gammas_on_one_W():
    W = skewed_W()
    d, se = paired_dL(W, 0.4, W, 0.2)
    v = np.var(W, ddof=1)
    dev = (W - W.mean()) ** 2
    assert d == pytest.approx(0.5 * (0.4 - 0.2) * v, rel=1e-12)
    assert se == pytest.approx(0.5 * 0.2 * np.std(dev, ddof=1) / math.sqrt(len(W)), rel=1e-10)


# ------------------------------------------------------------------ c: the account rerun

def test_fixed_hedge_rerun_at_base_c_reproduces_base(small):
    paths, ending, tgt = small
    spec = HedgeSpec("scaled_target", "current", k=1.1, w=0.04)
    H = spec.policy(PARAMS).positions(paths, ending, tgt)
    base = run_account(paths, H, ending, P_PREM, K, C0)
    score = TrainScorer(paths, ending, tgt, PARAMS, P_PREM, K, [C0, 0.001, 0.0025, 0.01])
    assert np.array_equal(score.w_of(spec, C0, C0, G0), base.W)
    for c in (0.001, 0.0025, 0.01):
        Wc = run_account(paths, H, ending, P_PREM, K, c).W
        assert np.allclose(Wc, base.W - (c / C0 - 1.0) * base.C_disc, atol=1e-12, rtol=0)
        assert np.allclose(score.w_of(spec, c, C0, G0), Wc, atol=1e-12, rtol=0)
    assert score.n_positions == 1          # one set of positions served every c


@pytest.mark.parametrize("P", [0.8, 3.2])
def test_c_breakeven_gives_L_zero_on_rerun(small, P):
    paths, ending, tgt = small
    H = Pol.FixedBand(0.02).positions(paths, ending, tgt)
    base = run_account(paths, H, ending, P, K, C0)
    c, se = c_breakeven(base.W, base.C_disc, C0, G0)
    assert np.isfinite(c) and se > 0
    if c > 0:
        L = summarize(run_account(paths, H, ending, P, K, c), P, G0)["L"]
        assert L == pytest.approx(0.0, abs=1e-10)
    L0 = summarize(base, P, G0)["L"]
    assert (c > C0) == (L0 < 0)                 # enough at base means the break-even cost is higher


def test_build_policy_passes_c_and_gamma():
    ww = build_policy(HedgeSpec("whalley_wilmott", "garch_avg", k=0.7), PARAMS, 0.01, 0.4)
    assert isinstance(ww, Pol.WhalleyWilmottBand) and (ww.k, ww.c, ww.gamma) == (0.7, 0.01, 0.4)
    assert isinstance(ww.vol, Pol.GarchAverageVol)
    le = build_policy(HedgeSpec("leland", "current"), PARAMS, 0.0025, 0.4)
    assert isinstance(le, Pol.Leland) and le.c == 0.0025
    st = build_policy(HedgeSpec("scaled_target", "current", k=1.1, w=0.08), PARAMS, 0.01, 0.4)
    assert isinstance(st, Pol.ScaledTarget) and (st.k, st.w) == (1.1, 0.08)
    base = HedgeSpec("whalley_wilmott", "current", k=1.0)
    a, b = build_policy(base, PARAMS, C0, G0), base.policy(PARAMS)
    assert (a.k, a.c, a.gamma) == (b.k, b.c, b.gamma)   # at base, 07's policy object


def test_policy_key_ignores_c_and_gamma_only_where_the_rule_does():
    st = HedgeSpec("scaled_target", "current", k=1.1, w=0.08)
    ww = HedgeSpec("whalley_wilmott", "current", k=1.0)
    assert policy_key(st, 0.01, 0.4) == policy_key(st, C0, G0)
    assert policy_key(ww, 0.01, 0.4) != policy_key(ww, C0, G0)
    assert policy_key(ww, 0.0025, 0.2) == policy_key(ww, 0.0025, 0.2)


def test_whalley_wilmott_depends_on_c_over_gamma_only(small):
    paths, ending, tgt = small
    k = 1.0
    for c, g in ((0.01, 0.2), (0.0025, 0.2), (0.005, 0.4), (0.005, 0.1)):
        a = Pol.WhalleyWilmottBand(k, c=c, gamma=g).positions(paths, ending, tgt)
        b = Pol.WhalleyWilmottBand(k * ww_width_factor(c, g, C0, G0), c=C0, gamma=G0).positions(
            paths, ending, tgt)
        assert np.allclose(a, b, atol=1e-12, rtol=0)
    assert ww_width_factor(0.01, 0.2, 0.005, 0.2) == pytest.approx(2 ** (1 / 3))


# ------------------------------------------------------------------ the search is 07's

def test_search_family_matches_07s_tune(small):
    """At base c and gamma, search_family returns, for each family and volatility input, the
    lowest-L candidate 07's tune() visits on the same paths."""
    mod = load_script("hedge_selection", "07_hedge_selection.py")
    paths, ending, tgt = small
    terms = {"P": P_PREM, "K": K, "c": C0, "gamma": G0}
    s07 = mod.Scorer(paths, ending, tgt, terms, PARAMS)
    mod.tune(s07)
    mine = TrainScorer(paths, ending, tgt, PARAMS, P_PREM, K, [C0])
    base = Scenario("base", C0, G0)
    for fam in ("fixed_band", "whalley_wilmott", "scaled_target"):
        for v in HC["vol_inputs"]:
            visited = [it for it in s07.out.values() if it["spec"].family == fam and it["spec"].vol_input == v]
            best07 = min(visited, key=lambda it: it["summary"]["L"])["spec"]
            got = search_family(mine, fam, v, base, GRIDS)
            assert got.key == best07.key, (fam, v)
            assert mine.L(got, base) == pytest.approx(s07.L(best07), abs=1e-13)


def test_retuned_view_moves_with_c(small):
    """Under a much higher cost the retuned fixed band is no narrower than at base."""
    paths, ending, tgt = small
    score = TrainScorer(paths, ending, tgt, PARAMS, P_PREM, K, [C0, 0.05])
    w0 = search_family(score, "fixed_band", "current", Scenario("base", C0, G0), GRIDS).w
    w1 = search_family(score, "fixed_band", "current", Scenario("hi", 0.05, G0), GRIDS).w
    assert w1 >= w0


def test_at_grid_end():
    assert at_grid_end(HedgeSpec("scaled_target", "current", k=max(HC["scaled_k"]), w=0.0), GRIDS) == [
        f"k={max(HC['scaled_k']):g}"]
    assert at_grid_end(HedgeSpec("scaled_target", "current", k=1.1, w=0.08), GRIDS) == []
    assert at_grid_end(HedgeSpec("whalley_wilmott", "current", k=min(HC["whalley_wilmott_k"])), GRIDS)


# ------------------------------------------------------------------ the script's settings

def test_config_grid_brackets_the_handout_values():
    assert float(CR["c_vlow"]) < float(CR["c_low"]) < C0 < float(CR["c_high"])
    assert float(CR["gamma_low"]) < G0 < float(CR["gamma_high"])


def test_script_scenarios_and_printable_labels():
    mod = load_script("cost_risk", "12_cost_risk_sensitivities.py")
    names = [s.name for s in mod.SCEN]
    assert names == ["base", "c_vlow", "c_low", "c_high", "gamma_low", "gamma_high"]
    for s in mod.SCEN:
        assert "," not in mod.label(s)
        assert (s.c == C0) or (s.gamma == G0)       # one input changes at a time
