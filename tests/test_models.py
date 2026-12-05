"""T4: return-model fitting (src/models.py)."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from src import data as D
from src import models as M
from src.config import FUNDS
from src.interfaces import GarchParams

# Fixed seeds for the simulated-data tests (not used for any reported number).
SEED_RECOVERY = 4560401
SEED_COVERAGE = 4560402

TRUE = GarchParams(omega=2e-6, alpha=0.02, asym=0.15, beta=0.88, nu=6.0, sigma1=0.0,
                   fit_start="", fit_end="", mu_fit=4e-4)
TRUE_EST = {"mu": 4e-4, "omega": 2e-6, "alpha": 0.02, "asym": 0.15, "beta": 0.88, "nu": 6.0}


def loop_variance(e, omega, alpha, asym, beta, bc):
    """Plain transcription of the recursion in src/interfaces.py, with the backcast start."""
    s2 = np.empty(len(e))
    s2[0] = omega + (alpha + asym / 2) * bc + beta * bc
    for t in range(1, len(e)):
        s2[t] = omega + (alpha + asym * (e[t - 1] < 0)) * e[t - 1] ** 2 + beta * s2[t - 1]
    nxt = omega + (alpha + asym * (e[-1] < 0)) * e[-1] ** 2 + beta * s2[-1]
    return s2, nxt


@pytest.fixture(scope="module")
def sim():
    return pd.Series(M.simulate_gjr_returns(TRUE, 6000, np.random.default_rng(SEED_RECOVERY)))


@pytest.fixture(scope="module")
def sim_fit(sim):
    return M.fit_gjr(sim)


# ------------------------------------------------------------------ building blocks

def test_fast_recursion_matches_loop():
    rng = np.random.default_rng(1)
    e = rng.standard_normal(500) * 1.2
    bc = M.backcast(e)
    fast, fast_next = M._variance(e, 0.02, 0.03, 0.12, 0.9, bc)
    slow, slow_next = loop_variance(e, 0.02, 0.03, 0.12, 0.9, bc)
    np.testing.assert_allclose(fast, slow, rtol=1e-12)
    assert fast_next == pytest.approx(slow_next, rel=1e-12)


@pytest.mark.parametrize("nu", [2.5, 5.0, 30.0])
def test_standardized_t_has_unit_variance(nu):
    f = lambda z: math.exp(M.std_t_logpdf(np.array([z]), nu)[0])  # noqa: E731
    mass = integrate.quad(f, -np.inf, np.inf)[0]
    var = integrate.quad(lambda z: z * z * f(z), -np.inf, np.inf, limit=200)[0]
    assert mass == pytest.approx(1, abs=1e-8)
    assert var == pytest.approx(1, rel=1e-4 if nu > 3 else 5e-2)
    assert M.std_t_ppf(0.5, nu) == pytest.approx(0)


def test_kupiec_and_christoffersen():
    hits = np.zeros(1000, bool); hits[::100] = True      # exactly 1%, evenly spread
    assert M.kupiec(hits, 0.01)[1] == pytest.approx(1.0)
    assert M.christoffersen(hits)[1] > 0.5
    many = np.zeros(1000, bool); many[:40] = True        # 4%, all in one cluster
    assert M.kupiec(many, 0.01)[1] < 1e-6
    assert M.christoffersen(many)[1] < 1e-6


# ------------------------------------------------------------------ the fit

def test_fit_recovers_known_parameters(sim_fit):
    """Done criterion of T4: every estimate within 3 robust standard errors of the truth."""
    f = sim_fit
    assert f.converged
    for k, v in TRUE_EST.items():
        z = (f.est[k] - v) / f.se_robust[k]
        assert abs(z) < 3, (k, f.est[k], v, f.se_robust[k])


def test_standard_errors_are_calibrated():
    """Across independent simulated samples, 2-SE intervals cover the truth about 95% of the time."""
    rng = np.random.default_rng(SEED_COVERAGE)
    inside, total = 0, 0
    for _ in range(12):
        f = M.fit_gjr(pd.Series(M.simulate_gjr_returns(TRUE, 3000, rng)))
        for k, v in TRUE_EST.items():
            inside += abs(f.est[k] - v) <= 2 * f.se_robust[k]
            total += 1
    assert inside / total >= 0.85


def test_sigma1_is_the_one_step_forecast(sim, sim_fit):
    p = sim_fit.params
    e = (sim.to_numpy() - p.mu_fit) * 100
    _, nxt = loop_variance(e, p.omega * 1e4, p.alpha, p.asym, p.beta, M.backcast(e))
    assert p.sigma1 == pytest.approx(math.sqrt(nxt) / 100, rel=1e-10)
    s, s_next = M.filter_variance(p, sim)
    assert s_next == pytest.approx(p.sigma1, rel=1e-12)
    z = M.standardized_residuals(p, sim)
    assert abs(z.mean()) < 0.05 and z.std() == pytest.approx(1, abs=0.05)


def test_constraints_hold_at_the_estimate(sim_fit):
    e = sim_fit.est
    assert e["omega"] > 0 and e["alpha"] >= 0 and e["beta"] >= 0
    assert e["alpha"] + e["asym"] >= -1e-12
    assert sim_fit.persistence < 1
    assert e["nu"] > 2


def test_symmetric_and_normal_variants(sim):
    g = M.fit_gjr(sim, asym=False)
    assert g.est["asym"] == 0 and math.isnan(g.se["asym"])
    n = M.fit_gjr(sim, dist="normal")
    assert math.isinf(n.est["nu"]) and math.isinf(n.params.nu)
    # the true model is GJR with t errors: both restrictions lose likelihood
    full = M.fit_gjr(sim)
    assert full.loglik > g.loglik and full.loglik > n.loglik


def test_loglik_is_for_decimal_returns(sim, sim_fit):
    """The fit's log-likelihood equals the sum of the one-step densities of the decimal returns."""
    p = sim_fit.params
    s, _ = M.filter_variance(p, sim)
    z = (sim.to_numpy() - p.mu_fit) / s
    direct = float(np.sum(M.std_t_logpdf(z, p.nu) - np.log(s)))
    assert sim_fit.loglik == pytest.approx(direct, rel=1e-9)
    c = M.fit_constant(sim, "t")
    zc = (sim.to_numpy() - c.mu) / c.sigma
    assert c.loglik == pytest.approx(float(np.sum(M.std_t_logpdf(zc, c.nu) - math.log(c.sigma))), rel=1e-9)


def test_constant_fits(sim):
    c = M.fit_constant(sim, "normal")
    assert c.sigma == pytest.approx(sim.std(ddof=0))
    t = M.fit_constant(sim, "t")
    assert 2 < t.nu < 50 and t.loglik > c.loglik


def test_negative_asymmetry_is_allowed():
    p = GarchParams(omega=1e-6, alpha=0.07, asym=-0.04, beta=0.92, nu=5.5, sigma1=0, fit_start="",
                    fit_end="", mu_fit=3e-4)
    r = pd.Series(M.simulate_gjr_returns(p, 6000, np.random.default_rng(7)))
    f = M.fit_gjr(r)
    assert f.est["asym"] < 0
    assert abs(f.est["asym"] - p.asym) < 3 * f.se_robust["asym"]


# ------------------------------------------------------------------ no look-ahead

def test_forecasts_use_only_past_returns(sim):
    fit_r, hold = sim.iloc[:4000], sim.iloc[4000:4300]
    f = M.fit_gjr(fit_r)
    fc = M.forecast_from_fit(f, fit_r, hold)
    changed = hold.copy()
    changed.iloc[150:] *= 3
    fc2 = M.forecast_from_fit(f, fit_r, changed)
    np.testing.assert_array_equal(fc.sd[:151], fc2.sd[:151])   # sd_t uses returns before t
    assert not np.allclose(fc.sd[151:], fc2.sd[151:])


# ------------------------------------------------------------------ real data and the parameter file

@pytest.mark.parametrize("name", FUNDS)
def test_real_data_fits_converge(name):
    r = D.load_fund(name).set_index("date")["total_ret"].dropna()
    f = M.fit_gjr(r)
    assert f.converged and f.persistence < 1
    assert 0.003 < f.params.sigma1 < 0.06          # 5% to 95% a year
    assert f.params.fit_end == "2026-11-19"


def test_load_garch_params_round_trip(monkeypatch, tmp_path, sim_fit):
    from src import config
    row = sim_fit.row()
    row.update({"fund": "VTI", "window": "full"})
    pd.DataFrame([row]).to_csv(tmp_path / "garch_fits.csv", index=False)
    monkeypatch.setitem(config.PATHS, "tables", tmp_path)
    p = M.load_garch_params("VTI", "gjr_t", "full")
    for k in ("omega", "alpha", "asym", "beta", "nu", "sigma1", "mu_fit"):
        assert getattr(p, k) == pytest.approx(getattr(sim_fit.params, k), rel=1e-12)


def test_matches_arch_package(sim):
    """Cross-check against the arch package where it is installed (not in requirements.txt)."""
    arch = pytest.importorskip("arch")
    am = arch.arch_model(sim * 100, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t")
    res = am.fit(disp="off")
    ours = M.fit_gjr(sim)
    assert ours.est["alpha"] == pytest.approx(res.params["alpha[1]"], abs=0.01)
    assert ours.est["asym"] == pytest.approx(res.params["gamma[1]"], abs=0.01)
    assert ours.est["beta"] == pytest.approx(res.params["beta[1]"], abs=0.01)
    assert ours.est["nu"] == pytest.approx(res.params["nu"], rel=0.05)
    # arch reports the likelihood of percent returns; ours is for decimal returns
    assert ours.loglik - len(sim) * math.log(100) == pytest.approx(res.loglikelihood, abs=1.0)
