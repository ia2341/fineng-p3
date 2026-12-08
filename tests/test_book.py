"""src/book.py: joint paths for the book of three (T16, first stage).

Per-fund drift condition on joint paths, standardized t marginals under the copula, the law of
each fund's paths against T5's single-fund simulator, the simulated correlation against the
target, whole residual rows under the bootstrap (also after bad draws), reproducibility, the
correlation estimators, and the information cutoff."""
import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from src import book as BK
from src.config import CFG, CUTOFF, FUNDS, PATHS, rng
from src.interfaces import GarchParams, Paths
from src.simulate import simulate_paths

Z_TOL = 5.0          # standard errors, for checks repeated over every close
Z_TOL_ONE = 4.0      # for single checks
N_JOINT = 20000


def _gross_ratio(p: Paths) -> np.ndarray:
    """(I_t + dist_t) / (growth_t I_{t-1}) for t = 1..N, shape (N, n)."""
    return (p.I[1:] + p.dist[1:]) / (p.growth[1:, None] * p.I[:-1])


def _innovations(p: Paths) -> np.ndarray:
    """z_t recovered from a path: (gross ratio - 1) / sigma_{t-1}, shape (N, n)."""
    return (_gross_ratio(p) - 1.0) / p.sigma[:-1]


@pytest.fixture(scope="module")
def inputs():
    return BK.forward_inputs()


@pytest.fixture(scope="module")
def copula_paths(inputs):
    cal, r, q, params = inputs
    return BK.simulate_book_paths(N_JOINT, cal, r, q, params, rng("book"), "gauss_copula_t")


@pytest.fixture(scope="module")
def bootstrap_paths(inputs):
    cal, r, q, params = inputs
    return BK.simulate_book_paths(N_JOINT, cal, r, q, params, rng("book"), "common_date_bootstrap")


# --------------------------------------------------------------------------------------
# residuals, cutoff, correlation
# --------------------------------------------------------------------------------------

def test_joint_residuals_respect_cutoff_and_common_dates():
    jr = BK.joint_residuals()
    assert jr.funds == tuple(FUNDS) and jr.z.shape == (jr.m, len(FUNDS))
    assert np.all(np.diff(jr.dates) > np.timedelta64(0, "D"))
    # GLD's first return (its first close is 18 Nov 2004) to the cutoff
    assert jr.first_date == "2004-11-19" and jr.last_date == str(CUTOFF)
    assert jr.dates.max() <= np.datetime64(CUTOFF, "D")
    for f, p in jr.params.items():
        assert pd.Timestamp(p.fit_end).date() <= CUTOFF
    # The raw price files run past the cutoff; none of those days may appear.
    raw = pd.read_csv(PATHS["raw"] / CFG["data"]["raw"]["VTI_prices"]["file"])
    later = pd.to_datetime(raw["Date"]) > pd.Timestamp(CUTOFF)
    assert later.any(), "test needs raw data after the cutoff"
    # Units: decimal returns with decimal parameters give unit-variance residuals.
    assert np.all(np.abs(jr.z.mean(axis=0)) < 0.1)
    assert np.all(np.abs(jr.z.var(axis=0) - 1) < 0.1)
    assert all(abs(s["var"] - 1) < 0.1 for s in jr.spans.values())
    assert jr.spans["XLK"]["first_date"] < "2000-01-01" < jr.first_date


def test_window_slices():
    jr = BK.joint_residuals()
    rec = jr.window("recent", recent_years=5)
    assert rec.first_date == "2021-11-22" and rec.last_date == str(CUTOFF)
    assert jr.window("full").m == jr.m
    with pytest.raises(ValueError):
        jr.window("ten_years")


@pytest.mark.parametrize("estimator", BK.ESTIMATORS)
@pytest.mark.parametrize("window", BK.WINDOWS)
def test_correlation_matrices_positive_definite(estimator, window):
    z = BK.joint_residuals().window(window).z
    R = BK.copula_corr(z, estimator)
    L = BK.check_corr(R)
    np.testing.assert_allclose(L @ L.T, R, atol=1e-12)
    assert np.linalg.eigvalsh(R).min() > 0.05
    # The VTI-XLK pair is strongly correlated whatever the estimator.
    assert 0.8 < R[0, 2] < 0.95


def test_check_corr_rejects_bad_matrices():
    with pytest.raises(ValueError):
        BK.check_corr(np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]))
    with pytest.raises(ValueError):
        BK.check_corr(np.array([[1.0, 0.2], [0.3, 1.0]]))


def test_estimators_recover_a_known_gaussian_copula():
    R = np.array([[1.0, 0.3, 0.85], [0.3, 1.0, -0.2], [0.85, -0.2, 1.0]])
    model = BK.gauss_copula_model(R)
    z = BK.draw_innovations(model, 40000, np.random.default_rng(11), nu=(4.0, 6.0, np.inf))
    se = (1 - R ** 2) / np.sqrt(len(z))
    for est in ("normal_scores", "spearman", "kendall"):
        Rh = BK.copula_corr(z, est)
        off = ~np.eye(3, dtype=bool)
        assert np.all(np.abs(Rh - R)[off] < Z_TOL_ONE * 1.2 * se[off] + 1e-3), (est, Rh)


def test_coexceedance_against_gaussian_copula():
    """Under a simulated Gaussian copula the empirical co-exceedance matches Phi_2."""
    R = np.array([[1.0, 0.6], [0.6, 1.0]])
    model = BK.gauss_copula_model(R, funds=("a", "b"))
    z = BK.draw_innovations(model, 200000, np.random.default_rng(5), nu=(np.inf, np.inf))
    for tail in BK.TAILS:
        for p in (0.01, 0.05):
            emp = BK.coexceedance(z, p, tail)[0, 1]
            mod = BK.gauss_copula_coexceedance(0.6, p, tail)
            assert abs(emp - mod) < Z_TOL_ONE * np.sqrt(mod * (1 - mod) / len(z)) + 1e-5, (tail, p)
    np.testing.assert_allclose(np.diag(BK.coexceedance(z, 0.05)), 0.05, atol=1e-4)


def test_gauss_copula_loglik_matches_scipy():
    R = np.array([[1.0, 0.4, 0.8], [0.4, 1.0, 0.1], [0.8, 0.1, 1.0]])
    x = np.random.default_rng(3).standard_normal((50, 3))
    direct = stats.multivariate_normal(np.zeros(3), R).logpdf(x) - stats.norm.logpdf(x).sum(axis=1)
    np.testing.assert_allclose(BK.gauss_copula_loglik(x, R), direct, rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------------------
# the normal-to-t transform
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("nu", [2.5, 5.4615, 7.23, 7.94, 60.0])
def test_normal_to_std_t_matches_exact(nu):
    x = np.concatenate([np.random.default_rng(1).standard_normal(100000) * 3,
                        np.linspace(-9.5, 9.5, 20001), [0.0, 7.999999, 8.0, -8.0, 12.0]])
    a, b = BK.normal_to_std_t(x, nu), BK.normal_to_std_t_exact(x, nu)
    assert np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-3)) < 2e-9
    assert np.all(np.diff(BK.normal_to_std_t(np.sort(x), nu)) >= 0)
    np.testing.assert_allclose(BK.std_t_to_normal_exact(b, nu), x, rtol=1e-8, atol=1e-8)
    # unit-variance t quantile: G^{-1}(p) = t_nu^{-1}(p) sqrt((nu - 2) / nu)
    p = np.array([1e-6, 0.01, 0.3, 0.99])
    np.testing.assert_allclose(BK.normal_to_std_t_exact(special.ndtri(p), nu),
                               stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu), rtol=1e-9)
    np.testing.assert_array_equal(BK.normal_to_std_t(x, np.inf), x)


# --------------------------------------------------------------------------------------
# joint paths
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["copula", "bootstrap"])
def test_drift_condition_per_fund(which, copula_paths, bootstrap_paths, inputs):
    paths, info = copula_paths if which == "copula" else bootstrap_paths
    cal, r, q, params = inputs
    assert set(paths) == set(FUNDS)
    for f, p in paths.items():
        p.validate()
        assert p.cal is cal and p.I.shape == (cal.N + 1, N_JOINT)
        np.testing.assert_allclose(p.growth[1:], np.exp(r * np.diff(cal.u)), rtol=1e-15)
        np.testing.assert_allclose(p.dist[1:], q[f][1:, None] * p.I[:-1], rtol=1e-13)
        assert np.all(p.sigma[0] == params[f].sigma1)
        ratio = _gross_ratio(p)
        zscore = (ratio.mean(axis=1) - 1.0) / (ratio.std(axis=1, ddof=1) / np.sqrt(N_JOINT))
        assert np.all(np.abs(zscore) < Z_TOL), (f, int(np.argmax(np.abs(zscore))) + 1, zscore.max())
        z = _innovations(p)
        assert abs(z.mean()) < Z_TOL * z.std() / np.sqrt(z.size)
    assert info.n_draws == cal.N * N_JOINT
    assert info.n_redrawn_vectors < 1e-4 * info.n_draws
    assert info.n_bad["GLD"] == 0


def test_garch_recursion_on_joint_paths(copula_paths, inputs):
    paths, _ = copula_paths
    params = inputs[3]
    for f, p in paths.items():
        e = _gross_ratio(p)[:, :50] - 1.0
        s2 = p.sigma[:-1, :50] ** 2
        g = params[f]
        expect = g.omega + (g.alpha + g.asym * (e < 0)) * e * e + g.beta * s2
        np.testing.assert_allclose(p.sigma[1:, :50], np.sqrt(expect), rtol=1e-9)


def test_copula_marginals_are_standardized_t(copula_paths, inputs):
    """KS test of the innovations at 20 closes (400,000 draws per fund) against t(nu_f)."""
    paths, info = copula_paths
    params = inputs[3]
    closes = np.arange(5, 251, 12)[:20]
    for f, p in paths.items():
        nu = params[f].nu
        z = _innovations(p)[closes - 1].ravel()
        res = stats.kstest(z / np.sqrt((nu - 2) / nu), stats.t(nu).cdf)
        assert res.pvalue > 1e-3, (f, res)
        # a normal marginal with the same variance is rejected: the test has power
        assert stats.kstest(z, stats.norm.cdf).pvalue < 1e-6


def test_copula_innovation_correlation_matches_target(copula_paths, inputs):
    paths, _ = copula_paths
    params = inputs[3]
    target = BK.fit_joint_model("gauss_copula_t").corr
    closes = np.arange(1, 252, 5)
    x = np.column_stack([BK.std_t_to_normal_exact(_innovations(paths[f])[closes - 1].ravel(),
                                                  params[f].nu) for f in FUNDS])
    R = np.corrcoef(x, rowvar=False)
    se = (1 - target ** 2) / np.sqrt(len(x))
    off = ~np.eye(3, dtype=bool)
    assert np.all(np.abs(R - target)[off] < Z_TOL_ONE * se[off]), (R, target)


def test_joint_paths_match_single_fund_simulator(copula_paths, inputs):
    """Under the copula each fund's paths have the law of src.simulate's GJR-GARCH-t paths.
    Different seeds; mean and SD of I_N and sigma_N agree within Monte Carlo error."""
    paths, _ = copula_paths
    cal, r, q, params = inputs
    for f in FUNDS:
        single = simulate_paths(N_JOINT, cal, r, q[f], params[f], rng("test", f))
        for name, a, b in (("I_N", paths[f].I[-1], single.I[-1]),
                           ("sigma_N", paths[f].sigma[-1], single.sigma[-1])):
            se_m = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            assert abs(a.mean() - b.mean()) < Z_TOL_ONE * se_m, (f, name, a.mean(), b.mean())
            # SE of an SD: sqrt((kurt - 1) / (4 n)) * SD, from each sample's own kurtosis
            def se_sd(x):
                k = stats.kurtosis(x, fisher=False)
                return x.std(ddof=1) * np.sqrt((k - 1) / (4 * len(x)))
            se_s = np.hypot(se_sd(a), se_sd(b))
            assert abs(a.std(ddof=1) - b.std(ddof=1)) < Z_TOL_ONE * se_s, (f, name)


def _row_lookup(resid: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Index of the resid row whose first column equals each z[:, 0] (to 1e-8), or -1."""
    order = np.argsort(resid[:, 0])
    srt = resid[order, 0]
    pos = np.clip(np.searchsorted(srt, z[:, 0]), 1, len(srt) - 1)
    left, right = srt[pos - 1], srt[pos]
    pick = np.where(np.abs(z[:, 0] - left) < np.abs(z[:, 0] - right), pos - 1, pos)
    ok = np.abs(srt[pick] - z[:, 0]) < 1e-8
    return np.where(ok, order[pick], -1)


def test_bootstrap_draws_are_whole_rows(bootstrap_paths):
    paths, _ = bootstrap_paths
    model = BK.fit_joint_model("common_date_bootstrap")
    assert len(np.unique(model.resid[:, 0])) == len(model.resid)   # lookup by first column works
    np.testing.assert_allclose(model.resid.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(model.resid.var(axis=0), 1, rtol=1e-12)
    z = np.stack([_innovations(paths[f])[:, :400].ravel() for f in FUNDS], axis=1)
    idx = _row_lookup(model.resid, z)
    assert np.all(idx >= 0)
    np.testing.assert_allclose(z, model.resid[idx], atol=1e-8)
    # draws spread over the whole sample
    assert len(np.unique(idx)) > 0.9 * len(model.resid)
    direct = BK.draw_innovations(model, 1000, np.random.default_rng(0))
    assert np.all(_row_lookup(model.resid, direct) >= 0)


def test_bad_draws_redraw_the_whole_vector(inputs):
    """At 30% a day for XLK many draws are bad. Every redrawn vector is still a whole residual
    row, so the redraw keeps the dependence between funds; levels stay positive."""
    cal, r, q, params = inputs
    wild = dict(params)
    s = 0.30
    wild["XLK"] = GarchParams(omega=s * s * 0.05, alpha=0.0, asym=0.0, beta=0.95, nu=params["XLK"].nu,
                              sigma1=s, fit_start="", fit_end="")
    model = BK.fit_joint_model("common_date_bootstrap")
    paths, info = BK.simulate_book_paths(300, cal, r, q, wild, rng("book"), model)
    assert info.n_bad["XLK"] > 50 and info.n_redrawn_vectors >= info.n_bad["XLK"]
    assert info.n_nonpositive_level["XLK"] >= info.n_bad["XLK"]
    assert info.n_bad["VTI"] == 0 and info.bad_steps and info.n_redraw_rounds >= 1
    z = np.stack([_innovations(paths[f]).ravel() for f in FUNDS], axis=1)
    idx = _row_lookup(model.resid, z)
    assert np.all(idx >= 0)
    np.testing.assert_allclose(z, model.resid[idx], atol=1e-8)
    assert all(np.all(p.I > 0) for p in paths.values())
    # the copula redraws too, and levels stay positive
    p2, info2 = BK.simulate_book_paths(300, cal, r, q, wild, rng("book"), "gauss_copula_t")
    assert info2.n_redrawn_vectors > 50 and all(np.all(p.I > 0) for p in p2.values())


@pytest.mark.parametrize("kind", BK.MODELS)
def test_same_rng_state_same_paths(kind, inputs):
    cal, r, q, params = inputs
    model = BK.fit_joint_model(kind)
    a, ia = BK.simulate_book_paths(200, cal, r, q, params, rng("book"), model)
    b, ib = BK.simulate_book_paths(200, cal, r, q, params, rng("book"), model)
    c, _ = BK.simulate_book_paths(200, cal, r, q, params, rng("book", extra=1), model)
    for f in FUNDS:
        for name in ("I", "dist", "sigma", "growth"):
            np.testing.assert_array_equal(getattr(a[f], name), getattr(b[f], name))
        assert not np.array_equal(a[f].I, c[f].I)
    assert ia.n_bad == ib.n_bad and ia.bad_steps == ib.bad_steps


def test_empirical_copula_rows_and_nu_check(inputs):
    cal, r, q, params = inputs
    model = BK.fit_joint_model("empirical_copula_t")
    assert model.nu == tuple(params[f].nu for f in FUNDS)
    np.testing.assert_allclose(model.resid.var(axis=0), 1, rtol=1e-12)
    # same ranks as the bootstrap rows, so the same normal-scores correlation
    boot = BK.fit_joint_model("common_date_bootstrap")
    np.testing.assert_allclose(model.corr, boot.corr, atol=1e-12)
    other = dict(params)
    other["GLD"] = GarchParams(**{**params["GLD"].__dict__, "nu": 9.0})
    with pytest.raises(ValueError):
        BK.simulate_book_paths(10, cal, r, q, other, rng("book"), model)


def test_input_validation(inputs):
    cal, r, q, params = inputs
    with pytest.raises(ValueError):
        BK.simulate_book_paths(10, cal, r, {"VTI": q["VTI"]}, params, rng("book"))
    with pytest.raises(ValueError):
        BK.simulate_book_paths(10, cal, r, q, params, rng("book"), "t_copula")
    with pytest.raises(ValueError):
        BK.simulate_book_paths(0, cal, r, q, params, rng("book"))
    bad_q = dict(q, GLD=np.full(cal.N + 1, 0.01))
    with pytest.raises(ValueError):
        BK.simulate_book_paths(10, cal, r, bad_q, params, rng("book"))


def test_book_paths_wrapper_uses_forward_inputs():
    paths, info = BK.book_paths(50, rng("book"))
    cal, r, q, params = BK.forward_inputs()
    assert info.model == CFG["book"]["joint_model"] and info.window == CFG["book"]["corr_window"]
    assert paths["VTI"].dist.sum() > 0 and paths["GLD"].dist.sum() == 0
    for f in FUNDS:
        assert paths[f].cal.N == cal.N and np.all(paths[f].sigma[0] == params[f].sigma1)
    # same draws as calling the simulator directly
    direct, _ = BK.simulate_book_paths(50, cal, r, q, params, rng("book"))
    np.testing.assert_array_equal(direct["XLK"].I, paths["XLK"].I)


def test_t_copula_loglik_matches_scipy():
    R = np.array([[1.0, 0.4, 0.8], [0.4, 1.0, 0.1], [0.8, 0.1, 1.0]])
    nu = 6.0
    x = np.random.default_rng(4).standard_t(nu, (40, 3))
    u = stats.t.cdf(x, nu)
    direct = stats.multivariate_t(np.zeros(3), R, df=nu).logpdf(x) - stats.t.logpdf(x, nu).sum(axis=1)
    np.testing.assert_allclose(BK.t_copula_loglik(u, R, nu), direct, rtol=1e-8, atol=1e-8)


# --------------------------------------------------------------------------------------
# T16 hedge stage: the Student-t copula
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("nu_src,nu", [(6.9, 5.4615), (6.9, 7.94), (4.0, 60.0), (12.0, 7.23), (6.9, np.inf)])
def test_t_to_std_t_matches_exact(nu_src, nu):
    x = np.concatenate([np.random.default_rng(2).standard_t(nu_src, 100000) * 1.5,
                        np.linspace(-20, 20, 40001), [0.0, 15.999999, 16.0, -16.0, 40.0]])
    a, b = BK.t_to_std_t(x, nu_src, nu), BK.t_to_std_t_exact(x, nu_src, nu)
    assert np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-3)) < 1e-8
    assert np.all(np.diff(BK.t_to_std_t(np.sort(x), nu_src, nu)) >= 0)
    # the map is G_nu^{-1}(T_nu_src(x))
    p = np.array([1e-6, 0.01, 0.3, 0.99])
    xs = stats.t.ppf(p, nu_src)
    ref = stats.norm.ppf(p) if np.isinf(nu) else stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu)
    np.testing.assert_allclose(BK.t_to_std_t_exact(xs, nu_src, nu), ref, rtol=1e-8)


@pytest.fixture(scope="module")
def tcop_paths(inputs):
    cal, r, q, params = inputs
    return BK.simulate_book_paths(N_JOINT, cal, r, q, params, rng("book"), "t_copula_t")


def test_t_copula_fit_on_residuals():
    model = BK.fit_joint_model("t_copula_t")
    assert model.estimator == "kendall" and 4 < model.copula_nu < 12
    np.testing.assert_allclose(model.corr, BK.copula_corr(BK.joint_residuals().z, "kendall"), atol=1e-14)
    assert np.allclose(model.chol @ model.chol.T, model.corr)


def test_t_copula_nu_recovered_on_simulated_data():
    R = np.array([[1.0, 0.2, 0.85], [0.2, 1.0, 0.1], [0.85, 0.1, 1.0]])
    z = BK.draw_innovations(BK.t_copula_model(R, 5.0), 6000, np.random.default_rng(8), nu=(6.0, 6.0, 6.0))
    Rk = BK.copula_corr(z, "kendall")
    fit = BK.fit_t_copula_nu(BK.pseudo_obs(z), Rk)
    assert abs(fit["nu"] - 5.0) < 4 * fit["se"] and fit["loglik"] > fit["gauss_loglik"]
    # Gaussian data: nu runs high and the gain over the Gaussian copula is small
    zg = BK.draw_innovations(BK.gauss_copula_model(R), 6000, np.random.default_rng(9), nu=(6.0, 6.0, 6.0))
    fg = BK.fit_t_copula_nu(BK.pseudo_obs(zg), BK.copula_corr(zg, "kendall"))
    assert fg["nu"] > 25 and fg["loglik"] - fg["gauss_loglik"] < 10


def test_t_copula_paths_drift_and_marginals(tcop_paths, inputs):
    """Drift exact per fund; each fund's innovations are its own unit-variance t (KS test)."""
    paths, info = tcop_paths
    cal, r, q, params = inputs
    closes = np.arange(5, 251, 12)[:20]
    for f, p in paths.items():
        p.validate()
        ratio = _gross_ratio(p)
        zscore = (ratio.mean(axis=1) - 1.0) / (ratio.std(axis=1, ddof=1) / np.sqrt(N_JOINT))
        assert np.all(np.abs(zscore) < Z_TOL), f
        nu = params[f].nu
        z = _innovations(p)[closes - 1].ravel()
        assert stats.kstest(z / np.sqrt((nu - 2) / nu), stats.t(nu).cdf).pvalue > 1e-3, f
    assert info.model == "t_copula_t" and info.n_redrawn_vectors < 1e-4 * info.n_draws


def test_t_copula_correlation_and_tail_dependence(tcop_paths, inputs):
    """Kendall's tau of the simulated innovations gives back the copula correlation, and the
    joint lower tail is fatter than a Gaussian copula's at the same correlation, as the t
    copula's own formula says."""
    paths, _ = tcop_paths
    model = BK.fit_joint_model("t_copula_t")
    closes = np.arange(1, 252, 5)
    z = np.column_stack([_innovations(paths[f])[closes - 1].ravel() for f in FUNDS])
    Rk = BK.copula_corr(z[:200000], "kendall")
    off = ~np.eye(3, dtype=bool)
    assert np.all(np.abs(Rk - model.corr)[off] < 0.01), (Rk, model.corr)
    rho, nu = model.corr[0, 2], model.copula_nu
    emp = BK.coexceedance(z, 0.01)[0, 2]
    t_mod = BK.t_copula_coexceedance(rho, nu, 0.01)
    g_mod = BK.gauss_copula_coexceedance(rho, 0.01)
    se = np.sqrt(t_mod / len(z)) * 3      # overlapping closes: generous
    assert abs(emp - t_mod) < Z_TOL_ONE * se and emp > g_mod + 2 * se, (emp, t_mod, g_mod)
    # tail dependence: present for small nu, vanishing as nu grows
    assert BK.t_copula_tail_dependence(0.87, 4.0) > 0.5 > BK.t_copula_tail_dependence(0.87, 200.0) * 10
    # lambda against simulation at a deep quantile: P(U2 < p | U1 < p) -> lambda
    zz = BK.draw_innovations(BK.t_copula_model(np.array([[1, 0.5], [0.5, 1.0]]), 3.0, ("a", "b")),
                             2_000_000, np.random.default_rng(4), nu=(np.inf, np.inf))
    p = 1e-3
    cond = BK.coexceedance(zz, p)[0, 1] / p
    lam = BK.t_copula_tail_dependence(0.5, 3.0)
    assert abs(cond - lam) < 0.08, (cond, lam)


# --------------------------------------------------------------------------------------
# T16 hedge stage: the book hedge (multi-asset no-trade region)
# --------------------------------------------------------------------------------------

R3 = np.array([[1.0, 0.09, 0.88], [0.09, 1.0, 0.05], [0.88, 0.05, 1.0]])


def _states(n=4000, seed=0):
    g = np.random.default_rng(seed)
    D = np.column_stack([g.uniform(1.5, 2.5, n), g.uniform(1.2, 2.0, n), g.uniform(2, 3.5, n)])
    cost = 0.005 * g.uniform(80, 120, (n, 3))
    tgt = -g.uniform(0, 0.5, (n, 3))
    prev = tgt + g.normal(0, 0.15, (n, 3))
    return prev, tgt, D, cost


def test_penalty_shape():
    np.testing.assert_allclose(BK.penalty_shape(R3, 1.7), 1.7 * R3)
    np.testing.assert_allclose(BK.penalty_shape(R3, (1.7, 1.7)), 1.7 * R3, atol=1e-12)
    Q = BK.penalty_shape(R3, (2.0, 0.5))
    mu, U = np.linalg.eigh(R3)
    np.testing.assert_allclose(U[:, -1] @ Q @ U[:, -1], 2.0 * mu[-1], rtol=1e-12)
    np.testing.assert_allclose(U[:, 0] @ Q @ U[:, 0], 0.5 * mu[0], rtol=1e-12)
    with pytest.raises(ValueError):
        BK.penalty_shape(R3, 0.0)


def test_solve_close_is_the_minimum():
    """KKT conditions hold, and no random perturbation lowers the objective."""
    prev, tgt, D, cost = _states()
    Q = BK.penalty_shape(R3, 1.0)
    alive = np.ones_like(prev, dtype=bool)
    h, sweeps = BK.solve_close(prev, tgt, D, Q, cost, alive)
    P = D[:, :, None] * Q[None] * D[:, None, :]
    g = 2 * np.einsum("nij,nj->ni", P, h - tgt)
    trade = np.abs(h - prev) > 1e-12
    np.testing.assert_allclose(np.where(trade, g + cost * np.sign(h - prev), 0), 0, atol=1e-7)
    assert np.all(np.where(trade, True, np.abs(g) <= cost * (1 + 1e-7)))
    J = BK.book_objective(h, prev, tgt, D, Q, cost)
    rng_ = np.random.default_rng(1)
    for scale in (1e-3, 1e-2, 1e-1):
        hp = h + rng_.normal(0, scale, h.shape)
        assert np.all(BK.book_objective(hp, prev, tgt, D, Q, cost) >= J - 1e-12)
    assert sweeps < 200
    assert trade.any() and (~trade).any()        # both kinds of state occur


def test_solve_close_no_trade_inside_region():
    """A previous position inside the region (every fund's optimality condition holds at it)
    is kept exactly."""
    prev, tgt, D, cost = _states(seed=3)
    Q = BK.penalty_shape(R3, 1.0)
    alive = np.ones_like(prev, dtype=bool)
    P = D[:, :, None] * Q[None] * D[:, None, :]
    g = 2 * np.einsum("nij,nj->ni", P, prev - tgt)
    inside = np.all(np.abs(g) <= cost, axis=1)
    assert 0.05 < inside.mean() < 0.95
    h, _ = BK.solve_close(prev, tgt, D, Q, cost, alive)
    np.testing.assert_array_equal(h[inside], prev[inside])
    assert np.all(np.any(h[~inside] != prev[~inside], axis=1))


def test_solve_close_separate_bands_when_uncorrelated():
    prev, tgt, D, cost = _states(seed=5)
    kap = 0.8
    alive = np.ones_like(prev, dtype=bool)
    h, sweeps = BK.solve_close(prev, tgt, D, BK.penalty_shape(np.eye(3), kap), cost, alive)
    half = cost / (2 * kap * D * D)
    np.testing.assert_allclose(h, np.clip(prev, tgt - half, tgt + half), rtol=0, atol=1e-14)
    assert sweeps <= 2           # one sweep solves it; a second finds nothing left to move


def test_solve_close_dead_fund_is_zero_and_ignored():
    prev, tgt, D, cost = _states(n=500, seed=7)
    Q = BK.penalty_shape(R3, 1.0)
    alive = np.ones_like(prev, dtype=bool)
    alive[:, 2] = False
    h, _ = BK.solve_close(prev, tgt, D, Q, cost, alive)
    assert np.all(h[:, 2] == 0.0)
    # the same as the two-fund problem with the dead fund's error fixed at 0
    h2, _ = BK.solve_close(prev[:, :2], tgt[:, :2], D[:, :2], Q[:2, :2], cost[:, :2], alive[:, :2])
    np.testing.assert_allclose(h[:, :2], h2, atol=1e-9)


@pytest.fixture(scope="module")
def small_book(inputs):
    """300 joint paths, the frozen exercise rules, the lattice tables and the chosen hedges."""
    from src.exercise import load_frozen_rule
    from src.hedge_choice import load_chosen_spec
    from src.lattice import load_target
    from src.config import fund
    cal, r, q, params = inputs
    paths, _ = BK.simulate_book_paths(300, cal, r, q, params, rng("book", extra=7), "t_copula_t")
    specs = {f: load_chosen_spec(f) for f in FUNDS}
    targets = {f: load_target(f) for f in FUNDS}
    rules = {f: load_frozen_rule(f) for f in FUNDS}
    ends = {f: rules[f].end(paths[f], fund(f)["B"], fund(f)["K"]) for f in FUNDS}
    k_t, vol = BK.hedge_target_inputs(specs, params)
    return {"paths": paths, "specs": specs, "targets": targets, "rules": rules, "ends": ends,
            "k_target": k_t, "vol": vol, "params": params}


def test_anchored_band_at_zero_lam_is_the_base_case(small_book):
    b = small_book
    H = BK.AnchoredBookBand(FUNDS, R3, 0.0, b["k_target"], b["vol"], b["specs"]).positions(
        b["paths"], b["ends"], b["targets"])
    for f in FUNDS:
        base = b["specs"][f].policy(b["params"][f]).positions(b["paths"][f], b["ends"][f], b["targets"][f])
        np.testing.assert_allclose(H[f], base, rtol=0, atol=1e-11)
    # and lam > 0 changes the positions
    H1 = BK.AnchoredBookBand(FUNDS, R3, 0.5, b["k_target"], b["vol"], b["specs"]).positions(
        b["paths"], b["ends"], b["targets"])
    assert any(np.abs(H1[f] - H[f]).max() > 1e-3 for f in FUNDS)


@pytest.mark.parametrize("kind", ["covariance", "anchored"])
def test_book_hedge_zero_from_tau_and_engine_accepts(kind, small_book):
    from src.config import fund
    from src.engine import run_account
    b = small_book
    pol = (BK.BookBand(FUNDS, R3, 1.0, b["k_target"], b["vol"]) if kind == "covariance" else
           BK.AnchoredBookBand(FUNDS, R3, 0.5, b["k_target"], b["vol"], b["specs"]))
    H = pol.positions(b["paths"], b["ends"], b["targets"])
    for f in FUNDS:
        tau = b["ends"][f].tau
        after = np.arange(H[f].shape[0])[:, None] >= tau[None, :]
        assert np.all(H[f][after] == 0.0)
        assert np.any(H[f] != 0.0) and np.mean(H[f][~after] < 0) > 0.5   # mostly short, as the delta
        t = fund(f)
        run_account(b["paths"][f], H[f], b["ends"][f], t["P"], t["K"], t["c"])   # raises if not


def test_book_hedge_no_look_ahead(small_book):
    """Changing every fund's prices and volatility after close t0 leaves H[0..t0] unchanged."""
    from src.config import fund
    b = small_book
    t0 = 120
    alt = {}
    g = np.random.default_rng(3)
    for f in FUNDS:
        p = b["paths"][f]
        I, s = p.I.copy(), p.sigma.copy()
        I[t0 + 1:] *= np.exp(g.normal(0, 0.05, (1, p.n)))
        s[t0 + 1:] *= 1.7
        alt[f] = Paths(I=I, dist=p.dist, growth=p.growth, sigma=s, cal=p.cal)
    ends_alt = {f: b["rules"][f].end(alt[f], fund(f)["B"], fund(f)["K"]) for f in FUNDS}
    for f in FUNDS:   # the rule itself does not look ahead, so tau > t0 is unchanged
        np.testing.assert_array_equal(np.minimum(ends_alt[f].tau, t0 + 1), np.minimum(b["ends"][f].tau, t0 + 1))
    for pol in (BK.BookBand(FUNDS, R3, 1.0, b["k_target"], b["vol"]),
                BK.AnchoredBookBand(FUNDS, R3, 0.5, b["k_target"], b["vol"], b["specs"])):
        H = pol.positions(b["paths"], b["ends"], b["targets"])
        Ha = pol.positions(alt, ends_alt, b["targets"])
        for f in FUNDS:
            np.testing.assert_array_equal(H[f][:t0 + 1], Ha[f][:t0 + 1])
            assert not np.array_equal(H[f][t0 + 1:], Ha[f][t0 + 1:])


def test_book_band_reduces_to_separate_bands_on_paths(small_book):
    """With zero correlation the covariance book hedge is, fund by fund, a band of half-width
    c / (2 kappa I sigma^2) around the fund's own target."""
    from src.policies import _band
    b = small_book
    kap = 1.3
    pol = BK.BookBand(FUNDS, np.eye(3), kap, b["k_target"], b["vol"])
    H = pol.positions(b["paths"], b["ends"], b["targets"])
    inp = BK.book_inputs(b["paths"], b["ends"], b["targets"], b["k_target"], b["vol"])
    for i, f in enumerate(FUNDS):
        p, tau = b["paths"][f], b["ends"][f].tau
        prev = np.zeros(p.n)
        for t in range(p.N + 1):
            a = tau > t
            half = 0.005 / (2 * kap * p.I[t] * inp.sig[t, :, i] ** 2)
            ref = np.where(a, _band(prev, inp.target[t, :, i], half), 0.0)
            np.testing.assert_allclose(H[f][t], ref, rtol=0, atol=1e-13)
            prev = ref


def test_hedge_target_inputs(small_book):
    b = small_book
    for f, spec in b["specs"].items():
        assert b["k_target"][f] == (spec.k if spec.family == "scaled_target" else 1.0)
    from src.hedge_choice import HedgeSpec
    with pytest.raises(ValueError):
        BK.hedge_target_inputs({"VTI": HedgeSpec("unhedged")}, b["params"])
