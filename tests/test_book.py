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
