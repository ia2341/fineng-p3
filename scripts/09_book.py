"""09: the book of three (T16). First stage: the joint innovation model and a joint-path check.

Joint-model stage (this file, so far):
- each fund's standardized residuals from its GJR-GARCH-t fit over its own fit window
  (src.book.joint_residuals), kept on the dates all three funds have a return: GLD's first
  return on 19 Nov 2004 to 19 Nov 2026;
- copula correlations by estimator (normal scores, Spearman, Kendall, and Pearson for reference)
  over the full common history, the last five years before the cutoff, and the years before
  those, with circular-block-bootstrap standard errors; the change from the earlier years to
  the last five;
- co-exceedance: for each pair, how often both residuals fall in the same tail (1% and 5%),
  or in opposite tails, against what the fitted Gaussian copula implies, with block-bootstrap
  standard errors of the counts;
- a window test: Gaussian copulas fitted on data up to 19 Nov 2021 (all of it, and the last
  10, 5 and 1 years) scored by the copula log-likelihood of 22 Nov 2021 to 19 Nov 2026;
- a Student-t copula's profile likelihood over its degrees of freedom, against the Gaussian;
- correlations by calendar year;
- a joint-simulation check under each joint model (src.book.simulate_book_paths): drift per
  fund at every close, the exact mean of I_N, innovation mean and variance, simulated against
  target correlation, bad draws, and the share of paths whose volatility passes 5% and 10% a
  day. The script stops if a check fails.

Hedge stage (below the marker, T16): the copula choice (Gaussian against t, by holdout
log-likelihood), the base case (each fund's chosen T14 hedge on joint paths), the book hedges
across the three funds tuned on training paths, the book under the chosen joint model and each
sensitivity model on test paths, the book identity, and the stress windows through the T12
harness. Each stress window runs under three holder rules: the frozen LSMC rule (the base, as
everywhere else), exercise at the first in-the-money close, and European exercise; the same
ending serves the chosen hedges and no hedge. Its own comment block lists its outputs; it stops
at full size if a check fails.

Reads:  data/raw/<FUND>.csv and the dividend files through src.data (cut at 19 Nov 2026);
        outputs/tables/garch_fits.csv (03_fit_returns); config.toml [book]
Writes: outputs/tables/book_joint_model.csv, book_joint_sim_check.csv, book_corr_by_year.csv,
        and the hedge stage's book_copula_choice, book_hedge_train, book_results, book_report,
        book_checks, book_stress, book_stress_report (each [_quick].csv),
        outputs/runs/09_book_run.json, outputs/numbers/09_book.csv
Seeds:  bootstrap (block-bootstrap SEs, extra = 1..6 per statistic; 11 for the t copula's nu),
        book (joint paths: extra 0 the check and the test paths, extra 1 the training paths)
Reads (hedge stage): outputs/tables/hedge_choice.csv (07), outputs/cache/02_lattice_grid_<fund>.npz
        (02), outputs/cache/06_exercise_rule_<fund>.npz (06), outputs/numbers/06 and 07 (checks)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src import book as BK  # noqa: E402
from src.backtest import block_bootstrap  # noqa: E402
from src.config import CFG, CUTOFF, FUNDS, quick_mode, rng  # noqa: E402
from src.models import newey_west_se  # noqa: E402
from src.runlog import RunRecord  # noqa: E402

NAME = Path(__file__).stem
SET = CFG["book"]
SUFFIX = "_quick" if quick_mode() else ""
T_MODEL = f"book_joint_model{SUFFIX}"
T_CHECK = f"book_joint_sim_check{SUFFIX}"
T_YEAR = f"book_corr_by_year{SUFFIX}"
SRC_MODEL = f"outputs/tables/{T_MODEL}.csv"
SRC_CHECK = f"outputs/tables/{T_CHECK}.csv"
PAIRS = [(i, j) for i in range(len(FUNDS)) for j in range(i + 1, len(FUNDS))]
PAIR_NAMES = [f"{FUNDS[i]}_{FUNDS[j]}" for i, j in PAIRS]
ESTIMATORS = ("normal_scores", "spearman", "kendall", "pearson")
BOOT_EXTRA = {"full": 1, "recent": 2, "earlier": 3}       # correlations; counts use +3
N_BOOT = int(SET["corr_n_boot_quick"] if quick_mode() else SET["corr_n_boot"])
BLOCK = int(SET["corr_block_days"])
LEVELS = [float(p) for p in SET["tail_levels"]]
Z_MAX = float(SET["check_z_max"])
COLUMNS = ["section", "window", "first_date", "last_date", "n_days", "estimator", "pair", "tail",
           "p", "value", "se", "model_value", "count", "expected_count", "ratio", "z", "p_value",
           "note"]


def _upper(R: np.ndarray) -> np.ndarray:
    return np.array([R[i, j] for i, j in PAIRS])


def _span(w: BK.JointResiduals) -> dict:
    return {"first_date": w.first_date, "last_date": w.last_date, "n_days": w.m}


# ------------------------------------------------------------------------------------------
# dependence in the residuals
# ------------------------------------------------------------------------------------------

def residual_windows(jr: BK.JointResiduals) -> dict:
    """full: every common date; recent: the last recent_years years; earlier: the rest."""
    split = pd.Timestamp(CUTOFF) - pd.DateOffset(years=int(SET["recent_years"]))
    return {"full": jr.window("full"), "recent": jr.window("recent"),
            "earlier": jr.between(None, split)}


def correlations(name: str, w: BK.JointResiduals) -> tuple[list, dict]:
    """Every estimator's correlation per pair, with block-bootstrap SEs on common draws."""
    def stat(z):
        return np.concatenate([_upper(BK.copula_corr(z, e)) for e in ESTIMATORS])

    boot = block_bootstrap(w.z, block_len=BLOCK, n_boot=N_BOOT,
                           rng=rng("bootstrap", extra=BOOT_EXTRA[name]), stat=stat)
    est = np.asarray(boot.estimate).reshape(len(ESTIMATORS), len(PAIRS))
    se = np.asarray(boot.se).reshape(len(ESTIMATORS), len(PAIRS))
    rows, out = [], {}
    for a, e in enumerate(ESTIMATORS):
        R = BK.copula_corr(w.z, e)
        out[e] = {"R": R, "se": se[a]}
        for b, pair in enumerate(PAIR_NAMES):
            rows.append({"section": "corr", "window": name, **_span(w), "estimator": e, "pair": pair,
                         "value": est[a, b], "se": se[a, b],
                         "note": "Pearson of z itself, not a copula estimator" if e == "pearson" else ""})
        rows.append({"section": "corr_min_eigenvalue", "window": name, **_span(w), "estimator": e,
                     "value": float(np.linalg.eigvalsh(R).min()),
                     "note": "positive definite" if np.linalg.eigvalsh(R).min() > 0 else "NOT positive definite"})
    return rows, out


def coexceedances(name: str, w: BK.JointResiduals, R: np.ndarray) -> tuple[list, dict]:
    """Empirical co-exceedance per pair, tail and level, against the Gaussian copula at R."""
    keys = [(tail, p) for tail in BK.TAILS for p in LEVELS]

    def stat(z):
        return np.concatenate([_upper(BK.coexceedance(z, p, tail)) for tail, p in keys])

    boot = block_bootstrap(w.z, block_len=BLOCK, n_boot=N_BOOT,
                           rng=rng("bootstrap", extra=3 + BOOT_EXTRA[name]), stat=stat)
    est = np.asarray(boot.estimate).reshape(len(keys), len(PAIRS))
    se = np.asarray(boot.se).reshape(len(keys), len(PAIRS))
    rows, out = [], {}
    for a, (tail, p) in enumerate(keys):
        for b, ((i, j), pair) in enumerate(zip(PAIRS, PAIR_NAMES)):
            mod = BK.gauss_copula_coexceedance(R[i, j], p, tail)
            count = est[a, b] * w.m
            expected = mod * w.m
            se_count = se[a, b] * w.m
            pval = float(stats.binom.sf(round(count) - 1, w.m, mod))
            row = {"section": "coexceed", "window": name, **_span(w), "estimator": "normal_scores",
                   "pair": pair, "tail": tail, "p": p, "value": est[a, b], "se": se[a, b],
                   "model_value": mod, "count": count, "expected_count": expected,
                   "ratio": count / expected if expected > 0 else np.nan,
                   "z": (count - expected) / se_count if se_count > 0 else np.nan,
                   "p_value": pval,
                   "note": "count of days in both tails; se of the count from the block bootstrap; "
                           "p_value one-sided binomial, as if days were independent"}
            rows.append(row)
            out[(tail, p, pair)] = row
    return rows, out


def window_test(jr: BK.JointResiduals) -> tuple[list, dict]:
    """Copula windows scored out of sample: fit up to the split, score the last recent_years.
    The holdout normal scores use each fund's t(nu) CDF (the copula model's own marginals). The
    residuals use parameters fit through 19 Nov 2026, so the test is out of sample for the
    correlation only."""
    years = int(SET["recent_years"])
    split = pd.Timestamp(CUTOFF) - pd.DateOffset(years=years)
    hold = jr.between(split, None)
    x = np.column_stack([BK.std_t_to_normal_exact(hold.z[:, i], jr.params[f].nu)
                         for i, f in enumerate(jr.funds)])
    fits = {"full": jr.between(None, split)}
    for y in SET["window_test_years"]:
        fits[f"{int(y)}y"] = jr.between(split - pd.DateOffset(years=int(y)), split)
    ll = {k: BK.gauss_copula_loglik(x, BK.copula_corr(w.z, "normal_scores")) for k, w in fits.items()}
    ll["independence"] = np.zeros(hold.m)
    rows, out = [], {}
    for k, l_k in ll.items():
        d = l_k - ll["full"]
        se = newey_west_se(d) * hold.m
        w = fits.get(k)
        rows.append({"section": "window_test", "window": k,
                     "first_date": w.first_date if w else "", "last_date": w.last_date if w else "",
                     "n_days": w.m if w else 0, "estimator": "normal_scores",
                     "value": float(l_k.sum()), "se": se if k != "full" else np.nan,
                     "model_value": float(d.sum()), "count": hold.m,
                     "z": float(d.sum() / se) if se > 0 else np.nan,
                     "pair": "_".join(_upper(BK.copula_corr(w.z, "normal_scores")).round(3).astype(str)) if w else "",
                     "note": f"value: Gaussian copula log-likelihood on {hold.first_date} to {hold.last_date}; "
                             "model_value: minus the full-history fit's; z: Newey-West (5 lags) t of the "
                             "difference; pair: fitted VTI_GLD, VTI_XLK, GLD_XLK"})
        out[k] = rows[-1]
    return rows, out


def copula_family_test(w: BK.JointResiduals) -> tuple[list, dict]:
    """Gaussian against Student-t copula on the full common history (profile likelihood in nu,
    correlation from Kendall's tau, which holds for every elliptical copula)."""
    U = BK.pseudo_obs(w.z)
    Rk = BK.copula_corr(w.z, "kendall")
    Rn = BK.copula_corr(w.z, "normal_scores")
    g_n = float(BK.gauss_copula_loglik(BK.normal_scores(w.z), Rn).sum())
    g_k = float(BK.gauss_copula_loglik(BK.normal_scores(w.z), Rk).sum())
    rows = [{"section": "copula_fit", "window": "full", **_span(w), "estimator": "normal_scores",
             "tail": "gaussian", "value": g_n, "note": "Gaussian copula log-likelihood"},
            {"section": "copula_fit", "window": "full", **_span(w), "estimator": "kendall",
             "tail": "gaussian", "value": g_k, "note": "Gaussian copula log-likelihood"}]
    best = (None, -np.inf)
    for nu in SET["t_copula_nu"]:
        ll = float(BK.t_copula_loglik(U, Rk, float(nu)).sum())
        rows.append({"section": "copula_fit", "window": "full", **_span(w), "estimator": "kendall",
                     "tail": "student_t", "p": float(nu), "value": ll, "model_value": ll - g_n,
                     "note": "t copula log-likelihood at nu = p; model_value: minus the Gaussian's "
                             "(normal scores)"})
        if ll > best[1]:
            best = (float(nu), ll)
    return rows, {"gauss": g_n, "t_nu": best[0], "t_ll": best[1], "gain": best[1] - g_n}


def corr_by_year(jr: BK.JointResiduals) -> pd.DataFrame:
    years = jr.dates.astype("datetime64[Y]").astype(int) + 1970
    rows = []
    for y in np.unique(years):
        z = jr.z[years == y]
        R = BK.copula_corr(z, "normal_scores")
        rows.append({"year": int(y), "n_days": len(z), **{p: R[i, j] for (i, j), p in zip(PAIRS, PAIR_NAMES)}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# joint-simulation check
# ------------------------------------------------------------------------------------------

def sim_check(kind: str, n: int) -> tuple[list, BK.BookSimInfo]:
    cal, r, q, params = BK.forward_inputs()
    model = BK.fit_joint_model(kind)
    paths, info = BK.simulate_book_paths(n, cal, r, q, params, rng("book"), model)
    rows = []

    def add(fund, check, value, ref, se, note="", tol=Z_MAX):
        z = (value - ref) / se if se and se > 0 else (0.0 if value == ref else np.inf)
        rows.append({"model": kind, "fund": fund, "check": check, "value": value, "reference": ref,
                     "se": se, "z": z, "tolerance": tol,
                     "result": "pass" if abs(z) <= tol else "fail", "note": note})

    closes = np.arange(1, cal.N + 1, 5)
    zs = []
    for f in FUNDS:
        p = paths[f]
        ratio = (p.I[1:] + p.dist[1:]) / (p.growth[1:, None] * p.I[:-1])
        zt = (ratio.mean(axis=1) - 1) / (ratio.std(axis=1, ddof=1) / np.sqrt(n))
        k = int(np.argmax(np.abs(zt)))
        add(f, "drift: largest |z| over closes", float(zt[k]), 0.0, 1.0,
            f"mean of (I_t + dist_t) / (growth_t I_(t-1)) minus 1 at close {k + 1}, in SEs")
        mean_IN = float(np.prod(p.growth[1:] - q[f][1:]) * p.I[0, 0])
        add(f, "mean of I_N", float(p.I[-1].mean()), mean_IN, float(p.I[-1].std(ddof=1) / np.sqrt(n)),
            "exact: I_0 times the product of (growth_t - q_t)")
        z = (ratio - 1) / p.sigma[:-1]
        add(f, "innovation mean", float(z.mean()), 0.0, float(z.std() / np.sqrt(z.size)))
        kurt = float(stats.kurtosis(z[closes - 1].ravel(), fisher=False))
        add(f, "innovation variance", float(z.var()), 1.0, float(np.sqrt((kurt - 1) / z.size)),
            "SE from the sample kurtosis")
        zs.append(z[closes - 1].ravel())
        smax = p.sigma.max(axis=0)
        for lim in (0.05, 0.10):
            rows.append({"model": kind, "fund": f, "check": f"share of paths with sigma above {lim:.2f} a day",
                         "value": float(np.mean(smax > lim)), "result": "reported",
                         "note": "largest conditional volatility on the path, per trading day"})
        rows.append({"model": kind, "fund": f, "check": "bad draws (1 + sigma z <= 0)",
                     "value": info.n_bad[f], "result": "reported",
                     "note": f"of {info.n_draws} draws; every bad vector redrawn whole"})
    x = BK.normal_scores(np.column_stack(zs))
    Rs = np.corrcoef(x, rowvar=False)
    for (i, j), pair in zip(PAIRS, PAIR_NAMES):
        ref = float(model.corr[i, j])
        if kind == "t_copula_t":
            # The t copula's R comes from Kendall's tau (R = sin(pi tau / 2)). Its normal-scores
            # correlation is not R (tail dependence lowers it slightly; 0.877 against 0.879 for
            # VTI-XLK), so the check is Kendall's tau of the innovations against (2/pi) arcsin R,
            # which holds for every elliptical copula. SE from 20 disjoint batches of vectors.
            Z = np.column_stack(zs)
            nb = 20
            taus = [stats.kendalltau(b[:, i], b[:, j])[0] for b in np.array_split(Z, nb)]
            tau_ref = 2 / np.pi * np.arcsin(ref)
            add(pair, "innovation Kendall tau", float(np.mean(taus)), float(tau_ref),
                float(np.std(taus, ddof=1) / np.sqrt(nb)),
                f"pooled over every fifth close, {len(Z)} vectors in {nb} batches; reference "
                f"(2/pi) arcsin R")
            continue
        add(pair, "innovation correlation (normal scores)", float(Rs[i, j]), ref,
            (1 - ref ** 2) / np.sqrt(len(x)), f"pooled over every fifth close, {len(x)} vectors")
    rows.append({"model": kind, "fund": "all", "check": "redrawn vectors", "value": info.n_redrawn_vectors,
                 "result": "reported", "note": f"of {info.n_draws}; most redraw rounds {info.n_redraw_rounds}"})
    del paths
    return rows, info


# ------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------

def joint_stage(run: RunRecord) -> dict:
    jr = BK.joint_residuals(record=run)
    assert jr.dates.max() <= np.datetime64(CUTOFF, "D"), "information cutoff"
    run.param(joint_model=SET["joint_model"], corr_estimator=SET["corr_estimator"],
              corr_window=SET["corr_window"], recent_years=SET["recent_years"], tail_levels=LEVELS,
              corr_n_boot=N_BOOT, corr_block_days=BLOCK, common_first=jr.first_date,
              common_last=jr.last_date, common_days=jr.m,
              fit_windows={f: [s["first_date"], s["last_date"], s["n"]] for f, s in jr.spans.items()})
    run.seed_used("bootstrap", n=N_BOOT)

    rows = []
    for f, s in jr.spans.items():
        rows.append({"section": "fit_window", "window": "fund", "first_date": s["first_date"],
                     "last_date": s["last_date"], "n_days": s["n"], "pair": f, "value": s["var"],
                     "model_value": s["mean"],
                     "note": "the fund's GJR-GARCH-t fit window; value: residual variance, "
                             "model_value: residual mean, over that window"})
    wins = residual_windows(jr)
    corr = {}
    for name, w in wins.items():
        rows.append({"section": "sample", "window": name, **_span(w), "value": w.m,
                     "note": "dates on which all three funds have a return"})
        r_, corr[name] = correlations(name, w)
        rows += r_
    # change from the earlier years to the last five (disjoint samples)
    for b, pair in enumerate(PAIR_NAMES):
        d = corr["recent"]["normal_scores"]["R"] - corr["earlier"]["normal_scores"]["R"]
        i, j = PAIRS[b]
        se = float(np.hypot(corr["recent"]["normal_scores"]["se"][b], corr["earlier"]["normal_scores"]["se"][b]))
        rows.append({"section": "corr_change", "window": "recent_minus_earlier", "estimator": "normal_scores",
                     "pair": pair, "value": float(d[i, j]), "se": se, "z": float(d[i, j] / se),
                     "note": "last five years minus the years before; SE from the two bootstraps"})
    tails = {}
    for name in ("full", "recent"):
        r_, tails[name] = coexceedances(name, wins[name], corr[name]["normal_scores"]["R"])
        rows += r_
    r_, wtest = window_test(jr)
    rows += r_
    r_, fam = copula_family_test(wins["full"])
    rows += r_
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    run.save_table(table, T_MODEL)
    run.save_table(corr_by_year(jr), T_YEAR)

    # joint-simulation check
    n_check = int(SET["check_paths_quick"] if quick_mode() else SET["check_paths"])
    checks, infos = [], {}
    for kind in BK.MODELS:
        r_, infos[kind] = sim_check(kind, n_check)
        checks += r_
    run.seed_used("book", n=n_check)
    check_tab = pd.DataFrame(checks)
    run.save_table(check_tab, T_CHECK)
    run.param(check_paths=n_check, sim_bad={k: {"n_bad": v.n_bad, "redrawn": v.n_redrawn_vectors}
                                            for k, v in infos.items()})

    # numbers
    full, recent = corr["full"]["normal_scores"], corr["recent"]["normal_scores"]
    run.number("book.joint.n_days", jr.m, fmt=".0f", unit="days", source=SRC_MODEL,
               desc=f"Dates on which VTI, GLD and XLK all have a return, {jr.first_date} to {jr.last_date}")
    run.number("book.joint.first_year", int(jr.first_date[:4]), fmt=".0f", unit="year", source=SRC_MODEL,
               desc="First year of the common history behind the joint model (GLD's first return)")
    for b, ((i, j), pair) in enumerate(zip(PAIRS, PAIR_NAMES)):
        run.number(f"book.corr.{pair}", full["R"][i, j], se=full["se"][b], fmt=".3f", unit="",
                   source=SRC_MODEL,
                   desc=f"Copula correlation {pair.replace('_', '-')}: normal scores of the GJR-GARCH-t "
                        f"residuals, {jr.first_date} to {jr.last_date} (block-bootstrap SE)")
        run.number(f"book.corr_recent.{pair}", recent["R"][i, j], se=recent["se"][b], fmt=".3f", unit="",
                   source=SRC_MODEL,
                   desc=f"Copula correlation {pair.replace('_', '-')}, normal scores, last "
                        f"{SET['recent_years']} years ({wins['recent'].first_date} to {wins['recent'].last_date})")
        for p in LEVELS:
            t = tails["full"][("lower", p, pair)]
            run.number(f"book.coexceed.{pair}.lower{round(100 * p)}_ratio", t["ratio"],
                       se=t["se"] * jr.m / t["expected_count"], fmt=".2f", unit="",
                       source=SRC_MODEL,
                       desc=f"Days with both {pair.replace('_', ' and ')} residuals below their "
                            f"{100 * p:.0f}% quantile, over the Gaussian copula's expected count "
                            f"({t['count']:.0f} against {t['expected_count']:.1f})")
    run.number("book.copula.t_nu", fam["t_nu"], fmt=".0f", unit="",
               source=SRC_MODEL, desc="Degrees of freedom of the best t copula on the profile grid")
    run.number("book.copula.t_ll_gain", fam["gain"], fmt=".0f", unit="log-likelihood", source=SRC_MODEL,
               desc="t copula log-likelihood minus the Gaussian copula's, common history")
    for k in ("5y", "10y"):
        if k in wtest:
            run.number(f"book.window_test.ll_diff_{k}", wtest[k]["model_value"], se=wtest[k]["se"],
                       fmt=".1f", unit="log-likelihood", source=SRC_MODEL,
                       desc=f"Holdout copula log-likelihood, {k} window minus full history "
                            f"(fit to {wtest['full']['last_date']}, scored on the last {SET['recent_years']} years)")

    failed = check_tab[check_tab["result"] == "fail"]
    print(table[table["section"].isin(["corr", "corr_change"]) & (table["estimator"] == "normal_scores")]
          [["section", "window", "pair", "value", "se", "z"]].round(4).to_string(index=False))
    print(table[(table["section"] == "coexceed") & (table["window"] == "full")]
          [["pair", "tail", "p", "count", "expected_count", "ratio", "z"]].round(3).to_string(index=False))
    print(table[table["section"] == "window_test"][["window", "pair", "value", "model_value", "z"]]
          .round(3).to_string(index=False))
    print(f"t copula: best nu {fam['t_nu']}, gain {fam['gain']:.1f} over Gaussian")
    print(check_tab[["model", "fund", "check", "value", "z", "result"]].to_string(index=False))
    if len(failed):
        raise RuntimeError(f"{len(failed)} joint-simulation checks failed:\n{failed.to_string()}")
    return {"residuals": jr, "joint_model": BK.fit_joint_model(), "corr": corr, "tails": tails}


def main() -> None:
    with RunRecord(NAME, "Book of three (T16): joint innovation model and joint-path check") as run:
        joint = joint_stage(run)  # noqa: F841  (T16's hedge stage starts from joint["joint_model"])

        # ==================================================================================
        # T16 HEDGE STAGE: add below. Joint paths for the book come from
        #   src.book.book_paths(n, rng("book", extra=...), joint["joint_model"])
        # (or simulate_book_paths with T14's inputs). Register book.Pstar, book.L, book.SD_W,
        # book.sum_Pstar and book.cov.{VTI_GLD, VTI_XLK, GLD_XLK} (report/README.md).
        # ==================================================================================
        hedge_stage(run, joint)


# ==========================================================================================
# T16 hedge stage (below the marker)
#
# A. Copula choice: Gaussian against Student-t copula (each fund's t marginal), each fitted on
#    common dates up to 19 Nov 2021 and scored on the last recent_years years; config.toml
#    [book] hedge_joint_model must be the winner. The t copula's nu on the full history, with a block-
#    bootstrap SE; its tail dependence and co-exceedance against the data.
# B. Train (rng("book", extra=1), chosen joint model): the base case (each fund's chosen T14
#    hedge, src.hedge_choice.load_chosen_policy) and two book hedges across the three funds
#    (src.book.BookBand: P = kappa x covariance of one-day dollar moves, kappa on a grid, then two
#    scales on the top eigen-direction; src.book.AnchoredBookBand: each fund's own T14 band plus
#    lam x the correlation off the diagonal). The lowest L_book, unless a candidate with fewer
#    tuned parameters is within simpler_within_se paired SEs ([hedge]'s rule).
# C. Test (rng("book")): unhedged, base case and book hedges under the chosen joint model and
#    each sensitivity model; the book identity P*_book = sum P*_i + gamma sum Cov(W_i, W_j),
#    checked to rounding, with every term's SE.
# D. Stress windows: past contracts traded in 2008 and in Feb to Mar 2020 through the T12
#    harness (src.backtest), each fund with its chosen hedge and no hedge, GJR-GARCH-t refitted
#    quarterly. Every window runs under three holder rules (STRESS_HOLDERS, the table's holder
#    column): base = the frozen LSMC rule (book.stress.<w>.mean_X, worst_X, worst_pct),
#    first_itm = exercise at the first close with I_t < K while alive (src.exercise.
#    FirstInTheMoneyRule), european = exercise only at N. One ending per holder serves the hedged
#    and the unhedged book; only the ending changes, the hedge policies are the same.
#
# Writes: outputs/tables/book_copula_choice, book_hedge_train, book_results, book_report,
#         book_checks, book_stress, book_stress_report (each [_quick].csv)
# Seeds:  book (extra 0 test, extra 1 training), bootstrap (extra 11, nu's SE)
# ==========================================================================================

import math  # noqa: E402
import time  # noqa: E402

from src import backtest as BT  # noqa: E402
from src.config import CONTRACT, PATHS, fund  # noqa: E402
from src.engine import influence_L, run_account  # noqa: E402
from src.exercise import EuropeanRule, FirstInTheMoneyRule, knockout_time, load_frozen_rule  # noqa: E402
from src.hedge_choice import load_chosen_spec  # noqa: E402
from src.lattice import load_target  # noqa: E402
from src.models import fit_gjr  # noqa: E402

QUICK = quick_mode()
GAMMA = float(CONTRACT["gamma"])
P_BOOK = float(SET["premium"])
N_TEST = int(SET["n_paths_quick" if QUICK else "n_paths"])
N_TRAIN = int(SET["n_train_quick" if QUICK else "n_train"])
BATCH = int(SET["batch_paths"])
WITHIN = float(SET["simpler_within_se"])
ZH = float(SET["z_max"])
H_TABLES = {k: f"book_{k}{SUFFIX}" for k in ("copula_choice", "hedge_train", "results", "report",
                                               "checks", "stress", "stress_report")}
MODEL_LABEL = {"gauss_copula_t": "Gaussian copula", "t_copula_t": "t copula",
               "common_date_bootstrap": "common-date bootstrap", "empirical_copula_t": "empirical copula"}


def hsrc(kind: str) -> str:
    return f"outputs/tables/{H_TABLES[kind]}.csv"


def hcheck(rows: list, name: str, value: float, bound: float, passed, criterion: str, note: str = "",
           where: str = "") -> None:
    """passed=None: reported without a pass or fail (quick runs, or no criterion)."""
    rows.append({"where": where, "check": name, "value": value, "bound": bound,
                 "result": "reported" if passed is None else ("pass" if passed else "fail"),
                 "criterion": criterion, "note": note})


# ------------------------------------------------------------------------------------------
# A. copula choice
# ------------------------------------------------------------------------------------------

def _holdout_scores(fit: BK.JointResiduals, hold: BK.JointResiduals) -> dict:
    """Per-day holdout copula log-likelihoods of each candidate fitted on `fit`. Holdout
    pseudo-observations come from each fund's t(nu) CDF (the copula model's marginals), as in
    window_test above."""
    x = np.column_stack([BK.std_t_to_normal_exact(hold.z[:, i], fit.params[f].nu)
                         for i, f in enumerate(fit.funds)])
    u = stats.norm.cdf(x)
    out = {}
    for kind in SET["copula_candidates"]:
        if kind == "gauss_copula_t":
            R = BK.copula_corr(fit.z, SET["corr_estimator"])
            out[kind] = {"ll": BK.gauss_copula_loglik(x, R), "R": R, "nu": np.inf}
        elif kind == "t_copula_t":
            R = BK.copula_corr(fit.z, SET["t_copula_corr_estimator"])
            nu = BK.fit_t_copula_nu(BK.pseudo_obs(fit.z), R)["nu"]
            out[kind] = {"ll": BK.t_copula_loglik(u, R, nu), "R": R, "nu": nu}
        else:
            raise ValueError(f"copula_candidates: {kind!r} is not a parametric copula")
    return out


def copula_choice(run, jr: BK.JointResiduals, checks: list) -> tuple[pd.DataFrame, dict]:
    years = int(SET["recent_years"])
    split = pd.Timestamp(CUTOFF) - pd.DateOffset(years=years)
    fit, hold = jr.between(None, split), jr.between(split, None)
    sc = _holdout_scores(fit, hold)
    base = "gauss_copula_t"
    winner = max(sc, key=lambda k: float(sc[k]["ll"].sum()))
    lags = int(SET["holdout_nw_lags"])
    rows = []
    for kind, v in sc.items():
        d = v["ll"] - sc[base]["ll"]
        se = newey_west_se(d, lags) * hold.m if kind != base else np.nan
        rows.append({"section": "holdout", "model": kind, "fit_first": fit.first_date,
                     "fit_last": fit.last_date, "fit_days": fit.m, "score_first": hold.first_date,
                     "score_last": hold.last_date, "score_days": hold.m,
                     "copula_nu": v["nu"], "value": float(v["ll"].sum()),
                     "diff_vs_gauss": float(d.sum()), "se": se,
                     "z": float(d.sum() / se) if kind != base and se > 0 else np.nan,
                     "pair": "_".join(_upper(v["R"]).round(3).astype(str)),
                     "note": f"holdout copula log-likelihood; se: Newey-West ({lags} lags) of the daily "
                             "difference against the Gaussian copula, times the days; pair: fitted "
                             "VTI_GLD VTI_XLK GLD_XLK correlation; winner" + (" (this row)" if kind == winner else
                                                                         f" {winner}")})
    # full common history: the fitted t copula, in-sample gain, nu with a block-bootstrap SE
    Rk = BK.copula_corr(jr.z, SET["t_copula_corr_estimator"])
    U = BK.pseudo_obs(jr.z)
    tf = BK.fit_t_copula_nu(U, Rk)
    g_ns = float(BK.gauss_copula_loglik(BK.normal_scores(jr.z), BK.copula_corr(jr.z, "normal_scores")).sum())
    nb = int(SET["t_copula_n_boot_quick" if QUICK else "t_copula_n_boot"])
    gen = rng("bootstrap", extra=11)
    nus = []
    for _ in range(nb):
        zb = jr.z[BT.block_indices(jr.m, BLOCK, gen)]
        nus.append(BK.fit_t_copula_nu(BK.pseudo_obs(zb), BK.copula_corr(zb, SET["t_copula_corr_estimator"]))["nu"])
    se_nu = float(np.std(nus, ddof=1))
    run.seed_used("bootstrap", n=nb)
    rows.append({"section": "full_fit", "model": "t_copula_t", "fit_first": jr.first_date,
                 "fit_last": jr.last_date, "fit_days": jr.m, "copula_nu": tf["nu"], "value": tf["loglik"],
                 "diff_vs_gauss": tf["loglik"] - g_ns, "se": se_nu,
                 "pair": "_".join(_upper(Rk).round(3).astype(str)),
                 "note": f"in-sample, full common history; copula_nu by maximum likelihood with the "
                         f"Kendall correlation held; se: SD of nu over {nb} circular block-bootstrap "
                         f"refits ({BLOCK}-day blocks); observed-information SE as if days were "
                         f"independent {tf['se']:.3f}; diff_vs_gauss against the Gaussian copula at the "
                         "normal-scores correlation"})
    taildep = {}
    for (i, j), pair in zip(PAIRS, PAIR_NAMES):
        lam = float(BK.t_copula_tail_dependence(Rk[i, j], tf["nu"]))
        taildep[pair] = lam
        rows.append({"section": "tail_dependence", "model": "t_copula_t", "pair": pair, "copula_nu": tf["nu"],
                     "value": lam, "note": "coefficient of lower (and upper) tail dependence; 0 for the "
                                           "Gaussian copula"})
        for p in LEVELS:
            for tail in ("lower", "opposite"):
                data = float(BK.coexceedance(jr.z, p, tail)[i, j] * jr.m)
                tcop = BK.t_copula_coexceedance(Rk[i, j], tf["nu"], p, tail) * jr.m
                gcop = BK.gauss_copula_coexceedance(BK.copula_corr(jr.z, "normal_scores")[i, j], p, tail) * jr.m
                rows.append({"section": "coexceed", "model": "t_copula_t", "pair": pair, "tail": tail, "p": p,
                             "value": data, "model_value": tcop, "gauss_value": gcop,
                             "note": "days in the tail(s), full common history: value the data; "
                                     "model_value the fitted t copula; gauss_value the Gaussian copula"})
    tab = pd.DataFrame(rows)
    run.save_table(tab, H_TABLES["copula_choice"])
    ok = SET["hedge_joint_model"] == winner
    hcheck(checks, "hedge_joint_model_is_holdout_winner", float(ok), 1.0, ok,
           "config.toml [book] hedge_joint_model names the copula with the higher holdout log-likelihood",
           note=f"winner {winner}; config {SET['hedge_joint_model']}", where="copula")
    hcheck(checks, "t_copula_nu_inside_bounds", tf["nu"], float(SET["t_copula_nu_bounds"][1]),
           not tf["at_bound"], "the t copula's nu is not at a bound of its search")
    hold_row = next(r for r in rows if r["section"] == "holdout" and r["model"] == "t_copula_t")
    S = hsrc("copula_choice")
    run.number("book.copula.holdout_ll_diff", hold_row["diff_vs_gauss"], se=hold_row["se"], fmt=".1f",
               unit="log-likelihood", source=S,
               desc=f"Holdout copula log-likelihood, t copula minus Gaussian copula, both fit to "
                    f"{fit.last_date} and scored on {hold.first_date} to {hold.last_date} (Newey-West SE)")
    run.number("book.copula.t_nu_mle", tf["nu"], se=se_nu, fmt=".1f", unit="", source=S,
               desc="Degrees of freedom of the t copula behind the joint paths, maximum likelihood on "
                    f"{jr.first_date} to {jr.last_date} (block-bootstrap SE)")
    run.number("book.copula.t_ll_gain_mle", tf["loglik"] - g_ns, fmt=".0f", unit="log-likelihood", source=S,
               desc="In-sample copula log-likelihood, fitted t copula minus Gaussian copula, common history")
    run.number("book.copula.taildep.VTI_XLK", taildep["VTI_XLK"], fmt=".2f", unit="", source=S,
               desc="Tail-dependence coefficient of the fitted t copula, VTI-XLK")
    print(tab[["section", "model", "pair", "tail", "p", "copula_nu", "value", "model_value", "diff_vs_gauss",
               "se", "z"]].round(3).to_string(index=False))
    return tab, {"winner": winner, "nu": tf["nu"], "se_nu": se_nu}


# ------------------------------------------------------------------------------------------
# B, C. scoring the book on joint paths
# ------------------------------------------------------------------------------------------

class Book:
    """The forward contract's inputs for every fund: calendar, rate, schedules, GARCH
    parameters, frozen exercise rules, lattice tables, chosen hedges."""

    def __init__(self, run):
        self.cal, self.r, self.q, self.params = BK.forward_inputs()
        self.terms = {f: fund(f) for f in FUNDS}
        self.rules = {f: load_frozen_rule(f) for f in FUNDS}
        self.targets = {f: load_target(f) for f in FUNDS}
        self.specs = {f: load_chosen_spec(f) for f in FUNDS}
        self.base = {f: self.specs[f].policy(self.params[f]) for f in FUNDS}
        self.k_target, self.vol = BK.hedge_target_inputs(self.specs, self.params)
        for f in FUNDS:
            run.param(**{f"{f}_chosen_hedge": self.specs[f].key})


def _batches(n: int):
    done = 0
    while done < n:
        m = min(BATCH, n - done)
        yield m
        done += m


def score(book: Book, model: BK.JointModel, n: int, gen, candidates: dict, label: str, run,
          need_gamma: bool) -> dict:
    """Every candidate on the same joint paths (common random numbers), batch by batch.

    candidates: {name: fn(paths, endings, inputs) -> {fund: H}}. Returns {name: {fund: {W, C,
    C_disc, payoff_disc, gains_disc}}}, plus "_info" with bad draws and the largest |H| found
    at or after tau (must be 0)."""
    out = {c: {f: {k: [] for k in ("W", "C", "C_disc", "payoff_disc", "gains_disc")} for f in FUNDS}
           for c in candidates}
    after_tau = {c: 0.0 for c in candidates}
    n_redrawn = n_draws = 0
    t0 = time.time()
    for m in _batches(n):
        paths, info = BK.simulate_book_paths(m, book.cal, book.r, book.q, book.params, gen, model)
        n_redrawn += info.n_redrawn_vectors
        n_draws += info.n_draws
        ends = {f: book.rules[f].end(paths[f], book.terms[f]["B"], book.terms[f]["K"]) for f in FUNDS}
        inp = BK.book_inputs(paths, ends, book.targets, book.k_target, book.vol, FUNDS, need_gamma=need_gamma)
        for c, fn in candidates.items():
            H = fn(paths, ends, inp)
            for f in FUNDS:
                tm = book.terms[f]
                after = np.arange(paths[f].N + 1)[:, None] >= ends[f].tau[None, :]
                after_tau[c] = max(after_tau[c], float(np.abs(H[f][after]).max(initial=0.0)))
                res = run_account(paths[f], H[f], ends[f], tm["P"], tm["K"], tm["c"])
                for k in out[c][f]:
                    out[c][f][k].append(getattr(res, k))
            del H
        del paths, inp, ends
    for c in out:
        for f in FUNDS:
            for k in out[c][f]:
                out[c][f][k] = np.concatenate(out[c][f][k])
    out["_info"] = {"after_tau": after_tau, "n_redrawn": n_redrawn, "n_draws": n_draws,
                    "seconds": time.time() - t0}
    run.param(**{f"{label}_redrawn_vectors": n_redrawn, f"{label}_seconds": round(time.time() - t0, 1)})
    return out


def _L(W: np.ndarray) -> float:
    return float(-W.mean() + 0.5 * GAMMA * np.var(W, ddof=1))


def _se(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1) / math.sqrt(len(x)))


def book_summary(acc: dict) -> dict:
    """The book's statistics from per-fund per-path results, each with a delta-method SE, and
    the identity P*_book = sum P*_i + gamma sum_{i<j} Cov(W_i, W_j) (ddof 1 throughout)."""
    W = {f: acc[f]["W"] for f in FUNDS}
    Wb = sum(W.values())
    n = len(Wb)
    var = float(np.var(Wb, ddof=1))
    sd = math.sqrt(var)
    d = Wb - Wb.mean()
    out = {"n_paths": n, "E_W": float(Wb.mean()), "se_E_W": _se(Wb), "SD_W": sd,
           "se_SD_W": _se((d * d - var) / (2 * sd)), "L": _L(Wb), "se_L": _se(influence_L(Wb, GAMMA))}
    out["Pstar"], out["se_Pstar"] = out["L"] + P_BOOK, out["se_L"]
    C = sum(acc[f]["C"] for f in FUNDS)
    Cd = sum(acc[f]["C_disc"] for f in FUNDS)
    pay = sum(acc[f]["payoff_disc"] for f in FUNDS)
    out.update({"E_C": float(C.mean()), "se_E_C": _se(C), "E_C_disc": float(Cd.mean()),
                "Pstar_payoff": float(pay.mean()), "Pstar_costs": float(Cd.mean()), "Pstar_risk": 0.5 * GAMMA * var})
    infl_sum = np.zeros(n)
    for f in FUNDS:
        P_f = float(fund(f)["P"])
        out[f"Pstar_{f}"] = _L(W[f]) + P_f
        out[f"se_Pstar_{f}"] = _se(influence_L(W[f], GAMMA))
        out[f"SD_W_{f}"] = float(np.std(W[f], ddof=1))
        g = acc[f]["gains_disc"]
        out[f"E_gains_{f}"], out[f"se_E_gains_{f}"] = float(g.mean()), _se(g)
        out[f"payoff_{f}"], out[f"se_payoff_{f}"] = float(acc[f]["payoff_disc"].mean()), _se(acc[f]["payoff_disc"])
        out[f"E_C_{f}"] = float(acc[f]["C"].mean())
        infl_sum += influence_L(W[f], GAMMA)
    out["sum_Pstar"] = sum(out[f"Pstar_{f}"] for f in FUNDS)
    out["se_sum_Pstar"] = _se(infl_sum)
    infl_gap = np.zeros(n)
    for (i, j), pair in zip(PAIRS, PAIR_NAMES):
        a, b = W[FUNDS[i]], W[FUNDS[j]]
        cov = float(np.cov(a, b, ddof=1)[0, 1])
        prod = (a - a.mean()) * (b - b.mean()) - cov
        out[f"cov_{pair}"] = GAMMA * cov
        out[f"se_cov_{pair}"] = GAMMA * _se(prod)
        out[f"corrW_{pair}"] = float(np.corrcoef(a, b)[0, 1])
        infl_gap += GAMMA * prod
    out["gap"] = out["Pstar"] - out["sum_Pstar"]
    out["se_gap"] = _se(infl_gap)
    out["identity_err"] = out["gap"] - sum(out[f"cov_{p}"] for p in PAIR_NAMES)
    return out


def paired(a: dict, b: dict) -> tuple[float, float]:
    """L_book(a) - L_book(b) on the same paths and its paired SE."""
    Wa = sum(a[f]["W"] for f in FUNDS)
    Wb = sum(b[f]["W"] for f in FUNDS)
    return _L(Wa) - _L(Wb), _se(influence_L(Wa, GAMMA) - influence_L(Wb, GAMMA))


def _cand_base(book: Book):
    return lambda paths, ends, inp: {f: book.base[f].positions(paths[f], ends[f], book.targets[f]) for f in FUNDS}


def _cand_unhedged(paths, ends, inp):
    return {f: np.zeros_like(paths[f].I) for f in FUNDS}


def _cand_cov(book: Book, corr, scales):
    pol = BK.BookBand(FUNDS, corr, scales, book.k_target, book.vol)
    return lambda paths, ends, inp: pol.positions_from(inp)


def _cand_anch(book: Book, corr, lam):
    pol = BK.AnchoredBookBand(FUNDS, corr, lam, book.k_target, book.vol, book.specs)
    return lambda paths, ends, inp: pol.positions_from(inp)


def _key_cov(s) -> str:
    return (f"book_band kappa={s:g}" if np.ndim(s) == 0 else f"book_band kappa_top={s[0]:g} kappa_rest={s[1]:g}")


def _key_anch(lam) -> str:
    return f"book_band_anchored lam={lam:g}"


def train_stage(run, book: Book, model: BK.JointModel, checks: list) -> tuple[pd.DataFrame, dict]:
    corr = model.corr
    scales = [float(x) for x in SET["hedge_scales"]]
    lams = [float(x) for x in SET["hedge_lams"]]
    meta = {"base": ("base", 0, np.nan, np.nan, np.nan)}
    cands = {"base": _cand_base(book)}
    for s in scales:
        cands[_key_cov(s)] = _cand_cov(book, corr, s)
        meta[_key_cov(s)] = ("covariance", 1, s, s, np.nan)
    for lam in lams:
        cands[_key_anch(lam)] = _cand_anch(book, corr, lam)
        meta[_key_anch(lam)] = ("anchored", 1, np.nan, np.nan, lam)
    res = score(book, model, N_TRAIN, rng("book", extra=1), cands, "train1", run, need_gamma=True)
    info1 = res.pop("_info")
    best_k = min(scales, key=lambda s: _L(sum(res[_key_cov(s)][f]["W"] for f in FUNDS)))
    two = {}
    for a in SET["hedge_two_scale_factors"]:
        for b in SET["hedge_two_scale_factors"]:
            if a == b:                      # equal factors repeat a single scale
                continue
            sc = (best_k * float(a), best_k * float(b))
            two[_key_cov(sc)] = _cand_cov(book, corr, sc)
            meta[_key_cov(sc)] = ("covariance_two_scale", 2, sc[0], sc[1], np.nan)
    two["base"] = cands["base"]                      # same paths again: the paired reference
    res2 = score(book, model, N_TRAIN, rng("book", extra=1), two, "train2", run, need_gamma=False)
    info2 = res2.pop("_info")
    gap = max(np.max(np.abs(res2["base"][f]["W"] - res["base"][f]["W"])) for f in FUNDS)
    hcheck(checks, "train_paths_reproduced", gap, 0.0, gap == 0.0,
           "the second training pass sees the same paths (base-case W identical)", where="train")
    res2.pop("base")
    res.update(res2)
    run.seed_used("book", n=N_TRAIN)

    Ls = {c: _L(sum(res[c][f]["W"] for f in FUNDS)) for c in res}
    lowest = min(Ls, key=Ls.get)
    rows = []
    for c in res:
        d_low, se_low = paired(res[c], res[lowest])
        d_base, se_base = paired(res[c], res["base"])
        s = book_summary(res[c])
        fam, npar, k1, k2, lam = meta[c]
        rows.append({"candidate": c, "family": fam, "n_tuned_extra": npar, "kappa_top": k1, "kappa_rest": k2,
                     "lam": lam, "n_paths": s["n_paths"], "E_C": s["E_C"], "SD_W": s["SD_W"], "E_W": s["E_W"],
                     "L": s["L"], "se_L": s["se_L"], "Pstar": s["Pstar"],
                     "dL_vs_base": d_base, "se_dL_vs_base": se_base, "dL_vs_lowest": d_low,
                     "se_dL_vs_lowest": se_low, "within_rule": d_low <= WITHIN * se_low,
                     "max_H_after_tau": info1["after_tau"].get(c, info2["after_tau"].get(c, np.nan))})
    tab = pd.DataFrame(rows)
    elig = tab[tab["within_rule"]]
    chosen = elig.sort_values(["n_tuned_extra", "L"]).iloc[0]["candidate"]
    hedges = tab[tab["family"] != "base"]
    best_hedge = hedges.loc[hedges["L"].idxmin(), "candidate"]
    best_cov = hedges[hedges["family"].str.startswith("covariance")].sort_values("L").iloc[0]["candidate"]
    best_anch = hedges[hedges["family"] == "anchored"].sort_values("L").iloc[0]["candidate"]
    tab["chosen"] = tab["candidate"] == chosen
    tab["best_book_hedge"] = tab["candidate"] == best_hedge
    tab.insert(0, "joint_model", model.kind)
    run.save_table(tab, H_TABLES["hedge_train"])
    # grid ends
    for c, grid, col in ((best_cov, scales, "kappa_top"), (best_anch, lams, "lam")):
        v = float(tab.loc[tab["candidate"] == c, col].iloc[0])
        end = np.isclose(v, max(grid)) or np.isclose(v, min(grid))
        hcheck(checks, f"best_inside_grid: {c}", float(end), 0.0, None,
               "reported: the family's best parameter is not at the end of its grid", note="at end" if end else "",
               where="train")
    hcheck(checks, "two_scale_best_kappa", best_k, max(scales), None,
           "reported: the single-scale kappa the two-scale grid is centred on", where="train")
    print(tab[["candidate", "L", "dL_vs_base", "se_dL_vs_base", "E_C", "SD_W", "within_rule"]]
          .round(4).to_string(index=False))
    print(f"chosen on training paths: {chosen}; best book hedge {best_hedge}")
    spec_of = {c: meta[c] for c in tab["candidate"]}
    return tab, {"chosen": chosen, "best_hedge": best_hedge, "best_cov": best_cov, "best_anch": best_anch,
                 "meta": spec_of}


def _cand_from_key(book: Book, corr, key: str, meta: dict):
    fam, _, k1, k2, lam = meta[key]
    if fam == "base":
        return _cand_base(book)
    if fam == "covariance":
        return _cand_cov(book, corr, k1)
    if fam == "covariance_two_scale":
        return _cand_cov(book, corr, (k1, k2))
    return _cand_anch(book, corr, lam)


def test_stage(run, book: Book, models: dict, tr: dict, checks: list) -> tuple[pd.DataFrame, dict]:
    rows, keep = [], {}
    names = ["unhedged", "base"] + list(dict.fromkeys([tr["best_hedge"], tr["best_cov"], tr["best_anch"],
                                                      tr["chosen"]]))
    names = list(dict.fromkeys(names))
    for mlabel, model in models.items():
        cands = {}
        for c in names:
            cands[c] = _cand_unhedged if c == "unhedged" else _cand_from_key(book, model.corr, c, tr["meta"])
        res = score(book, model, N_TEST, rng("book"), cands, f"test_{model.kind}", run, need_gamma=True)
        info = res.pop("_info")
        for c in names:
            s = book_summary(res[c])
            d, se = paired(res[c], res["base"])
            rows.append({"joint_model": model.kind, "role": mlabel, "candidate": c,
                         "chosen_on_train": c == tr["chosen"], "best_book_hedge": c == tr["best_hedge"],
                         **s, "dL_vs_base": d, "se_dL_vs_base": se,
                         "max_C": max(float(res[c][f]["C"].max()) for f in FUNDS),
                         "max_H_after_tau": info["after_tau"][c], "redrawn_vectors": info["n_redrawn"],
                         "draws": info["n_draws"]})
        # later steps need only the base case's book X (stress percentiles), for the base model
        keep[model.kind] = sum(res["base"][f]["W"] for f in FUNDS) - P_BOOK
        del res
        print(f"{model.kind}: {info['seconds']:.0f} s; " + "; ".join(
            f"{r['candidate']} P*_book {r['Pstar']:.3f} ({r['se_Pstar']:.3f})" for r in rows[-len(names):]), flush=True)
    run.seed_used("book", n=N_TEST)
    tab = pd.DataFrame(rows)
    run.save_table(tab, H_TABLES["results"])
    return tab, keep


def ref_number(script: str, key: str) -> tuple[float, float] | None:
    path = PATHS["numbers"] / f"{script}{SUFFIX}.csv"
    if not path.exists():
        return None
    tab = pd.read_csv(path).set_index("key")
    if key not in tab.index:
        return None
    se = tab.loc[key, "se"]
    return float(tab.loc[key, "value"]), (float(se) if pd.notna(se) else 0.0)


def test_checks(tab: pd.DataFrame, chosen_kind: str, checks: list) -> None:
    for _, r in tab.iterrows():
        w = f"{r['joint_model']}: {r['candidate']}"
        hcheck(checks, "book_identity", abs(r["identity_err"]), 1e-9, abs(r["identity_err"]) <= 1e-9,
               "|P*_book - sum P*_i - gamma sum Cov(W_i, W_j)|", where=w)
        hcheck(checks, "H_zero_from_tau", r["max_H_after_tau"], 0.0, r["max_H_after_tau"] == 0.0,
               "largest |H_i[t]| at t >= tau_i", where=w)
        for f in FUNDS:
            z = r[f"E_gains_{f}"] / r[f"se_E_gains_{f}"] if r[f"se_E_gains_{f}"] > 0 else 0.0
            hcheck(checks, f"gains_zero_{f}", z, ZH, None if QUICK else abs(z) <= ZH,
                   "mean discounted hedging gains / SE (drift condition)", where=w,
                   note=f"{r[f'E_gains_{f}']:+.4f} ({r[f'se_E_gains_{f}']:.4f})")
        if r["candidate"] == "unhedged":
            hcheck(checks, "unhedged_costs_zero", r["max_C"], 0.0, r["max_C"] == 0.0,
                   "the unhedged book pays no costs", where=w)
        if r["candidate"] == "base":
            n_bad = r["redrawn_vectors"] / r["draws"]
            hcheck(checks, "redrawn_share", n_bad, 1e-4, None if QUICK else n_bad <= 1e-4,
                   "share of innovation vectors redrawn because a level would be <= 0", where=r["joint_model"])
    # the copula models' marginals are T5's single-fund law, so each fund's numbers must match
    # 06 and 07 within Monte Carlo error (independent paths)
    for kind in tab["joint_model"].unique():
        if kind not in ("gauss_copula_t", "t_copula_t"):
            continue
        sub = tab[tab["joint_model"] == kind].set_index("candidate")
        for f in FUNDS:
            for cand, script, key, col in (("base", "07_hedge_selection", f"{f}.hedged.Pstar", f"Pstar_{f}"),
                                           ("unhedged", "07_hedge_selection", f"{f}.unhedged.Pstar", f"Pstar_{f}"),
                                           ("unhedged", "06_exercise_rule", f"{f}.exercise.value_lsmc", f"payoff_{f}")):
                ref = ref_number(script, key)
                if ref is None:
                    continue
                se_col = "se_" + col
                v, se = float(sub.loc[cand, col]), float(sub.loc[cand, se_col])
                z = (v - ref[0]) / math.hypot(se, ref[1]) if math.hypot(se, ref[1]) > 0 else 0.0
                hcheck(checks, f"matches_{key}", z, ZH, None if QUICK else abs(z) <= ZH,
                       f"{cand}: {col} on joint paths against {script}'s {key}, in SEs of the difference "
                       "(independent paths)", where=kind, note=f"{v:.4f} vs {ref[0]:.4f}")


def register_book(run, tab: pd.DataFrame, tr: dict, chosen_kind: str, copula: dict) -> None:
    S = hsrc("results")
    sub = tab[tab["joint_model"] == chosen_kind].set_index("candidate")
    b, u, h = sub.loc["base"], sub.loc["unhedged"], sub.loc[tr["best_hedge"]]
    lab = f"{MODEL_LABEL[chosen_kind]}, {N_TEST:,} test paths"

    def num(key, value, desc, se=None, fmt=".2f", unit="USD"):
        run.number(key, value, se=se, fmt=fmt, unit=unit, source=S, desc=desc)

    num("book.Pstar", b["Pstar"], f"P*_book, each fund with its chosen T14 hedge, {lab}", se=b["se_Pstar"])
    num("book.L", b["L"], f"L_book = P*_book - 12.67, base case, {lab}", se=b["se_L"])
    num("book.SD_W", b["SD_W"], f"SD(W_book), base case, {lab}", se=b["se_SD_W"])
    num("book.E_W", b["E_W"], f"E[W_book], base case, {lab}", se=b["se_E_W"])
    num("book.E_C", b["E_C"], f"E[C] summed over the three funds (undiscounted), base case, {lab}", se=b["se_E_C"])
    num("book.sum_Pstar", b["sum_Pstar"], f"Sum of the three P*_i on the same joint paths, base case, {lab}",
        se=b["se_sum_Pstar"])
    num("book.gap", b["gap"], f"P*_book minus the sum of the P*_i, base case, {lab}", se=b["se_gap"])
    for p in PAIR_NAMES:
        num(f"book.cov.{p}", b[f"cov_{p}"], f"gamma Cov(W_i, W_j), {p.replace('_', '-')}, base case, {lab}",
            se=b[f"se_cov_{p}"])
        num(f"book.corrW.{p}", b[f"corrW_{p}"], f"Correlation of W_i and W_j, {p.replace('_', '-')}, base case, {lab}",
            fmt=".2f", unit="")
    num("book.unhedged.Pstar", u["Pstar"], f"P*_book, no hedge in any fund, {lab}", se=u["se_Pstar"])
    num("book.unhedged.gap", u["gap"], f"P*_book minus the sum of the P*_i, no hedge, {lab}", se=u["se_gap"])
    num("book.unhedged.SD_W", u["SD_W"], f"SD(W_book), no hedge, {lab}", se=u["se_SD_W"])
    num("book.hedge.Pstar", h["Pstar"], f"P*_book under the book hedge across the three funds "
        f"({tr['best_hedge']}, tuned on training paths), {lab}", se=h["se_Pstar"])
    num("book.hedge.SD_W", h["SD_W"], f"SD(W_book), book hedge, {lab}", se=h["se_SD_W"])
    num("book.hedge.E_C", h["E_C"], f"E[C] summed over the funds, book hedge, {lab}", se=h["se_E_C"])
    num("book.hedge.gap", h["gap"], f"P*_book minus the sum of the P*_i, book hedge, {lab}", se=h["se_gap"])
    num("book.hedge.dL_vs_base", h["dL_vs_base"], f"L_book of the book hedge minus the base case's, paired SE, {lab}",
        se=h["se_dL_vs_base"], fmt=".3f")
    for key, c in (("book.hedge_cov.dL_vs_base", tr["best_cov"]), ("book.hedge_anchored.dL_vs_base", tr["best_anch"])):
        r = sub.loc[c]
        num(key, r["dL_vs_base"], f"L_book of {c} (best of its family on training paths) minus the base case's, "
            f"paired SE, {lab}", se=r["se_dL_vs_base"], fmt=".3f")
    meta = tr["meta"][tr["best_hedge"]]
    if meta[0] == "anchored":
        num("book.hedge.lam", meta[4], "Weight lam on the correlation in the anchored book hedge's penalty",
            fmt=".2f", unit="")
    else:
        num("book.hedge.kappa", meta[2], "Scale kappa of the covariance book hedge's penalty (top direction)",
            fmt=".2f", unit="")
    run.number("book.premium_minus_Pstar", P_BOOK - b["Pstar"], se=b["se_Pstar"], fmt=".2f", unit="USD", source=S,
               desc=f"12.67 minus P*_book, base case, {lab} (negative: the premium falls short)")
    for kind in tab["joint_model"].unique():
        if kind == chosen_kind:
            continue
        s2 = tab[tab["joint_model"] == kind].set_index("candidate")
        tag = {"gauss_copula_t": "gauss", "common_date_bootstrap": "bootstrap",
               "t_copula_t": "tcopula", "empirical_copula_t": "empirical"}[kind]
        for c, sfx in (("base", ""), (tr["best_hedge"], "_hedge"), ("unhedged", "_unhedged")):
            r = s2.loc[c]
            num(f"book.sens.{tag}.Pstar{sfx}", r["Pstar"], f"P*_book, {c}, {MODEL_LABEL[kind]}, "
                f"{N_TEST:,} paths", se=r["se_Pstar"])
        r = s2.loc["base"]
        num(f"book.sens.{tag}.sum_Pstar", r["sum_Pstar"], f"Sum of P*_i, base case, {MODEL_LABEL[kind]}",
            se=r["se_sum_Pstar"])
        num(f"book.sens.{tag}.gap", r["gap"], f"P*_book minus the sum of P*_i, base case, {MODEL_LABEL[kind]}",
            se=r["se_gap"])
    run.number("book.n_paths_test", N_TEST, fmt=".0f", unit="paths", source=S,
               desc="Joint test paths behind each reported book number, per joint model")
    run.number("book.n_paths_train", N_TRAIN, fmt=".0f", unit="paths", source=hsrc("hedge_train"),
               desc="Joint training paths on which the book hedge is tuned")


def report_table(run, tab: pd.DataFrame, chosen_kind: str, tr: dict) -> None:
    """Printable: one row per joint model and hedge; no commas inside cells."""
    rows = []
    order = [chosen_kind] + [k for k in tab["joint_model"].unique() if k != chosen_kind]
    labels = {"unhedged": "No hedge", "base": "Each fund its own T14 hedge"}
    for kind in order:
        for _, r in tab[tab["joint_model"] == kind].iterrows():
            c = r["candidate"]
            lab = labels.get(c, "Book hedge " + c.replace("book_band_anchored lam=", "anchored lam ")
                             .replace("book_band ", "covariance ").replace("kappa_top=", "kappa top ")
                             .replace("kappa_rest=", "rest ").replace("kappa=", "kappa "))
            if c == tr["chosen"]:
                lab += " [rule]"
            rows.append({"Joint model": MODEL_LABEL[kind] + (" (base)" if kind == chosen_kind else ""),
                         "Hedge": lab, "P*_book (SE)": f"{r['Pstar']:.2f} ({r['se_Pstar']:.2f})",
                         "Sum of P*_i": f"{r['sum_Pstar']:.2f}", "Gap (SE)": f"{r['gap']:.2f} ({r['se_gap']:.2f})",
                         "SD(W_book)": f"{r['SD_W']:.2f}", "E[C]": f"{r['E_C']:.2f}",
                         "L minus base (SE)": "0" if c == "base" else f"{r['dL_vs_base']:+.3f} ({r['se_dL_vs_base']:.3f})"})
    run.save_table(pd.DataFrame(rows), H_TABLES["report"])


# ------------------------------------------------------------------------------------------
# D. stress windows through the T12 harness
# ------------------------------------------------------------------------------------------

def _params_for(f: str, cache: dict):
    df = load_fund_returns(f)

    def get(t0):
        d = BT.refit_dates(f, np.array([t0], dtype="datetime64[D]"))[0]
        if d not in cache:
            r = df[df.index <= pd.Timestamp(d)]
            cache[d] = fit_gjr(r, asym=True, dist="t").params
        return cache[d]
    return get


def load_fund_returns(f: str) -> pd.Series:
    from src.data import load_fund
    w = CFG["returns"]["window"][f]
    if w != "full":
        raise ValueError(f"stress refits assume the full-history window; {f} uses {w}")
    df = load_fund(f)
    return df.set_index("date")["total_ret"].dropna()


# The holder rules each stress window runs under. "base" is the frozen LSMC rule (06), the rule
# behind every other number; the other two bracket it. Each ends a contract once, and the same
# ending serves the chosen hedges and no hedge (AGENTS.md, Hard rules).
STRESS_HOLDERS = {
    "base": "frozen LSMC",
    "first_itm": "first in the money",
    "european": "European",
}
STRESS_COMPARE = ["mean_X_book", "min_X_book", "max_X_book", "worst_model_percentile",
                  "share_below_model_1pct"] + [f"{k}_{f}" for f in FUNDS for k in
                                               ("mean_X", "min_X", "mean_payoff", "mean_gains", "mean_costs",
                                                "knocked_out", "exercised")]


def _stress_rule(book: Book, holder: str, f: str):
    if holder == "base":
        return book.rules[f]
    if holder == "first_itm":
        return FirstInTheMoneyRule()
    if holder == "european":
        return EuropeanRule()
    raise ValueError(f"unknown holder {holder!r}")


def _holder_violations(holder: str, paths, ending, B: float, K: float) -> int:
    """Contracts whose ending breaks the holder's definition (0 expected). first_itm: every
    exercise pays K - I_tau > 0 and no alive close before tau was in the money; european: every
    exercise is at N; both: tau is the knock-out close wherever the barrier came first."""
    I, N = paths.I, paths.N
    cols = np.arange(paths.n)
    ko = knockout_time(I, B)
    bad = (ending.knocked_out & (ending.tau != ko)) | ((ko <= N) & (ending.tau > ko))
    if holder == "first_itm":
        bad |= ending.exercised & ~(I[ending.tau, cols] < K)
        t = np.arange(N + 1)[:, None]
        early_itm = ((t >= 1) & (t < ending.tau[None, :]) & (I < K)).any(axis=0)
        bad |= early_itm
    elif holder == "european":
        bad |= ending.exercised & (ending.tau != N)
    return int(bad.sum())


def _previous_base_rows() -> tuple[pd.DataFrame | None, bool]:
    """The stress table already on disk, if any, and whether it predates the holder column
    (written before the holder bracket was added, 8 Dec 2026)."""
    path = PATHS["tables"] / f"{H_TABLES['stress']}.csv"
    if not path.exists():
        return None, False
    prev = pd.read_csv(path)
    legacy = "holder" not in prev.columns
    if not legacy:
        prev = prev[prev["holder"] == "base"]
    return prev, legacy


def stress_stage(run, book: Book, Xb_model: np.ndarray, checks: list) -> pd.DataFrame:
    full, pretty = [], []
    caches = {f: {} for f in FUNDS}
    q01 = float(np.quantile(Xb_model, 0.01))
    prev, prev_legacy = _previous_base_rows()
    for w in SET["stress_windows"]:
        lo, hi = np.datetime64(w["start"], "D"), np.datetime64(w["end"], "D")
        dates = None
        for f in FUNDS:
            td = BT.past_trade_dates(f)
            td = td[(td >= lo) & (td <= hi)]
            dates = td if dates is None else np.intersect1d(dates, td)
        per = {h: ({}, {}) for h in STRESS_HOLDERS}         # holder -> (chosen hedges, no hedge)
        info, viol = {}, {h: {} for h in STRESS_HOLDERS}
        for f in FUNDS:
            cs = BT.build_contracts(f, dates)
            cs = BT.attach_sigma(cs, _params_for(f, caches[f]))
            tm = book.terms[f]
            target, spec = book.targets[f], book.specs[f]
            refit = BT.refit_dates(f, cs.trade_dates)
            for holder in STRESS_HOLDERS:
                ending = _stress_rule(book, holder, f).end(cs.paths, tm["B"], tm["K"])
                viol[holder][f] = _holder_violations(holder, cs.paths, ending, tm["B"], tm["K"])
                H = np.zeros_like(cs.paths.I)
                for d in np.unique(refit):
                    cols = np.flatnonzero(refit == d)
                    sub = cs.subset(cols)
                    pol = spec.policy(caches[f][d])
                    end_sub = type(ending)(ending.tau[cols], ending.knocked_out[cols], ending.exercised[cols])
                    H[:, cols] = pol.positions(sub.paths, end_sub, target)
                per[holder][0][f] = BT.evaluate(cs, H, ending, tm["P"], tm["K"], tm["c"])
                per[holder][1][f] = BT.evaluate(cs, np.zeros_like(H), ending, tm["P"], tm["K"], tm["c"])
            info[f] = {"in_sample": bool(cs.info["in_sample"].any()), "refits": len(np.unique(refit)),
                       "persistence": max(p.alpha + p.asym / 2 + p.beta for d0, p in caches[f].items()
                                          if d0 in set(refit))}
        for holder, holder_label in STRESS_HOLDERS.items():
            for pol_name, tabs in (("chosen hedges", per[holder][0]), ("no hedge", per[holder][1])):
                X = {f: tabs[f]["X"].to_numpy() for f in FUNDS}
                Xb = sum(X.values())
                j = int(np.argmin(Xb))
                pct = float(np.mean(Xb_model <= Xb[j]))
                row = {"window": w["name"], "holder": holder, "hedge": pol_name, "first_trade": str(dates[0]),
                       "last_trade": str(dates[-1]),
                       "contracts": len(dates), "mean_X_book": float(Xb.mean()), "min_X_book": float(Xb.min()),
                       "max_X_book": float(Xb.max()), "worst_trade_date": str(dates[j]),
                       "worst_model_percentile": pct, "share_below_model_1pct": float(np.mean(Xb <= q01)),
                       "model_1pct_X_book": q01}
                for f in FUNDS:
                    t = tabs[f]
                    row.update({f"mean_X_{f}": float(t["X"].mean()), f"min_X_{f}": float(t["X"].min()),
                                f"mean_payoff_{f}": float(t["payoff_disc"].mean()),
                                f"mean_gains_{f}": float(t["gains_disc"].mean()),
                                f"mean_costs_{f}": float(t["C_disc"].mean()),
                                f"knocked_out_{f}": float(t["knocked_out"].mean()),
                                f"exercised_{f}": float(t["exercised"].mean()),
                                f"refits_{f}": info[f]["refits"], f"max_persistence_{f}": info[f]["persistence"]})
                row["exercised_book"] = float(np.mean(np.concatenate([tabs[f]["exercised"].to_numpy()
                                                                      for f in FUNDS])))
                full.append(row)
                pretty.append({"Window": f"{w['name']} ({len(dates)} trade dates)", "Holder": holder_label,
                               "Hedge": pol_name,
                               "Mean X book": f"{Xb.mean():.2f}", "Worst X book": f"{Xb.min():.2f}",
                               "Best X book": f"{Xb.max():.2f}",
                               "Mean X VTI / GLD / XLK": " / ".join(f"{X[f].mean():.2f}" for f in FUNDS),
                               "Model share at or below worst": f"{100 * pct:.2f}%",
                               "Exercised VTI / GLD / XLK": " / ".join(f"{100 * tabs[f]['exercised'].mean():.0f}%"
                                                                      for f in FUNDS),
                               "Knocked out VTI / GLD / XLK": " / ".join(f"{100 * tabs[f]['knocked_out'].mean():.0f}%"
                                                                        for f in FUNDS)})
        for f in FUNDS:
            hcheck(checks, f"stress_out_of_sample_params_{f}", float(info[f]["in_sample"]), 0.0,
                   not info[f]["in_sample"], "GJR-GARCH-t parameters fitted on data up to each trade date",
                   where=w["name"])
        for holder in STRESS_HOLDERS:
            for f in FUNDS:
                n_bad = viol[holder][f]
                hcheck(checks, f"stress_holder_{holder}_ending_{f}", float(n_bad), 0.0, n_bad == 0,
                       "contracts whose ending breaks the holder rule's definition (knock-out at the first "
                       "close at or above B; first_itm: exercised at the first alive close below K; "
                       "european: exercised only at N)", where=w["name"])
    tab = pd.DataFrame(full)
    # the base-holder rows against the table written before the holder bracket (8 Dec 2026):
    # identical inputs must give identical rows; once the table carries the holder column the
    # difference is only reported, since a later change upstream may move it legitimately
    if prev is not None:
        diffs = []
        for _, r in tab[tab["holder"] == "base"].iterrows():
            m = prev[(prev["window"] == r["window"]) & (prev["hedge"] == r["hedge"])]
            if len(m) != 1:
                diffs.append(np.inf)
                continue
            diffs += [abs(float(r[c]) - float(m.iloc[0][c])) for c in STRESS_COMPARE if c in m.columns]
        dmax = float(max(diffs)) if diffs else float("nan")
        hcheck(checks, "stress_base_rows_match_previous_table", dmax, 1e-9,
               (dmax <= 1e-9) if prev_legacy else None,
               "largest absolute difference of the base-holder rows from the table on disk before this run "
               "(pass or fail only against the table written before the holder column existed)")
    note = ("Holder: each window is run under three exercise rules and the same ending is used for the chosen "
            "hedges and for no hedge. frozen LSMC (base) is the rule 06_exercise_rule.py fitted on the 2026 model "
            "(data to 19 Nov 2026) and behind every other number; first in the money exercises at the first close "
            "with I_t < K while alive; European exercises only at N if in the money. Every holder is knocked out "
            "at the first close with I_t >= B. In-sample elements: the base exercise rule and the hedge "
            "parameters were fitted on the 2026 model and the delta table uses the 2026 calendar rate and "
            "distributions. Out of sample: GJR-GARCH-t refitted at the last quarter end on or before each trade "
            "date. X = W - P per contract in USD with W discounted at DTB3; contracts in a window overlap so "
            "they are close to one outcome and carry no standard error. Model share at or below worst: share "
            "of the model's X_book (hedge_joint_model base case on the test paths with the frozen LSMC rule "
            "for every holder row) at or below the worst realized X_book. X excludes the premium: the premium "
            "covered a contract when X >= -P")
    tab["note"] = note
    run.save_table(tab, H_TABLES["stress"])
    pr = pd.DataFrame(pretty)
    assert not pr.astype(str).apply(lambda c: c.str.contains(",")).any().any(), "commas in the printable table"
    run.save_table(pr, H_TABLES["stress_report"])
    run.note(note)
    S = hsrc("stress")
    for r in full:
        tag = "2008" if r["window"].startswith("2008") else "2020"
        span = f"past contracts traded {r['first_trade']} to {r['last_trade']} ({r['contracts']})"
        holder, label = r["holder"], STRESS_HOLDERS[r["holder"]]
        if r["hedge"] == "chosen hedges" and holder == "base":
            run.number(f"book.stress.{tag}.mean_X", r["mean_X_book"], fmt=".2f", unit="USD", source=S,
                       desc=f"Mean realized X of the book, {span}, each fund with its chosen hedge, "
                            f"frozen LSMC exercise rule (overlapping contracts: no SE)")
            run.number(f"book.stress.{tag}.worst_X", r["min_X_book"], fmt=".2f", unit="USD", source=S,
                       desc=f"Worst realized X of the book among those contracts (traded {r['worst_trade_date']})")
            run.number(f"book.stress.{tag}.worst_pct", 100 * r["worst_model_percentile"], fmt=".2f",
                       unit="percent", source=S,
                       desc="Percentile of that worst X in the model's distribution of X_book (base case)")
        elif r["hedge"] == "chosen hedges":
            run.number(f"book.stress.{tag}.mean_X_{holder}", r["mean_X_book"], fmt=".2f", unit="USD", source=S,
                       desc=f"Mean realized X of the book, {span}, each fund with its chosen hedge, holder "
                            f"rule {label} (overlapping contracts: no SE)")
            run.number(f"book.stress.{tag}.worst_X_{holder}", r["min_X_book"], fmt=".2f", unit="USD", source=S,
                       desc=f"Worst realized X of the book with the chosen hedges, holder rule {label} "
                            f"(traded {r['worst_trade_date']}; overlapping contracts: no SE)")
        else:
            run.number(f"book.stress.{tag}.mean_X_unhedged_{holder}", r["mean_X_book"], fmt=".2f", unit="USD",
                       source=S, desc=f"Mean realized X of the unhedged book, {span}, holder rule {label} "
                                      f"(overlapping contracts: no SE)")
            run.number(f"book.stress.{tag}.worst_X_unhedged_{holder}", r["min_X_book"], fmt=".2f", unit="USD",
                       source=S, desc=f"Worst realized X of the unhedged book, holder rule {label} "
                                      f"(traded {r['worst_trade_date']}; overlapping contracts: no SE)")
            run.number(f"book.stress.{tag}.exercised_share_{holder}", 100 * r["exercised_book"], fmt=".0f",
                       unit="percent", source=S,
                       desc=f"Share of the {3 * r['contracts']} past contracts (three funds, {span}) exercised "
                            f"under holder rule {label}; the rest knocked out or ended out of the money")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(pr.to_string(index=False))
    return tab


# ------------------------------------------------------------------------------------------

def hedge_stage(run, joint: dict) -> None:
    t_start = time.time()
    checks: list = []
    run.param(book_hedge={k: SET[k] for k in ("n_paths", "n_train", "batch_paths", "hedge_scales",
                                              "hedge_two_scale_factors", "hedge_lams", "simpler_within_se",
                                              "sensitivity_models", "copula_candidates",
                                              "hedge_joint_model")},
              book_n_test=N_TEST, book_n_train=N_TRAIN)
    _, cop = copula_choice(run, joint["residuals"], checks)
    chosen_kind = SET["hedge_joint_model"]
    book = Book(run)
    models = {"base": BK.fit_joint_model(chosen_kind)}
    for k in SET["sensitivity_models"]:
        if k != chosen_kind:
            models[f"sensitivity: {k}"] = BK.fit_joint_model(k)
    _, tr = train_stage(run, book, models["base"], checks)
    tab, keep = test_stage(run, book, models, tr, checks)
    test_checks(tab, chosen_kind, checks)
    register_book(run, tab, tr, chosen_kind, cop)
    report_table(run, tab, chosen_kind, tr)
    Xb_model = keep[chosen_kind]
    del keep
    stress_stage(run, book, Xb_model, checks)
    ck = pd.DataFrame(checks)
    run.save_table(ck, H_TABLES["checks"])
    run.param(hedge_stage_seconds=round(time.time() - t_start, 1))
    with pd.option_context("display.width", 200, "display.max_colwidth", 50):
        print(ck[["where", "check", "value", "bound", "result"]].to_string(index=False))
    failed = ck[ck["result"] == "fail"]
    if len(failed):
        raise RuntimeError("book hedge-stage checks failed:\n" + failed.to_string(index=False))


if __name__ == "__main__":
    main()
