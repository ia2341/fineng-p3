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

Reads:  data/raw/<FUND>.csv and the dividend files through src.data (cut at 19 Nov 2026);
        outputs/tables/garch_fits.csv (03_fit_returns); config.toml [book]
Writes: outputs/tables/book_joint_model.csv, book_joint_sim_check.csv, book_corr_by_year.csv,
        outputs/runs/09_book_run.json, outputs/numbers/09_book.csv
Seeds:  bootstrap (block-bootstrap SEs, extra = 1..6 per statistic), book (joint paths)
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


if __name__ == "__main__":
    main()
