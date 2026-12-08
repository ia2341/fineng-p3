"""03: return models for VTI, GLD and XLK: holdout comparison and final fits (T4).

Each fund's daily simple total returns (src/data.load_fund) are modelled by:
    const_normal  constant volatility, normal errors (the GBM baseline)
    const_t       constant volatility, unit-variance Student-t errors
    garch_t       GARCH(1,1), Student-t errors
    gjr_normal    GJR-GARCH(1,1), normal errors
    gjr_t         GJR-GARCH(1,1), Student-t errors (the default in AGENTS.md)
    fhs_gjr_t     filtered historical simulation: the gjr_t filter with the empirical
                  distribution of its standardized residuals (kernel density for the likelihood)

Holdout: one-step-ahead forecasts for every trading day from 22 Nov 2021 to 19 Nov 2026,
with parameters refit on each anniversary of the trade date and frozen in between, for each
estimation window in config.toml [returns] (full history, the last 10 years, and for XLK
history from 2003). Scores: mean log predictive density per day, its difference from gjr_t
with a Newey-West t-statistic, VaR exceedances at 1% and 5% in each tail with Kupiec and
Christoffersen p-values, and QQ plots of holdout residuals.

Final fits: every model and window on all returns through 19 Nov 2026. The forward
simulation reads GarchParams for the window chosen in config.toml [returns] window, via
src.models.load_garch_params.

Reads:  data/raw/<FUND>.csv, "<FUND> dividends.csv" (through src.data), cut at 19 Nov 2026
Writes: outputs/tables/garch_fits.csv            final fits with standard errors and holdout scores
        outputs/tables/return_model_holdout.csv  holdout scores per fund, window and model
        outputs/tables/return_model_refits.csv   parameters of every holdout refit
        outputs/tables/return_model_holdout_report.csv  printable holdout comparisons, "gain (t)"
        outputs/figures/returns_qq_holdout.png, returns_qq_insample.png, returns_condvol.png
        outputs/runs/03_fit_returns_run.json, outputs/numbers/03_fit_returns.csv
Seeds:  none (maximum likelihood is deterministic)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src import data as D  # noqa: E402
from src import models as M  # noqa: E402
from src.config import CFG, CUTOFF, FUNDS  # noqa: E402
from src.runlog import RunRecord  # noqa: E402

NAME = Path(__file__).stem
RC = CFG["returns"]
# chart colours (dataviz reference palette, light mode): one series per panel
SERIES = "#257de0"     # categorical slot 1
ACCENT = "#f47230"     # slot 2, the starting-volatility marker
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e8e8e8"
REF = "#9c9c9c"
PARAMETRIC = ["const_normal", "const_t", "garch_t", "gjr_normal", "gjr_t"]
MODELS = PARAMETRIC + ["fhs_gjr_t"]
BASE = "gjr_t"
FITS_TABLE = "outputs/tables/garch_fits.csv"
HOLDOUT_TABLE = "outputs/tables/return_model_holdout.csv"
# the alternatives gjr_t is compared with in the report, with their printed labels
ALTERNATIVES = {"const_normal": "Constant volatility normal", "const_t": "Constant volatility t",
                "garch_t": "Symmetric GARCH-t", "gjr_normal": "GJR-GARCH normal errors",
                "fhs_gjr_t": "Filtered historical simulation"}
WINDOW_LABELS = {"10y": "Last 10 years", "from2003": "XLK from 2003"}
WINDOW_DESC = {"10y": "the last 10 years before each refit", "from2003": "returns from 2003"}


def windows_for(fund: str) -> list[str]:
    return list(RC["windows"]) + list(RC.get("extra_windows", {}).get(fund, []))


def window_slice(r: pd.Series, window: str, end: pd.Timestamp) -> pd.Series:
    r = r[r.index <= end]
    if window == "full":
        return r
    if window == "10y":
        return r[r.index > end - pd.DateOffset(years=10)]
    if window == "from2003":
        return r[r.index >= pd.Timestamp(RC["from2003_start"])]
    raise ValueError(f"unknown window {window!r}")


def fit_model(model: str, r: pd.Series):
    if model == "const_normal":
        return M.fit_constant(r, "normal")
    if model == "const_t":
        return M.fit_constant(r, "t")
    if model == "garch_t":
        return M.fit_gjr(r, asym=False, dist="t")
    if model == "gjr_normal":
        return M.fit_gjr(r, asym=True, dist="normal")
    if model == "gjr_t":
        return M.fit_gjr(r, asym=True, dist="t")
    raise ValueError(model)


def refit_dates(r: pd.Series) -> list[pd.Timestamp]:
    """Last trading day on or before each anniversary of the holdout start."""
    start = pd.Timestamp(RC["holdout_start"])
    out = []
    for k in range(RC["holdout_refits"]):
        target = start + pd.DateOffset(years=k)
        out.append(r.index[r.index <= target].max())
    return out


def holdout(fund: str, r: pd.Series):
    """One-step-ahead forecasts on the holdout for every window and model."""
    refits = refit_dates(r)
    ends = refits[1:] + [pd.Timestamp(CUTOFF)]
    preds = {}       # (window, model) -> list of Forecast blocks
    blocks = []      # holdout returns per block
    refit_rows = []
    for k, (t0, t1) in enumerate(zip(refits, ends)):
        h = r[(r.index > t0) & (r.index <= t1)]
        blocks.append(h)
        for w in windows_for(fund):
            fit_r = window_slice(r, w, t0)
            fits = {m: fit_model(m, fit_r) for m in PARAMETRIC}
            for m, fit in fits.items():
                preds.setdefault((w, m), []).append(M.forecast_from_fit(fit, fit_r, h))
                row = fit.row()
                row.update({"fund": fund, "window": w, "refit": k, "refit_date": t0.date(),
                            "block_end": t1.date()})
                refit_rows.append(row)
            preds.setdefault((w, "fhs_gjr_t"), []).append(
                M.forecast_from_fit(fits["gjr_t"], fit_r, h, fhs=True))
    return preds, blocks, refit_rows


def score(fund: str, preds, blocks) -> tuple[pd.DataFrame, dict]:
    r_h = np.concatenate([b.to_numpy(float) for b in blocks])
    dates = np.concatenate([b.index.to_numpy() for b in blocks])
    ll = {key: np.concatenate([fc.logpdf(b.to_numpy(float)) for fc, b in zip(fcs, blocks)])
          for key, fcs in preds.items()}
    resid = {key: np.concatenate([fc.pit_z(b.to_numpy(float)) for fc, b in zip(fcs, blocks)])
             for key, fcs in preds.items()}
    rows = []
    for (w, m), fcs in preds.items():
        d = ll[(w, m)] - ll[(w, BASE)]
        se = M.newey_west_se(d)
        row = {"fund": fund, "window": w, "model": m, "holdout_start": str(pd.Timestamp(dates[0]).date()),
               "holdout_end": str(pd.Timestamp(dates[-1]).date()), "n": len(r_h),
               "mean_ll": float(ll[(w, m)].mean()), "total_ll": float(ll[(w, m)].sum()),
               "diff_vs_gjr_t": float(d.sum()),
               "t_vs_gjr_t": float(d.mean() / se) if se > 0 else float("nan")}
        hits = {}
        for p in (0.01, 0.05):
            lo = np.concatenate([fc.quantile(p) for fc in fcs])
            hi = np.concatenate([fc.quantile(1 - p) for fc in fcs])
            for tail, hit in [("left", r_h < lo), ("right", r_h > hi)]:
                key = f"{tail}{int(round(p * 100))}"
                row[f"{key}_hits"] = int(hit.sum())
                row[f"{key}_rate"] = float(hit.mean())
                row[f"{key}_p_uc"] = M.kupiec(hit, p)[1]
                row[f"{key}_p_ind"] = M.christoffersen(hit)[1]
                hits[key] = hit
        rows.append(row)
    tab = pd.DataFrame(rows)
    # window comparison for the base model: each window against the first ("full")
    for w in tab["window"].unique():
        d = ll[(w, BASE)] - ll[(windows_for(fund)[0], BASE)]
        se = M.newey_west_se(d)
        tab.loc[(tab["window"] == w) & (tab["model"] == BASE), "t_vs_full_window"] = \
            float(d.mean() / se) if se > 0 else float("nan")
    return tab, {"resid": resid, "dates": dates}


def holdout_comparisons(hold: pd.DataFrame, fund: str, window: str) -> list[tuple[str, float, float]]:
    """(name, gain, t) for gjr_t on `window` against each alternative model on the same window,
    then for gjr_t on full history against gjr_t on each shorter window.

    gain is a total holdout log-likelihood difference and t its Newey-West t-statistic, both signed
    so that a positive value means the base case (gjr_t, full history) scored higher. They are read
    from the holdout table: gain = total_ll(gjr_t) - total_ll(m), t = -t_vs_gjr_t(m); for a window w,
    gain = total_ll(full) - total_ll(w), t = -t_vs_full_window(w), since that column is w minus full.
    """
    h = hold[hold["fund"] == fund]
    hw = h[h["window"] == window].set_index("model")
    out = [(m, hw.loc[BASE, "total_ll"] - hw.loc[m, "total_ll"], -hw.loc[m, "t_vs_gjr_t"])
           for m in ALTERNATIVES]
    wins = windows_for(fund)
    assert wins[0] == "full", "t_vs_full_window compares each window with full history"
    hb = h[h["model"] == BASE].set_index("window")
    out += [(w, hb.loc["full", "total_ll"] - hb.loc[w, "total_ll"], -hb.loc[w, "t_vs_full_window"])
            for w in wins[1:]]
    return out


def register_holdout_comparisons(run, hold: pd.DataFrame, f: str, w: str) -> None:
    """Register F.holdout.ll_gain_vs_<m> and F.holdout.t_vs_<m> for every row of holdout_comparisons.

    ll_gain_vs_const_normal is registered in main() (with fmt .0f, its original form) and not here.
    """
    for m, gain, t in holdout_comparisons(hold, f, w):
        if m in ALTERNATIVES:
            if m != "const_normal":
                run.number(f"{f}.holdout.ll_gain_vs_{m}", gain, fmt=".1f", unit="log-likelihood",
                           desc=f"{f}: holdout log-likelihood of gjr_t minus {m} ({ALTERNATIVES[m]}), "
                                f"{w} window; positive means gjr_t scored higher",
                           source=HOLDOUT_TABLE)
            run.number(f"{f}.holdout.t_vs_{m}", t, fmt=".1f", unit="",
                       desc=f"{f}: Newey-West t-statistic (5 lags) of the daily holdout log-likelihood "
                            f"gain of gjr_t over {m} ({ALTERNATIVES[m]}), {w} window; positive means "
                            f"gjr_t scored higher", source=HOLDOUT_TABLE)
        else:
            run.number(f"{f}.holdout.ll_gain_vs_{m}", gain, fmt=".1f", unit="log-likelihood",
                       desc=f"{f}: holdout log-likelihood of gjr_t fitted on full history minus "
                            f"gjr_t fitted on {WINDOW_DESC[m]} (positive means full "
                            f"history scored higher)", source=HOLDOUT_TABLE)
            run.number(f"{f}.holdout.t_vs_{m}", t, fmt=".1f", unit="",
                       desc=f"{f}: Newey-West t-statistic (5 lags) of the daily holdout log-likelihood "
                            f"gain of full history over {WINDOW_DESC[m]} for gjr_t "
                            f"(minus t_vs_full_window; positive means full history scored higher)",
                       source=HOLDOUT_TABLE)


def holdout_report(hold: pd.DataFrame) -> pd.DataFrame:
    """Printable holdout comparison: one row per alternative, one column per fund, cells 'gain (t)'."""
    rows = {}
    for f in FUNDS:
        for m, gain, t in holdout_comparisons(hold, f, RC["window"][f]):
            label = ALTERNATIVES.get(m) or WINDOW_LABELS[m]
            rows.setdefault(label, {})[f] = f"{gain:.1f} ({t:.1f})"
    order = list(ALTERNATIVES.values()) + [WINDOW_LABELS[w] for w in WINDOW_LABELS
                                           if any(w in windows_for(f) for f in FUNDS)]
    tab = pd.DataFrame([{"Alternative": k, **{f: rows[k].get(f, "") for f in FUNDS}} for k in order])
    assert not tab.apply(lambda c: c.astype(str).str.contains(",")).any().any()
    return tab


def qq_panel(ax, z, nu, title):
    z = np.sort(z[np.isfinite(z)])
    p = (np.arange(1, len(z) + 1) - 0.5) / len(z)
    q = M.std_t_ppf(p, nu) if math.isfinite(nu) else stats.norm.ppf(p)
    lim = max(abs(q).max(), abs(z).max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=REF, lw=1, zorder=1)
    ax.scatter(q, z, s=8, color=SERIES, alpha=0.6, lw=0, zorder=2)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(title, fontsize=10, color=TEXT)
    ax.set_xlabel(f"fitted t quantile (nu = {nu:.1f})" if math.isfinite(nu) else "normal quantile", fontsize=9)
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main() -> None:
    with RunRecord(NAME, "Return models: holdout comparison and final fits (T4)") as run:
        run.param(holdout_start=RC["holdout_start"], holdout_refits=RC["holdout_refits"],
                  windows=RC["windows"], extra_windows=RC.get("extra_windows", {}),
                  selected_window=RC["window"], selected_model=RC["model"],
                  backcast=f"{M.BACKCAST_N} obs, lambda {M.BACKCAST_LAMBDA}")
        hold_tabs, refit_rows, fit_rows, extras = [], [], [], {}
        for f in FUNDS:
            df = D.load_fund(f, record=run)
            r = df.set_index("date")["total_ret"].dropna()

            preds, blocks, rr = holdout(f, r)
            refit_rows += rr
            tab, ex = score(f, preds, blocks)
            hold_tabs.append(tab)
            extras[f] = ex

            for w in windows_for(f):
                fit_r = window_slice(r, w, pd.Timestamp(CUTOFF))
                for m in PARAMETRIC:
                    fit = fit_model(m, fit_r)
                    row = fit.row()
                    row.update({"fund": f, "window": w})
                    fit_rows.append(row)
                    if m == BASE:
                        extras[f].setdefault("fits", {})[w] = (fit, fit_r)
            extras[f]["r"] = r

        hold = pd.concat(hold_tabs, ignore_index=True)
        fits = pd.DataFrame(fit_rows)
        key = ["fund", "window", "model"]
        score_cols = ["mean_ll", "diff_vs_gjr_t", "t_vs_gjr_t", "t_vs_full_window", "left1_rate", "left1_p_uc",
                      "left1_p_ind", "left5_rate", "left5_p_uc", "right1_rate", "right1_p_uc",
                      "right5_rate", "right5_p_uc"]
        fits = fits.merge(hold[key + score_cols].rename(columns={c: f"holdout_{c}" for c in score_cols}),
                          on=key, how="left")
        fits["selected"] = [(m == RC["model"]) and (w == RC["window"][f])
                            for f, w, m in zip(fits["fund"], fits["window"], fits["model"])]
        lead = ["fund", "window", "model", "selected", "fit_start", "fit_end", "n"]
        fits = fits[lead + [c for c in fits.columns if c not in lead]]
        run.save_table(fits, "garch_fits")
        run.save_table(hold, "return_model_holdout")
        run.save_table(pd.DataFrame(refit_rows), "return_model_refits")

        # ---------------------------------------------------------------- figures
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        for ax, f in zip(axes, FUNDS):
            w = RC["window"][f]
            fit, _ = extras[f]["fits"][w]
            z = extras[f]["resid"][(w, BASE)]
            qq_panel(ax, z, fit.params.nu, f"{f}: holdout residuals, {w} window")
        axes[0].set_ylabel("holdout residual (r - mu) / s")
        fig.suptitle("GJR-GARCH-t one-step-ahead residuals, 22 Nov 2021 to 19 Nov 2026", fontsize=11)
        fig.tight_layout()
        run.save_figure(fig, "returns_qq_holdout")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        for ax, f in zip(axes, FUNDS):
            w = RC["window"][f]
            fit, fit_r = extras[f]["fits"][w]
            z = M.standardized_residuals(fit.params, fit_r)
            qq_panel(ax, z, fit.params.nu, f"{f}: in-sample, {fit.params.fit_start[:4]}-2026")
        axes[0].set_ylabel("standardized residual")
        fig.suptitle("GJR-GARCH-t standardized residuals, final fit through 19 Nov 2026", fontsize=11)
        fig.tight_layout()
        run.save_figure(fig, "returns_qq_insample")
        plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
        for ax, f in zip(axes, FUNDS):
            w = RC["window"][f]
            fit, fit_r = extras[f]["fits"][w]
            s, s1 = M.filter_variance(fit.params, fit_r)
            ser = pd.Series(s * math.sqrt(252), index=fit_r.index)
            ser = ser[ser.index >= pd.Timestamp("2016-11-19")]
            ax.plot(ser.index, ser.to_numpy(), color=SERIES, lw=1.2)
            ax.axhline(fit.uncond_sd * math.sqrt(252), color=REF, lw=1, ls="--")
            ax.scatter([pd.Timestamp(CUTOFF)], [s1 * math.sqrt(252)], color=ACCENT, s=40, zorder=3,
                       edgecolors="white", linewidths=1.5)
            ax.annotate(f"start {s1 * math.sqrt(252):.0%}", (pd.Timestamp(CUTOFF), s1 * math.sqrt(252)),
                        xytext=(-75, 14), textcoords="offset points", fontsize=8, color=TEXT,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
            ax.text(0.01, 0.88, f"{f}", transform=ax.transAxes, fontsize=10, color=TEXT, weight="bold")
            ax.text(0.07, 0.88, f"dashed line: long-run {fit.uncond_sd * math.sqrt(252):.0%}",
                    transform=ax.transAxes, fontsize=8, color=TEXT_2)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.grid(color=GRID, lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[1].set_ylabel("conditional volatility, annualized")
        fig.suptitle("GJR-GARCH-t conditional volatility, last 10 years, and the starting value at 19 Nov 2026",
                     fontsize=11)
        fig.tight_layout()
        run.save_figure(fig, "returns_condvol")
        plt.close(fig)

        # ---------------------------------------------------------------- numbers
        for f in FUNDS:
            w = RC["window"][f]
            row = fits[(fits["fund"] == f) & (fits["window"] == w) & (fits["model"] == RC["model"])].iloc[0]
            src_ = FITS_TABLE
            run.number(f"{f}.garch.sigma1_ann", 100 * row["sigma1_ann"], fmt=".1f", unit="percent",
                       desc=f"{f}: GJR-GARCH-t volatility for the first step after 19 Nov 2026, annualized",
                       source=src_)
            run.number(f"{f}.garch.uncond_vol_ann", 100 * row["uncond_vol_ann"], fmt=".1f", unit="percent",
                       desc=f"{f}: GJR-GARCH-t long-run volatility, annualized", source=src_)
            run.number(f"{f}.garch.persistence", row["persistence"], fmt=".4f", unit="",
                       desc=f"{f}: alpha + asym/2 + beta", source=src_)
            run.number(f"{f}.garch.half_life", row["half_life_days"], fmt=".0f", unit="trading days",
                       desc=f"{f}: half-life of a volatility shock", source=src_)
            for p in ("alpha", "asym", "beta", "nu"):
                run.number(f"{f}.garch.{p}", row[p], se=row[f"{p}_se_robust"], fmt=".3f", unit="",
                           desc=f"{f}: GJR-GARCH-t {p} (robust SE)", source=src_)
            run.number(f"{f}.garch.fit_start_year", int(str(row["fit_start"])[:4]), fmt=".0f", unit="year",
                       desc=f"{f}: first year of the estimation window", source=src_)
            r = extras[f]["r"]
            rv = float(r.iloc[-20:].std() * math.sqrt(252))
            run.number(f"{f}.realized_vol_20d_ann", 100 * rv, fmt=".1f", unit="percent",
                       desc=f"{f}: SD of the last 20 daily total returns to 19 Nov 2026, annualized",
                       source=src_)
            h = hold[(hold["fund"] == f) & (hold["window"] == w)].set_index("model")
            run.number(f"{f}.holdout.ll_gain_vs_const_normal", h.loc[BASE, "total_ll"] - h.loc["const_normal", "total_ll"],
                       fmt=".0f", unit="log-likelihood",
                       desc=f"{f}: holdout log-likelihood of gjr_t minus constant-volatility normal",
                       source=HOLDOUT_TABLE)
            run.number(f"{f}.holdout.left1_rate", 100 * h.loc[BASE, "left1_rate"], fmt=".2f", unit="percent",
                       desc=f"{f}: share of holdout days below the gjr_t 1% VaR", source=HOLDOUT_TABLE)
            run.number(f"{f}.holdout.n", h.loc[BASE, "n"], fmt=".0f", unit="days",
                       desc=f"{f}: one-step-ahead forecasts in the holdout", source=HOLDOUT_TABLE)
            register_holdout_comparisons(run, hold, f, w)
        run.save_table(holdout_report(hold), "return_model_holdout_report")

        with pd.option_context("display.width", 220, "display.max_columns", 30):
            show = ["fund", "window", "model", "mean_ll", "diff_vs_gjr_t", "t_vs_gjr_t", "t_vs_full_window",
                    "left1_rate", "left1_p_uc", "left5_rate", "left5_p_uc", "right1_rate", "right5_rate"]
            print(hold[show].round(4).to_string(index=False))
            cols = ["fund", "window", "model", "fit_start", "n", "mu", "alpha", "asym", "beta", "nu",
                    "persistence", "sigma1_ann", "uncond_vol_ann", "at_bound"]
            print(fits.loc[fits["model"].isin(["gjr_t", "garch_t"]), cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
