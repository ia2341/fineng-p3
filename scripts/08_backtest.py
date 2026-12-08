"""08: the past-contract test, out of sample (T15; handout item 4).

Each past contract starts at I = 100 on its trade date t0, with K = 85, the fund's B and P, and
lives the next N = 251 trading days of the fund's price file, ending on or before 19 Nov 2026
(src.backtest, T12). Cash earns DTB3 at the rate known at the previous close, and W is the final
balance over what one dollar of cash grew to; X = W - P.

Out of sample (src/backtest_run.py). Contract t0 uses the refit at R, the last quarter end on or
before t0. At R, with data loaded with cutoff=R and checked: GJR-GARCH-t refitted on every total
return to R; the holder's exercise rule refitted by LSMC (the frozen forward rule's basis) on
[backtest_run] n_lsmc paths from R's model, DTB3 at R and the distribution schedule as of R; the
lattice delta table rebuilt for R's calendar, rate and schedule; the chosen hedge built with R's
parameters. The volatility on each past path is R's GJR-GARCH filter run through each close.
In sample, and labelled so: the hedge's family and its k and w are T14's, chosen with
information to 19 Nov 2026.

For each contract the model at t0 also predicts the distribution of X on [backtest_run]
n_predict paths (src.backtest_run.predict_contract), so the script can say where the realized X
falls: the share of contracts below the model's 5% quantile and above its 95% quantile, and
the mean probability integral transform.

Realized prices carry risk premia, so the hedge's realized gains need not average zero: a short
hedge in a fund that rose pays the fund's premium over cash. The split of X into payoff, hedging
gains and costs shows it.

Standard errors: circular block bootstrap over contracts in trade-date order, blocks of one year
of trade dates (round(251 / step) contracts), from rng("backtest", fund) (T12).

Reads:  data/raw fund prices, dividends and DTB3 (cut at each refit date), outputs/tables/
        hedge_choice[_quick].csv (07), outputs/numbers/07_hedge_selection[_quick].csv (F.hedged.SD_W),
        outputs/cache/06_exercise_rule_<fund>[_quick].npz (06, for the basis only)
Writes: outputs/tables/backtest_contracts, backtest_refits, backtest_summary, backtest_report,
        backtest_checks (each [_quick].csv), outputs/figures/backtest_X[_quick].png,
        outputs/runs/08_backtest[_quick]_run.json, outputs/numbers/08_backtest[_quick].csv
Seeds:  lsmc (extra = lsmc_extra + days of R), backtest (block bootstrap with extra 0; model
        prediction with extra = predict_extra + days of t0)
"""
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import backtest as BT  # noqa: E402
from src import backtest_run as BR  # noqa: E402
from src.config import CFG, FUNDS, PATHS, fund, quick_mode, rng  # noqa: E402
from src.data import load_fund, short_rate_cc  # noqa: E402
from src.hedge_choice import choice_path, load_chosen_spec  # noqa: E402
from src.runlog import RunRecord  # noqa: E402

NAME = Path(__file__).stem
QUICK = quick_mode()
SUFFIX = "_quick" if QUICK else ""
S = BR.settings()
MAX_CLAMP = float(CFG["lattice"]["checks"]["max_clamp_share"])
TABLES = {k: f"backtest_{k}{SUFFIX}" for k in ("contracts", "refits", "summary", "report", "checks")}
FIGURE = f"backtest_X{SUFFIX}"
QLO, QHI = (float(x) for x in S["quantiles"])
IN_SAMPLE_NOTE = ("in sample: the hedge's family and k and w were chosen by T14 with data to "
                  "19 Nov 2026; everything else is refitted at each quarter end before the trade date")

# figure inks (as 07): text, recessive grid, one data hue
TEXT, TEXT_2, GRID, BAND = "#191919", "#666666", "#e8e8e8", "#d9d9d9"
DATA = "#257de0"


def src(kind: str) -> str:
    return f"outputs/tables/{TABLES[kind]}.csv"


def check(rows: list, f: str, name: str, value: float, bound: float, passed, criterion: str,
          note: str = "") -> None:
    """passed=None: reported without a pass or fail (quick runs, or no criterion)."""
    rows.append({"fund": f, "check": name, "value": value, "bound": bound,
                 "result": "reported" if passed is None else ("pass" if passed else "fail"),
                 "criterion": criterion, "note": note})


def model_sd_W(f: str) -> tuple[float, float]:
    """F.hedged.SD_W and its SE from 07's registry (the forward model's SD(W))."""
    tab = pd.read_csv(PATHS["numbers"] / f"07_hedge_selection{SUFFIX}.csv").set_index("key")
    r = tab.loc[f"{f}.hedged.SD_W"]
    return float(r["value"]), float(r["se"])


def trade_dates(f: str) -> np.ndarray:
    td = BT.past_trade_dates(f, step=int(S["step"]), min_history_days=int(S["min_history_days"][f]))
    if QUICK:
        lo, hi = np.datetime64(S["trade_start"], "D"), np.datetime64(S["trade_end"], "D")
        td = td[(td >= lo) & (td <= hi)]
    return td


def unhedged_table(c: pd.DataFrame) -> pd.DataFrame:
    """The unhedged book on the same contracts and rule: X = -payoff_disc, no gains, no costs."""
    return pd.DataFrame({"trade_date": c["trade_date"], "X": c["X_unhedged"],
                         "payoff_disc": c["payoff_disc"], "gains_disc": 0.0, "C_disc": 0.0, "C": 0.0,
                         "knocked_out": c["knocked_out"], "exercised": c["exercised"]})


def share_se(x: np.ndarray, block_len: int, n_boot: int, gen) -> tuple[float, float]:
    b = BT.block_bootstrap(np.asarray(x, float), block_len=block_len, n_boot=n_boot, rng=gen)
    return float(b.estimate), float(b.se)


def report_row(f: str, s: dict, su: dict, sd_fwd: float) -> dict:
    """One fund's row of the printable table (no commas inside cells)."""
    return {
        "Fund": f, "Contracts": s["n_contracts"],
        "Trade dates": f"{s['first_trade_date']} to {s['last_trade_date']}",
        "Blocks": f"{s['n_blocks']:.1f}",
        "Mean X (SE)": f"{s['mean_X']:.2f} ({s['se_mean_X']:.2f})",
        "SD X (SE)": f"{s['sd_X']:.2f} ({s['se_sd_X']:.2f})",
        "Model SD(W)": f"{sd_fwd:.2f}",
        "Payout (SE)": f"{s['mean_payoff']:.2f} ({s['se_mean_payoff']:.2f})",
        "Hedging gains (SE)": f"{s['mean_gains']:.2f} ({s['se_mean_gains']:.2f})",
        "Costs (SE)": f"{s['mean_costs']:.2f} ({s['se_mean_costs']:.2f})",
        "Unhedged mean X (SE)": f"{su['mean_X']:.2f} ({su['se_mean_X']:.2f})",
        f"Below model {100 * QLO:.0f}% (SE)":
            f"{100 * s['share_below']:.0f}% ({100 * s['se_share_below']:.0f})",
    }


# ------------------------------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------------------------------

def figure(run, contracts: dict, summaries: dict) -> None:
    fig, axes = plt.subplots(len(FUNDS), 1, figsize=(11, 3.1 * len(FUNDS)))
    for ax, f in zip(np.atleast_1d(axes), FUNDS):
        c = contracts[f]
        x = pd.to_datetime(c["trade_date"])
        lo, hi = c[f"model_q{int(round(100 * QLO)):02d}_X"], c[f"model_q{int(round(100 * QHI)):02d}_X"]
        ax.fill_between(x, lo, hi, color=BAND, lw=0, step="mid",
                        label=f"model at the trade date: {100 * QLO:.0f}% to {100 * QHI:.0f}% of X")
        ax.plot(x, c["model_mean_X"], color=TEXT_2, lw=1.2, ls="--", label="model at the trade date: mean X")
        ax.plot(x, c["X"], color=DATA, lw=1.6, marker="o", ms=2.5, label="realized X, hedged")
        ax.axhline(0.0, color=TEXT, lw=0.8)
        s = summaries[f]
        ax.set_title(f"{f}: {s['n_contracts']} contracts traded {s['first_trade_date']} to "
                     f"{s['last_trade_date']}; mean X {s['mean_X']:.2f} (block SE {s['se_mean_X']:.2f}, "
                     f"{s['n_blocks']:.1f} blocks); {100 * s['share_below']:.0f}% below the model's "
                     f"{100 * QLO:.0f}% quantile", fontsize=9.5, color=TEXT, loc="left")
        ax.set_ylabel("X = W - P, USD per contract", fontsize=9, color=TEXT)
        ax.grid(color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8.5, colors=TEXT_2)
    first = np.atleast_1d(axes)[0]
    h, lab = first.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Past contracts, out of sample, by trade date: realized X of the chosen hedge "
                 "against the model refitted before each trade date\n"
                 "(the hedge's family and k and w are T14's, chosen with data to 19 Nov 2026: in sample)"
                 + ("   QUICK RUN, not reported" if QUICK else ""), fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    run.save_figure(fig, FIGURE)
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------

def main() -> None:
    with RunRecord(NAME, "Past-contract test, out of sample (T15)") as run:
        t_all = time.time()
        block_len = max(1, int(round(float(S["block_days"]) / int(S["step"]))))
        n_boot = int(S["n_boot"])
        run.param(**{f"backtest_run_{k}": v for k, v in S.items()}, block_len=block_len,
                  n_boot=n_boot, max_clamp_share=MAX_CLAMP, in_sample_part=IN_SAMPLE_NOTE)
        for p in (choice_path(), PATHS["numbers"] / f"07_hedge_selection{SUFFIX}.csv"):
            run.input(p, sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest(), note="written by 07")
        short_rate_cc(record=run)
        run.note(IN_SAMPLE_NOTE)
        run.note(f"Lattice target: {S['target']} ({S['target_settings']} settings). Exercise rule "
                 f"refitted at each refit date on {S['n_lsmc']} paths (the forward rule used "
                 "200,000).")
        checks, all_contracts, all_refits, summary_rows, report_rows = [], [], [], [], []
        contracts_by_fund, summaries = {}, {}
        for f in FUNDS:
            t0 = time.time()
            terms = fund(f)
            load_fund(f, record=run)
            spec = load_chosen_spec(f)
            td = trade_dates(f)
            run.seed_used("backtest", fund=f)
            run.seed_used("lsmc", fund=f, n=int(S["n_lsmc"]))
            print(f"{f}: {len(td)} contracts, {spec.key}", flush=True)
            fr = BR.run_fund(f, td, spec, S, log=lambda m: print(m, flush=True))
            c, rf = fr.contracts, fr.refits
            all_contracts.append(c)
            all_refits.append(rf)
            contracts_by_fund[f] = c

            # summaries, with circular-block-bootstrap SEs ------------------------------------
            s = BT.summarize_backtest(c, block_len=block_len, n_boot=n_boot, rng=rng("backtest", f))
            su = BT.summarize_backtest(unhedged_table(c), block_len=block_len, n_boot=n_boot,
                                       rng=rng("backtest", f))
            q_lo = f"model_q{int(round(100 * QLO)):02d}_X"
            q_hi = f"model_q{int(round(100 * QHI)):02d}_X"
            below = (c["X"] < c[q_lo]).to_numpy(float)
            above = (c["X"] > c[q_hi]).to_numpy(float)
            g = rng("backtest", f, extra=1)
            s["share_below"], s["se_share_below"] = share_se(below, block_len, n_boot, g)
            s["share_above"], s["se_share_above"] = share_se(above, block_len, n_boot, g)
            s["mean_pit"], s["se_mean_pit"] = share_se(c["pit"], block_len, n_boot, g)
            s["model_mean_X"] = float(c["model_mean_X"].mean())
            s["model_sd_W_avg"] = float(c["model_sd_W"].mean())
            d = c["X"] - c["model_mean_X"]
            s["mean_X_minus_model"], s["se_mean_X_minus_model"] = share_se(d, block_len, n_boot, g)
            sd_fwd, se_sd_fwd = model_sd_W(f)
            s["model_sd_W"], s["se_model_sd_W"] = sd_fwd, se_sd_fwd
            s["n_refits"] = int(len(rf))
            s["refits_at_stationarity"] = int(rf["at_bound"].str.contains("stationarity").sum())
            summaries[f] = s
            summary_rows.append({"fund": f, "policy": spec.key, **s, "note": IN_SAMPLE_NOTE})
            summary_rows.append({"fund": f, "policy": "unhedged", **su,
                                 "note": "same contracts and refitted exercise rules"})
            report_rows.append(report_row(f, s, su, sd_fwd))

            # checks ---------------------------------------------------------------------------
            lag = (pd.to_datetime(rf["fit_end"]) - pd.to_datetime(rf["refit_date"])).dt.days
            check(checks, f, "refit_data_cutoff", float(lag.max()), 0.0, bool(lag.max() <= 0),
                  "days from each refit date to the last return its fit used (data loaded with "
                  "cutoff = refit date and asserted)")
            late = int((pd.to_datetime(c["fit_end"]) > pd.to_datetime(c["trade_date"])).sum())
            check(checks, f, "contracts_out_of_sample", float(late), 0.0, late == 0,
                  "contracts whose model was fitted on data after their trade date")
            after = int((pd.to_datetime(c["refit_date"]) > pd.to_datetime(c["trade_date"])).sum())
            check(checks, f, "refit_on_or_before_trade_date", float(after), 0.0, after == 0,
                  "contracts whose refit date is after their trade date")
            gerr = BR.cash_growth_check(c, f)
            check(checks, f, "cash_growth_dtb3", gerr, 1e-12, gerr <= 1e-12,
                  "max relative gap of G_N against DTB3 growth recomputed from the raw file "
                  "(rate at close t - 1 times calendar days / 365)")
            check(checks, f, "x_split_identity", fr.max_split_err, 1e-9, fr.max_split_err <= 1e-9,
                  "max |X - (gains_disc - payoff_disc - C_disc)| over contracts, hedged")
            check(checks, f, "unhedged_X_is_minus_payoff", fr.max_unhedged_err, 1e-9,
                  fr.max_unhedged_err <= 1e-9,
                  "max |X_unhedged + payoff_disc|: the unhedged book under the same rule")
            keys = ("mean_X", "sd_X", "mean_payoff", "mean_gains", "mean_costs")
            bad = [k for k in keys if not (np.isfinite(s[f"se_{k}"]) and s[f"se_{k}"] > 0)]
            check(checks, f, "summary_se_present", float(len(bad)), 0.0, not bad,
                  "block-bootstrap SEs finite and positive for " + " ".join(keys), note=" ".join(bad))
            check(checks, f, "n_blocks", float(s["n_blocks"]), float(S["min_blocks"]),
                  None if QUICK else s["n_blocks"] >= float(S["min_blocks"]),
                  f"contracts / block length ({block_len}); fewer blocks bias the SE down")
            gm = fr.gains_model
            z = float(gm.mean() / (gm.std(ddof=1) / np.sqrt(len(gm)))) if len(gm) > 1 else 0.0
            check(checks, f, "model_gains_zero", z, float(S["z_max"]),
                  None if QUICK else abs(z) <= float(S["z_max"]),
                  "mean discounted hedging gains on the model paths / SE (drift condition of the "
                  "refitted models)", note=f"{gm.mean():+.4f} over {len(gm)} contracts")
            share = fr.clamped / max(fr.live, 1)
            check(checks, f, "clamp_share", share, MAX_CLAMP, None if QUICK else share <= MAX_CLAMP,
                  "share of live past (close, contract) states whose volatility the table clamps",
                  note=f"{fr.clamped} of {fr.live}")
            check(checks, f, "refits_not_converged", float((~rf["converged"].astype(bool)).sum()), 0.0,
                  None, "reported: GJR-GARCH-t refits whose optimizer did not report success")
            check(checks, f, "refits_at_stationarity", float(s["refits_at_stationarity"]), 0.0, None,
                  "reported: refits whose persistence sits at the bound 1 - 1e-6")
            check(checks, f, "nonpositive_levels", float(fr.n_nonpositive_level), 0.0, None,
                  "reported: simulated draws redrawn because the level would be <= 0")
            check(checks, f, "share_below_model_q", s["share_below"], QLO, None,
                  f"reported: share of contracts with X below the model's {100 * QLO:.0f}% quantile "
                  "at the trade date", note=f"block SE {s['se_share_below']:.3f}")

            # numbers --------------------------------------------------------------------------
            S_ = src("summary")

            def num(key, value, desc, unit="USD", fmt=".2f", se=None, source=S_):
                run.number(f"{f}.backtest.{key}", value, se=se, unit=unit, fmt=fmt,
                           desc=f"{f}: {desc}", source=source)

            tag = (f"past contracts traded {s['first_trade_date']} to {s['last_trade_date']}, every "
                   f"{S['step']}th trading day, out of sample except the hedge design; block-bootstrap "
                   f"SE over {s['n_blocks']:.1f} blocks of {block_len} contracts")
            num("n_contracts", s["n_contracts"], f"number of past contracts ({tag})", unit="contracts",
                fmt=".0f")
            num("mean_X", s["mean_X"], f"mean realized X = W - P, chosen hedge ({tag})", se=s["se_mean_X"])
            num("sd_X", s["sd_X"], f"SD of realized X, chosen hedge ({tag})", se=s["se_sd_X"])
            num("model_sd_W", sd_fwd, "the forward model's SD(W) of the chosen hedge (F.hedged.SD_W, "
                "07, test paths)", se=se_sd_fwd,
                source=f"outputs/numbers/07_hedge_selection{SUFFIX}.csv")
            num("mean_payoff", s["mean_payoff"], f"mean discounted option payout ({tag})",
                se=s["se_mean_payoff"])
            num("mean_gains", s["mean_gains"], f"mean discounted hedging gains; carries the fund's "
                f"realized premium over cash ({tag})", se=s["se_mean_gains"])
            num("mean_costs", s["mean_costs"], f"mean discounted trading costs ({tag})",
                se=s["se_mean_costs"])
            num("n_blocks", s["n_blocks"], "contracts / bootstrap block length, about the number of "
                "independent years", unit="blocks", fmt=".1f")
            num("mean_C", s["mean_C"], f"mean undiscounted trading costs C ({tag})", se=s["se_mean_C"])
            num("mean_X_unhedged", su["mean_X"], f"mean realized X, unhedged, same rules ({tag})",
                se=su["se_mean_X"])
            num("sd_X_unhedged", su["sd_X"], f"SD of realized X, unhedged ({tag})", se=su["se_sd_X"])
            num("model_mean_X", s["model_mean_X"], "mean over contracts of the model's predicted "
                "mean X at each trade date")
            num("model_sd_W_avg", s["model_sd_W_avg"], "mean over contracts of the model's predicted "
                "SD(W) at each trade date")
            num("mean_X_minus_model", s["mean_X_minus_model"], f"mean of realized X minus the "
                f"model's predicted mean X ({tag})", se=s["se_mean_X_minus_model"])
            num("pct_below_q05", 100 * s["share_below"], f"percent of contracts with X below the "
                f"model's {100 * QLO:.0f}% quantile at the trade date ({tag})",
                se=100 * s["se_share_below"], unit="percent", fmt=".0f")
            num("pct_above_q95", 100 * s["share_above"], f"percent of contracts with X above the "
                f"model's {100 * QHI:.0f}% quantile at the trade date ({tag})",
                se=100 * s["se_share_above"], unit="percent", fmt=".0f")
            num("mean_pit", s["mean_pit"], "mean share of model paths below the realized W "
                "(0.5 if the model is calibrated)", se=s["se_mean_pit"], unit="", fmt=".2f")
            num("n_refits", s["n_refits"], "quarter-end refits behind the contracts", unit="refits",
                fmt=".0f", source=src("refits"))
            print(f"{f}: mean X {s['mean_X']:.3f} (SE {s['se_mean_X']:.3f}, {s['n_blocks']:.1f} blocks), "
                  f"SD X {s['sd_X']:.3f} vs model {sd_fwd:.3f}; payoff {s['mean_payoff']:.3f}, gains "
                  f"{s['mean_gains']:.3f}, costs {s['mean_costs']:.3f}; below q05 "
                  f"{100 * s['share_below']:.0f}%; unhedged mean X {su['mean_X']:.3f}; "
                  f"{time.time() - t0:.0f} s", flush=True)
            run.param(**{f"{f}_seconds": round(time.time() - t0, 1), f"{f}_hedge": spec.key,
                         f"{f}_n_contracts": len(td)})

        run.save_table(pd.concat(all_contracts, ignore_index=True), TABLES["contracts"])
        run.save_table(pd.concat(all_refits, ignore_index=True), TABLES["refits"])
        run.save_table(pd.DataFrame(summary_rows), TABLES["summary"])
        run.save_table(pd.DataFrame(report_rows), TABLES["report"])
        figure(run, contracts_by_fund, summaries)
        for k, v, u, d in (("step", S["step"], "trading days", "trading days between past trade dates"),
                           ("block_len", block_len, "contracts", "contracts per bootstrap block"),
                           ("refit_months", S["refit_months"], "months", "months between refits"),
                           ("n_lsmc", S["n_lsmc"], "paths", "paths behind each refitted exercise rule"),
                           ("n_predict", S["n_predict"], "paths",
                            "model paths per past contract for its predicted X")):
            run.number(f"backtest.{k}", float(v), unit=u, fmt=".0f", desc=d, source=src("summary"))
        ck = pd.DataFrame(checks)
        run.save_table(ck, TABLES["checks"])
        run.param(seconds_total=round(time.time() - t_all, 1))
        with pd.option_context("display.width", 200, "display.max_colwidth", 50):
            print(ck[["fund", "check", "value", "bound", "result"]].to_string(index=False))
        failed = ck[ck["result"] == "fail"]
        if len(failed):
            raise RuntimeError("past-contract checks failed:\n" + failed.to_string(index=False))


if __name__ == "__main__":
    main()
