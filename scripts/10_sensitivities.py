"""10: P* when one input changes, and the Monte Carlo error on P* - P (T17).

Each fund's hedge is the one 07 chose (src.hedge_choice.load_chosen_spec), fixed at 19 Nov 2026:
the same policy, the same parameters, the same lattice table (built with the base distribution
schedule) and the same GJR-GARCH-t volatility input, rerun without retuning. Retuning under
each change is a further check this script does not make. Every contract ends by an exercise
rule (below) that also ends the unhedged book, and every account runs through src.engine.

Runs per fund, all on n_paths("test") paths:
- base: GJR-GARCH-t paths from rng("test", fund), frozen rule (src.exercise.load_frozen_rule).
  These are 07's test paths, so P* must equal 07's F.hedged.Pstar exactly (checked).
- vol_up, vol_down: sigma1 times [sensitivities] vol_scale_up and vol_scale_down
  (dataclasses.replace on GarchParams), same stream, so the same innovations: paired with base.
  The frozen rule reads sigma_t, so it reacts to the new level; the hedge's GARCH average
  input reads the path's sigma_t too.
- european: the base paths, exercise only at N (src.exercise.EuropeanRule). Paired.
- dist_half, dist_up (VTI and XLK; GLD pays none): q_schedule(fund, scale=SCALE_DOWN or
  SCALE_UP), same stream, paired. The frozen rule and the hedge's lattice table were fitted
  under the base schedule and are kept.
- gap (red-team stress): the base paths with the total return at close [sensitivities]
  gap_close forced to gap_multiple times the fund's worst historical day on every path
  (src.sensitivities.simulate_paths_with_gap); same innovations at every other close, paired.
  It is a conditional stress: P* if that day happens for sure. The shock breaks the drift
  condition at that close, so its hedging gains are reported, not checked against zero.
- fhs, fhs_plain: filtered historical simulation (src.simulate.fhs_vol) with
  match_persistence=True (headline) and False. The frozen rule was fitted under GJR-t, so a
  rule with the same basis is refitted on n_paths("lsmc") FHS paths from rng("lsmc", fund,
  extra=fhs_extra) and valued on test paths from rng("test", fund, extra=fhs_extra). Rows
  fhs_frozen_rule and fhs_plain_frozen_rule rerun the frozen rule on the same FHS paths, so the
  rule refit's effect is a paired difference. The hedge's GarchAverageVol keeps GJR-t
  persistence, which on the plain variant's paths is not the paths' own. FHS and GJR-t paths
  share no draws, so differences from base carry independent-sample SEs.
Monte Carlo error on the base paths: the delta-method SE of L (src.engine.summarize), against
a batch-means SE over [sensitivities] n_batches contiguous batches and a bootstrap SE over
n_boot resamples from rng("bootstrap", fund).

Checks (outputs/tables/sensitivities_checks.csv): base reproduces 07 (1e-9, every run); mean
discounted hedging gains within z_max SE of zero for every run but the gap (full size); the
P* split to 1e-9; batch-means and bootstrap SEs within their tolerances of the delta-method
SE (full size); directions of the changes, the refit rule's value against the frozen rule's on
FHS paths, the share of live states the lattice table clamps, and whether Monte Carlo error
could flip the verdict, reported only. At full size the script stops if a check fails.

Reads:  outputs/cache/02_lattice_grid_<fund>.npz, outputs/cache/06_exercise_rule_<fund>.npz,
        outputs/tables/hedge_choice.csv (07), outputs/tables/garch_fits.csv (03),
        outputs/numbers/07_hedge_selection.csv (for the base check), data/raw price and
        dividend files through src.data and src.distributions (cut at 19 Nov 2026),
        config.toml [sensitivities] [simulation] [distributions]
Writes: outputs/tables/sensitivities, sensitivities_<fund>_report, sensitivities_mc_error,
        sensitivities_checks (each [_quick].csv), outputs/figures/sensitivities[_quick].png,
        outputs/cache/10_sensitivities_fhs_rule_<fund>_<variant>[_quick].npz,
        outputs/runs/10_sensitivities[_quick]_run.json, outputs/numbers/10_sensitivities[_quick].csv
Seeds:  test (base, volatility, distribution, European and gap runs); lsmc and test with
        extra=fhs_extra (FHS); bootstrap (SE of L)
"""
import dataclasses
import hashlib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG, FUNDS, PATHS, fund, n_paths, quick_mode, rng  # noqa: E402
from src.distributions import SCALE_DOWN, SCALE_UP, q_schedule  # noqa: E402
from src.engine import run_account, summarize  # noqa: E402
from src.exercise import EuropeanRule, LSMCRule, load_frozen_rule, option_value  # noqa: E402
from src.hedge_choice import HedgeSpec, load_chosen_spec  # noqa: E402
from src.lattice import load_target  # noqa: E402
from src.models import load_garch_params  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.sensitivities import (batch_means_se_L, bootstrap_se_L, independent_diff,  # noqa: E402
                               paired_diff, simulate_paths_with_gap, worst_day)
from src.simulate import fhs_vol, simulate_paths_with_info  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

NAME = Path(__file__).stem
SC = CFG["sensitivities"]
QUICK = quick_mode()
SUFFIX = "_quick" if QUICK else ""
Z_MAX = float(SC["z_max"])
N_BOOT = int(SC["n_boot_quick"] if QUICK else SC["n_boot"])
ANN = math.sqrt(252)
TABLES = {k: f"sensitivities{k}{SUFFIX}" for k in ("", "_mc_error", "_checks")}
FIGURE = f"sensitivities{SUFFIX}"
SPLIT_TOL = 1e-9
BASE_TOL = 1e-9

# Every run: (label for tables, group for the figure, how it pairs with its reference).
RUNS = {
    "base": ("Base case (GJR-GARCH-t)", "base", "same"),
    "vol_up": (f"Starting volatility +{100 * (SC['vol_scale_up'] - 1):.0f}%", "volatility", "paired"),
    "vol_down": (f"Starting volatility -{100 * (1 - SC['vol_scale_down']):.0f}%", "volatility", "paired"),
    "fhs": ("Filtered historical simulation (matched persistence)", "model", "independent"),
    "fhs_plain": ("Filtered historical simulation (fitted recursion)", "model", "independent"),
    "european": ("Holder exercises only at N", "exercise", "paired"),
    "dist_half": (f"Distributions x {SCALE_DOWN:g}", "distributions", "paired"),
    "dist_up": (f"Distributions x {SCALE_UP:g}", "distributions", "paired"),
    "gap": ("One-day gap", "stress", "paired"),
    "fhs_frozen_rule": ("FHS (matched) with the frozen GJR-t rule", "model", "paired"),
    "fhs_plain_frozen_rule": ("FHS (fitted recursion) with the frozen GJR-t rule", "model", "paired"),
}
# Reference each run's difference is taken against.
REF = {"fhs_frozen_rule": "fhs", "fhs_plain_frozen_rule": "fhs_plain"}
REPORTED = ["vol_up", "vol_down", "fhs", "european", "dist_half", "dist_up", "fhs_plain", "gap"]
# Expected sign of P*(run) - P*(base), reported (not enforced)
EXPECT = {"vol_up": +1, "vol_down": -1, "dist_up": +1, "dist_half": -1, "european": -1, "gap": +1}

# figure colours: text inks, a recessive grid, categorical slots 1 to 4 in fixed order
TEXT, TEXT_2, GRID, REF_INK = "#191919", "#666666", "#e8e8e8", "#9c9c9c"
GROUP_COLOUR = {"base": TEXT, "volatility": "#257de0", "model": "#f47230", "exercise": "#00b894",
                "distributions": "#f2a600", "stress": TEXT_2}


def src(kind: str = "") -> str:
    return f"outputs/tables/{TABLES[kind]}.csv"


def report_table(f: str) -> str:
    return f"sensitivities_{f}_report{SUFFIX}"


def check(rows: list, f: str, name: str, value: float, bound: float, passed, criterion: str,
          note: str = "") -> None:
    """passed=None: reported without a pass or fail (quick runs, or no criterion)."""
    rows.append({"fund": f, "check": name, "value": value, "bound": bound,
                 "result": "reported" if passed is None else ("pass" if passed else "fail"),
                 "criterion": criterion, "note": note})


# ------------------------------------------------------------------------------------------
# One run: hedged and unhedged accounts on one path set under one exercise rule
# ------------------------------------------------------------------------------------------

def clamp_share(paths, ending, target, vol) -> float:
    """Share of live (close, path) states whose volatility input the lattice table clamps."""
    N = paths.N
    total = clamped = 0
    for t in range(N):
        idx = np.flatnonzero(ending.tau > t)
        if idx.size == 0:
            break
        v = vol(t, paths.sigma[t, idx], N)
        clamped += int(np.count_nonzero(target.clamped(v)))
        total += idx.size
    return clamped / total if total else 0.0


def evaluate(paths, ending, policy, target, terms, info=None) -> dict:
    t0 = time.time()
    P, K, c, gamma = terms["P"], terms["K"], terms["c"], terms["gamma"]
    H = policy.positions(paths, ending, target)
    res = run_account(paths, H, ending, P, K, c)
    del H
    s = summarize(res, P, gamma)
    zero = np.zeros_like(paths.I)
    u_res = run_account(paths, zero, ending, P, K, c)
    del zero
    u = summarize(u_res, P, gamma)
    v, v_se, v_path = option_value(paths, ending, K)
    out = {"summary": s, "W": res.W, "unhedged": u, "W_unhedged": u_res.W, "value": v,
           "value_se": v_se, "value_path": v_path,
           "clamp": clamp_share(paths, ending, target, policy.vol),
           "pct_knocked_out": 100 * float(ending.knocked_out.mean()),
           "pct_exercised_early": 100 * float((ending.exercised & (ending.tau < paths.N)).mean()),
           "n_bad": None if info is None else info.n_bad,
           "n_nonpositive": None if info is None else info.n_nonpositive_level}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def simulate(run, n, cal, r, q, vol, gen, label: str):
    paths, info = simulate_paths_with_info(n, cal, r, q, vol, gen)
    run.param(**{f"sim_{label}_n_bad": info.n_bad,
                 f"sim_{label}_n_nonpositive_level": info.n_nonpositive_level})
    return paths, info


# ------------------------------------------------------------------------------------------
# Per fund
# ------------------------------------------------------------------------------------------

def fund_runs(run, f: str, cal) -> tuple[dict, dict]:
    terms = fund(f)
    K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
    q = q_schedule(f, cal)
    params = load_garch_params(f)
    rule = load_frozen_rule(f)
    target = load_target(f)
    spec = load_chosen_spec(f)
    policy = spec.policy(params)
    n = n_paths("test")
    out, facts = {}, {"spec": spec, "sigma1": float(params.sigma1), "rule_basis": rule.basis}

    # base and European exercise on the base paths --------------------------------------
    paths, info = simulate(run, n, cal, r, q, params, rng("test", f), f"{f}_base")
    run.seed_used("test", fund=f, n=n)
    out["base"] = evaluate(paths, rule.end(paths, B, K), policy, target, terms, info)
    out["european"] = evaluate(paths, EuropeanRule().end(paths, B, K), policy, target, terms, info)
    del paths

    # starting volatility -------------------------------------------------------------------
    for key, scale in (("vol_up", SC["vol_scale_up"]), ("vol_down", SC["vol_scale_down"])):
        p2 = dataclasses.replace(params, sigma1=float(scale) * params.sigma1)
        paths, info = simulate(run, n, cal, r, q, p2, rng("test", f), f"{f}_{key}")
        out[key] = evaluate(paths, rule.end(paths, B, K), policy, target, terms, info)
        del paths

    # distributions -------------------------------------------------------------------------
    if np.any(q > 0):
        for key, scale in (("dist_half", SCALE_DOWN), ("dist_up", SCALE_UP)):
            q2 = q_schedule(f, cal, scale=scale)
            paths, info = simulate(run, n, cal, r, q2, params, rng("test", f), f"{f}_{key}")
            out[key] = evaluate(paths, rule.end(paths, B, K), policy, target, terms, info)
            del paths

    # one-day gap ---------------------------------------------------------------------------
    date, worst = worst_day(f)
    gap = float(SC["gap_multiple"]) * worst
    t_gap = int(SC["gap_close"])
    paths, info = simulate_paths_with_gap(n, cal, r, q, params, rng("test", f), t_gap, gap)
    run.param(**{f"sim_{f}_gap_n_bad": info.n_bad, f"sim_{f}_gap_n_nonpositive_level":
                 info.n_nonpositive_level})
    e_gap = rule.end(paths, B, K)
    out["gap"] = evaluate(paths, e_gap, policy, target, terms, info)
    facts.update(worst_date=date, worst=worst, gap=gap, t_gap=t_gap,
                 gap_date=str(cal.dates[t_gap].astype("datetime64[D]")),
                 gap_alive_pct=100 * float((e_gap.tau >= t_gap).mean()),
                 gap_sigma_after_ann=100 * ANN * float(np.sqrt(np.mean(paths.sigma[t_gap] ** 2))))
    del paths, e_gap

    # filtered historical simulation ---------------------------------------------------------
    extra = int(SC["fhs_extra"])
    n_fit = n_paths("lsmc")
    for key, match in (("fhs", True), ("fhs_plain", False)):
        vol = fhs_vol(f, match_persistence=match)
        fitp, _ = simulate(run, n_fit, cal, r, q, vol, rng("lsmc", f, extra=extra), f"{f}_{key}_lsmc")
        rule_f = LSMCRule.fit(fitp, B, K, basis=rule.basis,
                              meta={"fund": f, "paths": f"FHS, match_persistence={match}",
                                    "seed": f"rng('lsmc', '{f}', extra={extra})", "by": NAME})
        del fitp
        p = rule_f.save(PATHS["cache"] / f"10_sensitivities_fhs_rule_{f}_{key}{SUFFIX}.npz")
        run.output(p)
        paths, info = simulate(run, n, cal, r, q, vol, rng("test", f, extra=extra), f"{f}_{key}")
        out[key] = evaluate(paths, rule_f.end(paths, B, K), policy, target, terms, info)
        out[f"{key}_frozen_rule"] = evaluate(paths, rule.end(paths, B, K), policy, target, terms, info)
        facts[f"{key}_persistence"] = vol.persistence
        facts[f"{key}_asym_scale"] = vol.asym_scale
        facts[f"{key}_in_sample"] = rule_f.in_sample_value
        del paths
    run.seed_used("lsmc", fund=f, n=2 * n_fit)
    run.seed_used("test", fund=f, n=2 * n)
    return out, facts


def diffs(out: dict, gamma: float) -> dict:
    """P*(run) - P*(reference) with its SE, per run; paired where the paths are shared."""
    d = {}
    for key, it in out.items():
        ref = REF.get(key, "base")
        if key == "base":
            d[key] = (0.0, 0.0, ref)
            continue
        pairing = RUNS[key][2]
        if pairing == "paired":
            dl, se = paired_diff(it["W"], out[ref]["W"], gamma)
        else:
            a, b = it["summary"], out[ref]["summary"]
            dl, se = independent_diff(a["L"], a["se_L"], b["L"], b["se_L"])
        d[key] = (dl, se, ref)
    return d


def mc_error(run, f: str, W: np.ndarray, s: dict, gamma: float) -> dict:
    nb = int(SC["n_batches"])
    se_batch, Lb = batch_means_se_L(W, gamma, nb)
    se_boot = bootstrap_se_L(W, gamma, N_BOOT, rng("bootstrap", f))
    run.seed_used("bootstrap", fund=f, n=N_BOOT)
    return {"fund": f, "n_paths": len(W), "L": s["L"], "se_L_delta": s["se_L"],
            "se_L_batch": se_batch, "n_batches": nb, "batch_size": len(W) // nb,
            "se_L_boot": se_boot, "n_boot": N_BOOT,
            "ratio_batch": se_batch / s["se_L"], "ratio_boot": se_boot / s["se_L"],
            "L_z": s["L"] / s["se_L"], "L_batch_min": float(Lb.min()), "L_batch_max": float(Lb.max()),
            "share_batches_L_positive": float(np.mean(Lb > 0))}


# ------------------------------------------------------------------------------------------
# Tables, figure, numbers
# ------------------------------------------------------------------------------------------

def label_of(key: str, facts: dict) -> str:
    if key == "gap":
        return (f"One-day gap of {100 * facts['gap']:.1f}% at close {facts['t_gap']} "
                f"({facts['gap_date']})")
    return RUNS[key][0]


def full_rows(f: str, out: dict, d: dict, facts: dict, terms: dict, gamma: float) -> list:
    rows = []
    for key, it in out.items():
        s, u = it["summary"], it["unhedged"]
        dl, se, ref = d[key]
        dU, seU = paired_diff(it["W_unhedged"], it["W"], gamma)
        rows.append({"fund": f, "run": key, "label": label_of(key, facts), "group": RUNS[key][1],
                     "pairing": RUNS[key][2], "reference": ref, "hedge": facts["spec"].key,
                     "n_paths": s["n_paths"],
                     **{k: s[k] for k in ("E_C", "se_E_C", "E_C_disc", "se_E_C_disc", "SD_W", "se_SD_W",
                                          "E_W", "se_E_W", "L", "se_L", "Pstar", "se_Pstar",
                                          "Pstar_payoff", "se_Pstar_payoff", "Pstar_costs",
                                          "Pstar_risk", "E_gains_disc", "se_E_gains_disc")},
                     "dPstar_vs_reference": dl, "se_dPstar": se, "z_dPstar": dl / se if se > 0 else 0.0,
                     "P": terms["P"], "premium_enough": s["L"] <= 0,
                     "unhedged_SD_W": u["SD_W"], "unhedged_L": u["L"], "unhedged_Pstar": u["Pstar"],
                     "se_unhedged_Pstar": u["se_Pstar"], "dL_unhedged_minus_hedged": dU,
                     "se_dL_unhedged_minus_hedged": seU,
                     "option_value": it["value"], "se_option_value": it["value_se"],
                     "pct_knocked_out": it["pct_knocked_out"],
                     "pct_exercised_early": it["pct_exercised_early"],
                     "clamp_pct": 100 * it["clamp"], "n_bad_draws": it["n_bad"],
                     "n_nonpositive_level": it["n_nonpositive"], "seconds": it["seconds"]})
    return rows


def pretty_rows(rows: list) -> pd.DataFrame:
    by = {r["run"]: r for r in rows}
    out = []
    for key in ["base"] + REPORTED:
        if key not in by:
            continue
        r = by[key]
        ch = "0" if key == "base" else f"{r['dPstar_vs_reference']:+.3f} ({r['se_dPstar']:.3f})"
        if r["pairing"] == "independent":
            ch += " ind."
        out.append({"Change": r["label"], "P*": f"{r['Pstar']:.3f}", "SE": f"{r['se_Pstar']:.3f}",
                    "P* minus base (SE)": ch, "P* - P": f"{r['L']:+.3f}",
                    "SD(W)": f"{r['SD_W']:.3f}", "E[C]": f"{r['E_C']:.3f}",
                    "Unhedged P*": f"{r['unhedged_Pstar']:.2f}"})
    return pd.DataFrame(out)


def figure(run, rows_all: list) -> None:
    df = pd.DataFrame(rows_all)
    order = ["base"] + REPORTED
    fig, axes = plt.subplots(1, len(FUNDS), figsize=(13, 4.8), sharey=True)
    ylabels = None
    for ax, f in zip(np.atleast_1d(axes), FUNDS):
        d = df[(df["fund"] == f) & df["run"].isin(order)].set_index("run")
        keys = [k for k in order if k in d.index or k.startswith("dist")]
        ypos = {k: i for i, k in enumerate(keys)}
        P = float(d["P"].iloc[0])
        base = float(d.loc["base", "Pstar"])
        main = [k for k in keys if k in d.index and k != "gap"]
        lo = min([P] + [d.loc[k, "Pstar"] - 2 * d.loc[k, "se_Pstar"] for k in main])
        hi = max([P] + [d.loc[k, "Pstar"] + 2 * d.loc[k, "se_Pstar"] for k in main])
        pad = 0.12 * (hi - lo) + 0.05
        lo, hi = lo - pad, hi + pad
        ax.axvline(P, color=REF_INK, lw=1.2, ls="--", zorder=1)
        ax.axvline(base, color=GRID, lw=1.6, zorder=0)
        for k in keys:
            y = ypos[k]
            if k not in d.index:
                ax.text(0.5 * (lo + hi), y, "no distributions", ha="center", va="center", fontsize=8,
                        color=TEXT_2)
                continue
            x, se = float(d.loc[k, "Pstar"]), float(d.loc[k, "se_Pstar"])
            col = GROUP_COLOUR[RUNS[k][1]]
            if x > hi:
                ax.annotate(f"{x:.2f} (off scale)", xy=(hi, y), xytext=(hi - 0.02 * (hi - lo), y),
                            ha="right", va="center", fontsize=8, color=TEXT,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
                continue
            ax.errorbar(x, y, xerr=2 * se, fmt="o", ms=7, color=col, ecolor=col, elinewidth=1.4,
                        capsize=0, zorder=3, mec="white", mew=1.0)
        ax.set_xlim(lo, hi)
        ax.text(P, -0.62, f"P = {P:.2f}", ha="center", va="center", fontsize=8, color=TEXT_2,
                bbox=dict(fc="white", ec="none", pad=1.0))
        ax.set_title(f"{f}: base P* {base:.2f}", fontsize=10, color=TEXT)
        ax.set_xlabel("P*, USD per contract", fontsize=9, color=TEXT)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(colors=TEXT_2, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        if ylabels is None:
            ylabels = keys
            names = {k: RUNS[k][0] for k in keys}
            names["gap"] = "One-day gap (1.5 x worst day)"
            ax.set_yticks(range(len(keys)))
            ax.set_yticklabels([names[k] for k in keys], fontsize=8.5, color=TEXT)
    np.atleast_1d(axes)[0].set_ylim(len(ylabels) - 0.5, -0.8)
    fig.suptitle("Required premium P* of each fund's chosen hedge when one input changes "
                 "(dots: P*; bars: 2 Monte Carlo SE; dashed line: premium received P)",
                 fontsize=10.5, color=TEXT)
    fig.tight_layout()
    run.save_figure(fig, FIGURE)
    plt.close(fig)


def register(run, f: str, out: dict, d: dict, facts: dict, mc: dict) -> None:
    S = src("")

    def num(key, value, desc, unit="USD", fmt=".3f", se=None, source=S):
        run.number(f"{f}.sens.{key}", value, se=se, unit=unit, fmt=fmt, desc=f"{f}: {desc}", source=source)

    hedge = facts["spec"].key
    n = out["base"]["summary"]["n_paths"]
    what = {
        "vol_up": f"starting volatility sigma1 x {SC['vol_scale_up']:g}, same innovations, frozen rule",
        "vol_down": f"starting volatility sigma1 x {SC['vol_scale_down']:g}, same innovations, frozen rule",
        "european": "holder exercises only at N, base paths",
        "dist_half": f"distribution yields x {SCALE_DOWN:g}, same innovations, frozen rule",
        "dist_up": f"distribution yields x {SCALE_UP:g}, same innovations, frozen rule",
        "fhs": "filtered historical simulation with persistence matched to GJR-t, exercise rule "
               "refitted on FHS paths",
        "fhs_plain": "filtered historical simulation with the fitted recursion unchanged, exercise "
                     "rule refitted on FHS paths",
        "gap": f"stress: total return {100 * facts['gap']:.1f}% (1.5 x the worst day, "
               f"{facts['worst_date']}) forced at close {facts['t_gap']} ({facts['gap_date']}) on "
               "every path, otherwise the base innovations",
    }
    for key in REPORTED:
        if key not in out:
            continue
        s = out[key]["summary"]
        dl, se, _ = d[key]
        kind = "paired SE (same innovations)" if RUNS[key][2] == "paired" else "independent-sample SE"
        num(f"Pstar_{key}", s["Pstar"], f"P* of the chosen hedge ({hedge}), {what[key]}; "
            f"{n:,} paths", se=s["se_Pstar"])
        num(f"dPstar_{key}", dl, f"P* under '{key}' minus the base P* (F.hedged.Pstar), {kind}",
            se=se, fmt="+.3f")
    for key in ("fhs", "fhs_plain"):
        dl, se, _ = d[f"{key}_frozen_rule"]
        num(f"dPstar_{key}_rule", -dl, f"FHS paths ({key}): P* with the refitted exercise rule minus "
            "P* with the frozen GJR-t rule, same paths, paired SE", se=se, fmt="+.3f")
    num("sigma1_ann", 100 * ANN * facts["sigma1"], "base starting volatility sigma1 at 19 Nov 2026, "
        "annualized (GJR-GARCH-t fit)", unit="percent", fmt=".1f")
    num("worst_day_pct", 100 * facts["worst"], f"lowest daily total return in the fund's history "
        f"through 19 Nov 2026 ({facts['worst_date']})", unit="percent", fmt=".1f")
    num("gap_return_pct", 100 * facts["gap"], f"one-day total return forced in the gap stress at "
        f"close {facts['t_gap']} ({facts['gap_date']})", unit="percent", fmt=".1f")
    M = src("_mc_error")
    num("mc_se_L_delta", mc["se_L_delta"], "Monte Carlo SE of L = P* - P on the base paths, delta "
        "method (as F.hedged.L)", fmt=".4f", source=M)
    num("mc_se_L_batch", mc["se_L_batch"], f"Monte Carlo SE of L on the base paths by batch means "
        f"({mc['n_batches']} batches of {mc['batch_size']:,} paths)", fmt=".4f", source=M)
    num("mc_se_L_boot", mc["se_L_boot"], f"Monte Carlo SE of L on the base paths by bootstrap "
        f"({mc['n_boot']} resamples of the paths)", fmt=".4f", source=M)
    num("L_z", mc["L_z"], "L / SE(L) on the base paths: how many Monte Carlo SEs separate P* from P",
        unit="", fmt=".1f", source=M)


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------

def base_from_07(f: str) -> float | None:
    path = PATHS["numbers"] / f"07_hedge_selection{SUFFIX}.csv"
    if not path.exists():
        return None
    tab = pd.read_csv(path).set_index("key")
    key = f"{f}.hedged.Pstar"
    return float(tab.loc[key, "value"]) if key in tab.index else None


def fund_checks(checks: list, f: str, out: dict, d: dict, mc: dict, facts: dict) -> None:
    ref = base_from_07(f)
    Pb = out["base"]["summary"]["Pstar"]
    if ref is None:
        check(checks, f, "base_reproduces_07", float("nan"), BASE_TOL, None if QUICK else False,
              "base P* equals 07's F.hedged.Pstar (same paths, rule and hedge)",
              note=f"outputs/numbers/07_hedge_selection{SUFFIX}.csv missing")
    else:
        gap = Pb - ref
        check(checks, f, "base_reproduces_07", gap, BASE_TOL, abs(gap) <= BASE_TOL,
              "base P* minus 07's F.hedged.Pstar (same paths, rule and hedge)",
              note=f"07 {ref:.9f}, here {Pb:.9f}")
    for key, it in out.items():
        s = it["summary"]
        z = s["E_gains_disc"] / s["se_E_gains_disc"] if s["se_E_gains_disc"] > 0 else 0.0
        enforce = not QUICK and key != "gap"
        check(checks, f, f"gains_zero: {key}", z, Z_MAX, (abs(z) <= Z_MAX) if enforce else None,
              "mean discounted hedging gains / SE (drift condition)" +
              ("; reported only: the forced gap breaks it at one close" if key == "gap" else ""),
              note=f"{s['E_gains_disc']:+.4f} (SE {s['se_E_gains_disc']:.4f})")
        split = s["Pstar_payoff"] + s["Pstar_costs"] - s["E_gains_disc"] + s["Pstar_risk"]
        err = abs(s["Pstar"] - split)
        check(checks, f, f"pstar_split: {key}", err, SPLIT_TOL, err <= SPLIT_TOL,
              "|P* - (payoff + costs - gains + (gamma/2) Var(W))|")
    for name, ratio, tol in (("se_batch_vs_delta", mc["ratio_batch"], float(SC["batch_ratio_tol"])),
                             ("se_boot_vs_delta", mc["ratio_boot"], float(SC["boot_ratio_tol"]))):
        check(checks, f, name, ratio, tol, None if QUICK else abs(ratio - 1) <= tol,
              "SE of L by batch means or bootstrap / delta-method SE, within 1 +- tol")
    check(checks, f, "verdict_vs_mc_error", mc["L_z"], Z_MAX, None,
          "reported: L / SE(L) on the base paths; |z| > z_max means Monte Carlo error cannot flip "
          "the verdict on the premium", note=f"L {mc['L']:+.4f} (SE {mc['se_L_delta']:.4f})")
    for key, sign in EXPECT.items():
        if key in d:
            dl, se, _ = d[key]
            check(checks, f, f"direction: {key}", dl / se if se > 0 else 0.0, float("nan"), None,
                  f"reported: expected sign of P*({key}) - P*(base) is {'+' if sign > 0 else '-'}; "
                  f"matches: {np.sign(dl) == sign}", note=f"{dl:+.4f} (SE {se:.4f})")
    for key in ("fhs", "fhs_plain"):
        a, b = out[key], out[f"{key}_frozen_rule"]
        dv = a["value_path"] - b["value_path"]
        m, se = float(dv.mean()), float(dv.std(ddof=1) / math.sqrt(len(dv)))
        check(checks, f, f"fhs_refit_rule_value: {key}", m / se if se > 0 else 0.0, -Z_MAX, None,
              "reported: option value under the rule refitted on FHS paths minus under the frozen "
              "GJR-t rule, same FHS test paths, paired z (expected >= -z_max)",
              note=f"{m:+.4f} (SE {se:.4f})")
    for key, it in out.items():
        check(checks, f, f"clamp_pct: {key}", 100 * it["clamp"], float("nan"), None,
              "reported: percent of live states whose volatility input the lattice table clamps",
              note=f"bad draws {it['n_bad']}")


def main() -> None:
    with RunRecord(NAME, "P* when one input changes, and Monte Carlo error on P* - P (T17)") as run:
        t_start = time.time()
        cal = contract_calendar()
        for p in [PATHS["tables"] / "garch_fits.csv", PATHS["tables"] / f"hedge_choice{SUFFIX}.csv"]:
            run.input(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        run.param(**{f"sens_{k}": v for k, v in SC.items()}, n_test=n_paths("test"),
                  n_lsmc=n_paths("lsmc"), n_boot_used=N_BOOT, scale_down=SCALE_DOWN, scale_up=SCALE_UP)
        rows_all, mc_all, checks = [], [], []
        for f in FUNDS:
            t0 = time.time()
            for kind, stem in (("rule", f"06_exercise_rule_{f}"), ("target", f"02_lattice_grid_{f}")):
                p = PATHS["cache"] / f"{stem}{SUFFIX}.npz"
                if p.exists():
                    run.input(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), note=f"{kind} for {f}")
            terms = fund(f)
            gamma = float(terms["gamma"])
            out, facts = fund_runs(run, f, cal)
            d = diffs(out, gamma)
            mc = mc_error(run, f, out["base"]["W"], out["base"]["summary"], gamma)
            mc_all.append(mc)
            rows = full_rows(f, out, d, facts, terms, gamma)
            rows_all += rows
            run.save_table(pretty_rows(rows), report_table(f))
            fund_checks(checks, f, out, d, mc, facts)
            register(run, f, out, d, facts, mc)
            run.param(**{f"{f}_hedge": facts["spec"].key, f"{f}_gap_date": facts["gap_date"],
                         f"{f}_gap_alive_pct": facts["gap_alive_pct"],
                         f"{f}_gap_sigma_after_ann_pct": facts["gap_sigma_after_ann"],
                         f"{f}_fhs_persistence": facts["fhs_persistence"],
                         f"{f}_fhs_plain_persistence": facts["fhs_plain_persistence"],
                         f"{f}_seconds": round(time.time() - t0, 1)})
            line = ", ".join(f"{k} {out[k]['summary']['Pstar']:.3f}" for k in ["base"] + REPORTED if k in out)
            print(f"{f}: P* {line}; L z {mc['L_z']:.1f}; SE batch/delta {mc['ratio_batch']:.2f}, "
                  f"boot/delta {mc['ratio_boot']:.2f}; {time.time() - t0:.0f} s", flush=True)
            del out
        run.save_table(pd.DataFrame(rows_all), TABLES[""])
        run.save_table(pd.DataFrame(mc_all), TABLES["_mc_error"])
        figure(run, rows_all)
        n = n_paths("test")
        run.number("sens.n_paths", n, unit="paths", fmt=".0f", source=src(""),
                   desc="paths per fund behind every sensitivity run")
        run.number("sens.n_paths_fhs_fit", n_paths("lsmc"), unit="paths", fmt=".0f", source=src(""),
                   desc="FHS paths per fund and variant on which the exercise rule is refitted")
        run.number("sens.vol_scale_up", float(SC["vol_scale_up"]), unit="", fmt=".2f", source=src(""),
                   desc="factor on the starting volatility sigma1 in the vol_up run")
        run.number("sens.vol_scale_down", float(SC["vol_scale_down"]), unit="", fmt=".2f", source=src(""),
                   desc="factor on the starting volatility sigma1 in the vol_down run")
        run.number("sens.gap_close", int(SC["gap_close"]), unit="close", fmt=".0f", source=src(""),
                   desc="close at which the gap stress forces its one-day return")
        ck = pd.DataFrame(checks)
        run.save_table(ck, TABLES["_checks"])
        run.param(seconds_total=round(time.time() - t_start, 1))
        with pd.option_context("display.width", 200, "display.max_colwidth", 50):
            print(ck[["fund", "check", "value", "bound", "result"]].to_string(index=False))
        failed = ck[ck["result"] == "fail"]
        if len(failed):
            raise RuntimeError("sensitivity checks failed:\n" + failed.to_string(index=False))


if __name__ == "__main__":
    main()
