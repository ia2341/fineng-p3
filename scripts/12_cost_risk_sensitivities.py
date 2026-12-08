"""12: P* under other trading costs c and risk aversions gamma, for the advice section (step 2).

The handout fixes c = 0.005 and gamma = 0.2 ([contract]). This script asks how far the verdict
on each premium rests on those two inputs. For each fund and each changed input ([cost_risk]:
c in {c_vlow, c_low, c_high} with gamma at base; gamma in {gamma_low, gamma_high} with c at
base) it reports two views:

- fixed: 07's chosen hedge (src.hedge_choice.load_chosen_spec), the same policy object 07 used,
  so a Whalley-Wilmott band keeps its own c and gamma at base. It runs on 07's test paths
  (n_paths("test") paths from rng("test", fund)) with the frozen exercise rule
  (src.exercise.load_frozen_rule), so it is paired with the base. Only the account's c, or the
  gamma in the loss, changes. Under another gamma the positions and W do not change, so
  P*(gamma) = P - mean(W) + (gamma/2) var(W) from the base W (src.cost_risk.pstar_at_gamma),
  checked against src.engine.summarize at that gamma.
- retuned: the chosen family and volatility input searched again under the new input on 07's
  training paths ([hedge] n_train paths from rng("train", fund)), over [hedge]'s grids in 07's
  order (src.cost_risk.search_family mirrors 07's tune: fixed band and Whalley-Wilmott over
  their grids; scaled delta by coordinate search from k = 1 and the fixed band's best w). The
  new c and gamma reach the account, the loss and the policy where it reads them
  (Whalley-Wilmott's half-width). Other families are not searched again. The retuned hedge is
  then scored on the test paths, paired with the fixed hedge.

Book, gamma only: P*_book at gamma_low and gamma_high from 09's saved mean and SD of W_book for
the base case (outputs/tables/book_results.csv, t copula, each fund's own hedge), with the exact
SE from 09's saved SEs (src.cost_risk.pstar_at_gamma_from_moments). A change in c would need
09's joint paths rerun; it is not done here.

Break-even inputs, for the fixed hedge: gamma* = 2 E[W] / Var(W) (src.cost_risk.gamma_breakeven) and
the c* at which L = 0, exact because W is linear in c when positions are fixed
(src.cost_risk.c_breakeven), each with a delta-method SE; gamma* for the book from 09's moments.

Checks (outputs/tables/cost_risk_checks.csv; at full size the script stops if one fails):
the fixed base reproduces 07's F.hedged.Pstar (1e-9); the retuned search at base c and gamma
returns 07's chosen hedge (so the search is 07's); the P* split (1e-9) for every run; the
closed-form P*(gamma) and its SE equal summarize at that gamma (1e-9); for the fixed hedge
W(c) = W(c0) - (c / c0 - 1) C_disc(c0) (1e-9); mean discounted hedging gains within z_max SE of
zero for every run; L = 0 at gamma* and with the account rerun at c* (1e-9); the book's closed form at base gamma reproduces 09's P*_book and SE (1e-9).
Reported only: retuned parameters at a grid end; retuned L not above fixed L on the training
paths; directions (higher c and higher gamma raise P*).

Reads:  outputs/cache/02_lattice_grid_<fund>.npz, outputs/cache/06_exercise_rule_<fund>.npz,
        outputs/tables/hedge_choice.csv (07), outputs/tables/garch_fits.csv (03),
        outputs/numbers/07_hedge_selection.csv (base check), outputs/tables/book_results.csv (09),
        config.toml [cost_risk] [hedge] [contract] [simulation]
Writes: outputs/tables/cost_risk_sensitivities, cost_risk_<fund>_report, cost_risk_book,
        cost_risk_breakeven, cost_risk_checks (each [_quick].csv),
        outputs/figures/cost_risk_sensitivities[_quick].png,
        outputs/runs/12_cost_risk_sensitivities[_quick]_run.json,
        outputs/numbers/12_cost_risk_sensitivities[_quick].csv
Seeds:  train (retuning, [hedge] n_train paths); test (every reported number)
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

from src.config import CFG, CONTRACT, FUNDS, PATHS, fund, n_paths, quick_mode, rng  # noqa: E402
from src.cost_risk import (Scenario, TrainScorer, at_grid_end, build_policy,  # noqa: E402
                           c_breakeven, gamma_breakeven, gamma_breakeven_from_moments, paired_dL,
                           policy_key, pstar_at_gamma, pstar_at_gamma_from_moments, search_family,
                           ww_width_factor)
from src.distributions import q_schedule  # noqa: E402
from src.engine import run_account, summarize  # noqa: E402
from src.exercise import load_frozen_rule  # noqa: E402
from src.hedge_choice import HedgeSpec, load_chosen_spec  # noqa: E402
from src.lattice import load_target  # noqa: E402
from src.models import load_garch_params  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.simulate import simulate_paths_with_info  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

NAME = Path(__file__).stem
CR, HC = CFG["cost_risk"], CFG["hedge"]
QUICK = quick_mode()
SUFFIX = "_quick" if QUICK else ""
Z_MAX = float(CR["z_max"])
N_TRAIN = int(HC["n_train_quick"] if QUICK else HC["n_train"])
C0, G0 = float(CONTRACT["c"]), float(CONTRACT["gamma"])
TOL = 1e-9
GRIDS = {k: HC[k] for k in ("fixed_band_w", "whalley_wilmott_k", "scaled_k", "scaled_w", "scaled_rounds")}
TABLES = {k: f"cost_risk_{k}{SUFFIX}" for k in ("sensitivities", "book", "breakeven", "checks")}
FIGURE = f"cost_risk_sensitivities{SUFFIX}"

SCEN = [Scenario("base", C0, G0),
        Scenario("c_vlow", float(CR["c_vlow"]), G0), Scenario("c_low", float(CR["c_low"]), G0),
        Scenario("c_high", float(CR["c_high"]), G0),
        Scenario("gamma_low", C0, float(CR["gamma_low"])), Scenario("gamma_high", C0, float(CR["gamma_high"]))]
BY = {s.name: s for s in SCEN}
CHANGED = [s for s in SCEN if s.name != "base"]


def label(s: Scenario) -> str:
    if s.name == "base":
        return f"Base (c = {s.c:g}; gamma = {s.gamma:g})"
    if s.name.startswith("c_"):
        return f"c = {s.c:g} ({1e4 * s.c:g} bp)"
    return f"gamma = {s.gamma:g}"


# figure colours, as 10: text inks, a recessive grid, categorical slots in fixed order
TEXT, TEXT_2, GRID, REF_INK = "#191919", "#666666", "#e8e8e8", "#9c9c9c"
VIEW_COLOUR = {"fixed": "#257de0", "retuned": "#f47230"}


def src(kind: str) -> str:
    return f"outputs/tables/{TABLES[kind]}.csv"


def report_table(f: str) -> str:
    return f"cost_risk_{f}_report{SUFFIX}"


def check(rows: list, f: str, name: str, value: float, bound: float, passed, criterion: str,
          note: str = "") -> None:
    """passed=None: reported without a pass or fail (quick runs, or no criterion)."""
    rows.append({"fund": f, "check": name, "value": value, "bound": bound,
                 "result": "reported" if passed is None else ("pass" if passed else "fail"),
                 "criterion": criterion, "note": note})


def simulate(run, n, cal, r, q, params, gen, lab: str):
    paths, info = simulate_paths_with_info(n, cal, r, q, params, gen)
    run.param(**{f"sim_{lab}_n_bad": info.n_bad, f"sim_{lab}_n_nonpositive_level": info.n_nonpositive_level})
    return paths


# ------------------------------------------------------------------------------------------
# Per fund
# ------------------------------------------------------------------------------------------

def fund_runs(run, f: str, cal, checks: list) -> tuple[list, dict]:
    t0 = time.time()
    terms = fund(f)
    P, K, B, r = float(terms["P"]), float(terms["K"]), float(terms["B"]), float(terms["r"])
    q = q_schedule(f, cal)
    params = load_garch_params(f)
    rule = load_frozen_rule(f)
    target = load_target(f)
    spec = load_chosen_spec(f)
    c_values = sorted({s.c for s in SCEN})

    # retune on the training paths ---------------------------------------------------------
    train = simulate(run, N_TRAIN, cal, r, q, params, rng("train", f), f"{f}_train")
    run.seed_used("train", fund=f, n=N_TRAIN)
    score = TrainScorer(train, rule.end(train, B, K), target, params, P, K, c_values)
    retuned, train_stats = {}, {}
    for s in SCEN:
        ret = search_family(score, spec.family, spec.vol_input, s, GRIDS)
        retuned[s.name] = ret
        W_r = score.W_retuned(ret, s)
        W_f = score.w_of(spec, s.c, C0, G0)
        d, se = paired_dL(W_r, s.gamma, W_f, s.gamma)
        train_stats[s.name] = {"train_L_retuned": float(-W_r.mean() + 0.5 * s.gamma * np.var(W_r, ddof=1)),
                               "train_L_fixed": float(-W_f.mean() + 0.5 * s.gamma * np.var(W_f, ddof=1)),
                               "train_dL_retuned_vs_fixed": d, "train_se_dL": se}
    n_pos_train = score.n_positions
    del score, train
    t_train = time.time() - t0

    # test paths: fixed hedge at every c, unhedged, retuned hedges ------------------------------
    n = n_paths("test")
    test = simulate(run, n, cal, r, q, params, rng("test", f), f"{f}_test")
    run.seed_used("test", fund=f, n=n)
    ending = rule.end(test, B, K)
    H = spec.policy(params).positions(test, ending, target)          # 07's policy object
    fixed_res = {c: run_account(test, H, ending, P, K, c) for c in c_values}
    W0, D0 = fixed_res[C0].W, fixed_res[C0].C_disc
    g_be, se_g_be = gamma_breakeven(W0)
    c_be, se_c_be = c_breakeven(W0, D0, C0, G0)
    L_at_c_be = (summarize(run_account(test, H, ending, P, K, c_be), P, G0)["L"]
                 if np.isfinite(c_be) and c_be > 0 else float("nan"))
    del H
    unh = run_account(test, np.zeros_like(test.I), ending, P, K, C0)
    base_pk = policy_key(spec, C0, G0)
    ret_res = {}
    for s in SCEN:
        rs = retuned[s.name]
        if policy_key(rs, s.c, s.gamma) == base_pk:
            ret_res[s.name] = fixed_res[s.c]
            continue
        Hr = build_policy(rs, params, s.c, s.gamma).positions(test, ending, target)
        ret_res[s.name] = run_account(test, Hr, ending, P, K, s.c)
        del Hr
    del test

    # rows -----------------------------------------------------------------------------------
    base = fixed_res[C0]
    rows = []
    for s in SCEN:
        for view in ("fixed", "retuned"):
            res = fixed_res[s.c] if view == "fixed" else ret_res[s.name]
            sp = spec if view == "fixed" else retuned[s.name]
            sm = summarize(res, P, s.gamma)
            d_b, se_b = paired_dL(res.W, s.gamma, W0, G0)
            d_f, se_f = paired_dL(res.W, s.gamma, fixed_res[s.c].W, s.gamma)
            pu, seu = pstar_at_gamma(unh.W, P, s.gamma)
            if sp.family == "whalley_wilmott":
                pol_c, pol_g = (C0, G0) if view == "fixed" else (s.c, s.gamma)
                band = float(sp.k) * ww_width_factor(pol_c, pol_g, C0, G0) / float(spec.k)
            else:
                band = float("nan")
            ends = at_grid_end(sp, GRIDS) if view == "retuned" else []
            rows.append({
                "fund": f, "scenario": s.name, "label": label(s),
                "input": "base" if s.name == "base" else s.name.split("_")[0],
                "c": s.c, "gamma": s.gamma, "view": view, "hedge": sp.key, **sp.row(),
                "ww_band_vs_base": band, "same_as_fixed": sp.key == spec.key and view == "retuned"
                and policy_key(sp, s.c, s.gamma) == base_pk,
                "n_paths": sm["n_paths"],
                **{k: sm[k] for k in ("E_C", "se_E_C", "E_C_disc", "se_E_C_disc", "SD_W", "se_SD_W",
                                      "E_W", "se_E_W", "L", "se_L", "Pstar", "se_Pstar", "Pstar_payoff",
                                      "se_Pstar_payoff", "Pstar_costs", "Pstar_risk", "E_gains_disc",
                                      "se_E_gains_disc")},
                "dPstar_vs_base": d_b, "se_dPstar_vs_base": se_b,
                "dPstar_vs_fixed": d_f, "se_dPstar_vs_fixed": se_f,
                "P": P, "premium_enough": bool(sm["L"] <= 0), "z_L": sm["L"] / sm["se_L"],
                "unhedged_Pstar": pu, "se_unhedged_Pstar": seu,
                **(train_stats[s.name] if view == "retuned" else {}),
                "at_grid_end": "; ".join(ends)})

    # checks ---------------------------------------------------------------------------------
    by = {(r_["scenario"], r_["view"]): r_ for r_ in rows}
    ref = base_from_07(f)
    Pb = by[("base", "fixed")]["Pstar"]
    if ref is None:
        check(checks, f, "base_reproduces_07", float("nan"), TOL, None if QUICK else False,
              "fixed base P* equals 07's F.hedged.Pstar", note="07's numbers file missing")
    else:
        check(checks, f, "base_reproduces_07", Pb - ref, TOL, abs(Pb - ref) <= TOL,
              "fixed base P* minus 07's F.hedged.Pstar (same paths, rule and hedge)",
              note=f"07 {ref:.9f}, here {Pb:.9f}")
    rb = retuned["base"]
    check(checks, f, "base_retune_is_07_choice", float(rb.key != spec.key), 0.0,
          None if QUICK else rb.key == spec.key,
          "the retuned search at base c and gamma returns 07's chosen hedge (the search is 07's)",
          note=f"retuned {rb.key}; 07 {spec.key}")
    for r_ in rows:
        tag = f"{r_['scenario']} {r_['view']}"
        split = r_["Pstar_payoff"] + r_["Pstar_costs"] - r_["E_gains_disc"] + r_["Pstar_risk"]
        err = abs(r_["Pstar"] - split)
        check(checks, f, f"pstar_split: {tag}", err, TOL, err <= TOL,
              "|P* - (payoff + costs - gains + (gamma/2) Var(W))|")
        z = r_["E_gains_disc"] / r_["se_E_gains_disc"] if r_["se_E_gains_disc"] > 0 else 0.0
        check(checks, f, f"gains_zero: {tag}", z, Z_MAX, None if QUICK else abs(z) <= Z_MAX,
              "mean discounted hedging gains / SE (drift condition)",
              note=f"{r_['E_gains_disc']:+.4f} (SE {r_['se_E_gains_disc']:.4f})")
    for s in SCEN:
        if s.name.startswith("gamma"):
            pc, sec = pstar_at_gamma(W0, P, s.gamma)
            sm = summarize(base, P, s.gamma)
            err = max(abs(pc - sm["Pstar"]), abs(sec - sm["se_Pstar"]))
            check(checks, f, f"gamma_closed_form: {s.name}", err, TOL, err <= TOL,
                  "closed-form P*(gamma) = P - mean(W) + (gamma/2) var(W) and its SE, from the base W, "
                  "minus src.engine.summarize at that gamma", note=f"P* {pc:.6f} (SE {sec:.6f})")
        if s.name.startswith("c_"):
            pred = W0 - (s.c / C0 - 1.0) * base.C_disc
            err = float(np.max(np.abs(fixed_res[s.c].W - pred)))
            check(checks, f, f"c_linear: {s.name}", err, TOL, err <= TOL,
                  "fixed hedge: max over paths of |W(c) - (W(c0) - (c/c0 - 1) C_disc(c0))|")
    L_g = pstar_at_gamma(W0, P, g_be)[0] - P
    check(checks, f, "gamma_breakeven_gives_L_zero", L_g, TOL, abs(L_g) <= TOL,
          "fixed hedge: L at gamma* = 2 mean(W) / var(W), from the base W", note=f"gamma* {g_be:.6f}")
    if np.isfinite(L_at_c_be):
        check(checks, f, "c_breakeven_gives_L_zero", L_at_c_be, TOL, abs(L_at_c_be) <= TOL,
              "fixed hedge: L with the account rerun at c* (src.engine.run_account)", note=f"c* {c_be:.6f}")
    for s in CHANGED:
        e = by[(s.name, "retuned")]["at_grid_end"]
        check(checks, f, f"retuned_inside_grid: {s.name}", float(bool(e)), 0.0, None,
              "reported: the retuned parameters are not at the end of their grid", note=e)
        ts = train_stats[s.name]
        check(checks, f, f"retuned_not_worse_on_train: {s.name}", ts["train_dL_retuned_vs_fixed"], 0.0,
              None, "reported: L retuned minus L fixed on the training paths (<= 0 when the search "
              "visits the fixed hedge)", note=f"SE {ts['train_se_dL']:.4f}")
    for view in ("fixed", "retuned"):
        for lo, hi in (("c_vlow", "c_low"), ("c_low", "base"), ("base", "c_high"),
                       ("gamma_low", "base"), ("base", "gamma_high")):
            a, b = by[(lo, view)], by[(hi, view)]
            dd = b["Pstar"] - a["Pstar"]
            check(checks, f, f"direction {view}: {lo} -> {hi}", dd, 0.0, None,
                  f"reported: P* rises from {lo} to {hi}; matches: {dd > 0}")

    facts = {"spec": spec, "retuned": {k: v.key for k, v in retuned.items()},
             "breakeven": {"fund": f, "hedge": spec.key, "P": P, "L_base": by[("base", "fixed")]["L"],
                           "gamma_breakeven": g_be, "se_gamma_breakeven": se_g_be,
                           "c_breakeven": c_be, "se_c_breakeven": se_c_be, "L_at_c_breakeven": L_at_c_be},
             "n_positions_train": n_pos_train, "seconds_train": round(t_train, 1),
             "seconds": round(time.time() - t0, 1)}
    return rows, facts


def base_from_07(f: str) -> float | None:
    path = PATHS["numbers"] / f"07_hedge_selection{SUFFIX}.csv"
    if not path.exists():
        return None
    tab = pd.read_csv(path).set_index("key")
    key = f"{f}.hedged.Pstar"
    return float(tab.loc[key, "value"]) if key in tab.index else None


# ------------------------------------------------------------------------------------------
# Book, gamma only
# ------------------------------------------------------------------------------------------

def book_rows(checks: list) -> list | None:
    path = PATHS["tables"] / f"book_results{SUFFIX}.csv"
    if not path.exists():
        return None
    tab = pd.read_csv(path)
    row = tab[(tab["role"] == "base") & (tab["candidate"] == "base")]
    if len(row) != 1:
        return None
    b = row.iloc[0]
    P_book = float(CFG["book"]["premium"])
    n = int(b["n_paths"])
    args = dict(E_W=float(b["E_W"]), SD_W=float(b["SD_W"]), se_E_W=float(b["se_E_W"]),
                se_SD_W=float(b["se_SD_W"]), se_L0=float(b["se_L"]), gamma0=G0, n=n)
    p0, se0 = pstar_at_gamma_from_moments(P_book, gamma=G0, **args)
    err = max(abs(p0 - float(b["Pstar"])), abs(se0 - float(b["se_Pstar"])))
    check(checks, "book", "book_closed_form_reproduces_09", err, TOL, err <= TOL,
          "closed-form P*_book and SE at base gamma from 09's saved moments minus 09's P*_book and SE",
          note=f"09 {float(b['Pstar']):.9f} ({float(b['se_Pstar']):.6f})")
    g_be, se_g_be = gamma_breakeven_from_moments(args["E_W"], args["SD_W"], args["se_E_W"], args["se_SD_W"],
                                                 args["se_L0"], G0, n)
    out = []
    for s in [BY["base"], BY["gamma_low"], BY["gamma_high"]]:
        p, se = pstar_at_gamma_from_moments(P_book, gamma=s.gamma, **args)
        dp = 0.5 * (s.gamma - G0) * float(b["SD_W"]) ** 2
        se_dp = abs(s.gamma - G0) * float(b["SD_W"]) * float(b["se_SD_W"])
        out.append({"scenario": s.name, "label": label(s), "gamma": s.gamma, "c": C0,
                    "joint_model": b["joint_model"], "hedge": "each fund's own 07 hedge", "n_paths": n,
                    "E_W": float(b["E_W"]), "SD_W": float(b["SD_W"]), "Pstar": p, "se_Pstar": se,
                    "dPstar_vs_base": dp, "se_dPstar_vs_base": se_dp, "P_book": P_book,
                    "L": p - P_book, "premium_enough": bool(p <= P_book),
                    "gamma_breakeven": g_be, "se_gamma_breakeven": se_g_be})
    return out


# ------------------------------------------------------------------------------------------
# Tables, figure, numbers
# ------------------------------------------------------------------------------------------

def pretty_rows(rows: list) -> pd.DataFrame:
    out = []
    for r_ in rows:
        if r_["scenario"] == "base" and r_["view"] == "retuned":
            continue
        if r_["view"] == "fixed":
            view = "07 hedge" if r_["scenario"] == "base" else "Fixed"
        else:
            view = "Retuned"
        hedge = HedgeSpec.from_row(r_).label
        ch = "0" if r_["scenario"] == "base" else f"{r_['dPstar_vs_base']:+.3f} ({r_['se_dPstar_vs_base']:.3f})"
        vf = "" if r_["view"] == "fixed" else f"{r_['dPstar_vs_fixed']:+.3f} ({r_['se_dPstar_vs_fixed']:.3f})"
        out.append({"Input": r_["label"], "Hedge view": view, "Hedge": hedge,
                    "P* (SE)": f"{r_['Pstar']:.3f} ({r_['se_Pstar']:.3f})", "P* minus base (SE)": ch,
                    "Retuned minus fixed (SE)": vf, "P* - P": f"{r_['L']:+.3f}",
                    "Premium enough": "yes" if r_["premium_enough"] else "no",
                    "E[C]": f"{r_['E_C']:.3f}", "SD(W)": f"{r_['SD_W']:.3f}"})
    return pd.DataFrame(out)


def figure(run, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, len(FUNDS), figsize=(13, 7.4))
    for j, f in enumerate(FUNDS):
        d = df[df["fund"] == f]
        P = float(d["P"].iloc[0])
        for i, (inp, xs) in enumerate((("c", ["c_vlow", "c_low", "base", "c_high"]),
                                       ("gamma", ["gamma_low", "base", "gamma_high"]))):
            ax = axes[i, j]
            ax.axhline(P, color=REF_INK, lw=1.2, ls="--", zorder=1)
            for k, view in enumerate(("fixed", "retuned")):
                sub = d[(d["view"] == view)].set_index("scenario").loc[xs]
                x = sub[inp].to_numpy(float) * (0.96 if k == 0 else 1.04)
                ax.errorbar(x, sub["Pstar"], yerr=2 * sub["se_Pstar"], fmt="o-" if k == 0 else "^-", ms=6,
                            color=VIEW_COLOUR[view], lw=1.4, elinewidth=1.4, capsize=0, zorder=3,
                            mec="white", mew=0.8,
                            label="07's hedge held fixed" if view == "fixed" else "retuned in its family")
            ax.set_xscale("log")
            vals = d[d["scenario"].isin(xs)][inp].unique()
            ax.set_xticks(sorted(vals))
            ax.set_xticklabels([f"{v:g}" for v in sorted(vals)])
            ax.minorticks_off()
            base = BY["base"].c if inp == "c" else BY["base"].gamma
            ax.axvline(base, color=GRID, lw=1.6, zorder=0)
            ax.text(0.02, 0.95, f"P = {P:.2f}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=8, color=TEXT_2)
            ax.set_xlabel("trading cost c (share of value traded)" if inp == "c"
                          else "risk aversion gamma (per dollar)", fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel("P*, USD per contract", fontsize=9, color=TEXT)
            if i == 0:
                ax.set_title(f"{f}", fontsize=10, color=TEXT)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.tick_params(colors=TEXT_2, labelsize=8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(GRID)
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Required premium P* when the trading cost or the risk aversion differs from the "
                 "handout's (bars: 2 SE of each P*; differences are paired and far more precise; dashed: premium P)",
                 fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    run.save_figure(fig, FIGURE)
    plt.close(fig)


def register(run, f: str, rows: list) -> None:
    S = src("sensitivities")

    def num(key, value, desc, unit="USD", fmt=".3f", se=None):
        run.number(f"{f}.sens.{key}", value, se=se, unit=unit, fmt=fmt, desc=f"{f}: {desc}", source=S)

    by = {(r_["scenario"], r_["view"]): r_ for r_ in rows}
    n = by[("base", "fixed")]["n_paths"]
    for s in CHANGED:
        fx, rt = by[(s.name, "fixed")], by[(s.name, "retuned")]
        what = f"{label(s)}, other input at base"
        num(f"Pstar_{s.name}", fx["Pstar"], f"P* of 07's hedge held fixed ({fx['hedge']}), {what}; "
            f"{n:,} test paths", se=fx["se_Pstar"])
        num(f"dPstar_{s.name}", fx["dPstar_vs_base"], f"P* of 07's hedge under {what} minus the base "
            "P* (F.hedged.Pstar), same paths, paired SE", se=fx["se_dPstar_vs_base"], fmt="+.3f")
        num(f"L_{s.name}", fx["L"], f"L = P* - P of 07's hedge held fixed, {what}", se=fx["se_L"], fmt="+.3f")
        num(f"Pstar_{s.name}_retuned", rt["Pstar"], f"P* of the hedge retuned within its family "
            f"({rt['hedge']}) under {what}; tuned on {N_TRAIN:,} training paths, {n:,} test paths",
            se=rt["se_Pstar"])
        num(f"dPstar_{s.name}_retuned", rt["dPstar_vs_fixed"], f"P* retuned minus P* fixed, {what}, "
            "same test paths, paired SE", se=rt["se_dPstar_vs_fixed"], fmt="+.3f")
        num(f"L_{s.name}_retuned", rt["L"], f"L = P* - P of the retuned hedge, {what}", se=rt["se_L"],
            fmt="+.3f")
        if not np.isnan(rt["k"]):
            num(f"k_{s.name}_retuned", rt["k"], f"retuned multiplier k ({rt['family']}), {what}", unit="",
                fmt=".3g")
        if not np.isnan(rt["w"]):
            num(f"w_{s.name}_retuned", rt["w"], f"retuned band half-width w (units of I), {what}", unit="",
                fmt=".3g")
        if s.name.startswith("c_"):
            num(f"E_C_{s.name}", fx["E_C"], f"E[C], 07's hedge held fixed, {what}", se=fx["se_E_C"])
        num(f"E_C_{s.name}_retuned", rt["E_C"], f"E[C], retuned hedge, {what}", se=rt["se_E_C"])
        num(f"SD_W_{s.name}_retuned", rt["SD_W"], f"SD(W), retuned hedge, {what}", se=rt["se_SD_W"])


def register_breakeven(run, b: dict) -> None:
    S, f = src("breakeven"), b["fund"]
    run.number(f"{f}.sens.gamma_breakeven", b["gamma_breakeven"], se=b["se_gamma_breakeven"], unit="per USD",
               fmt=".3f", source=S, desc=f"{f}: risk aversion at which P* of 07's hedge held fixed equals P "
               "(2 E[W] / Var(W), c at base); a lower gamma makes the premium enough")
    if np.isfinite(b["c_breakeven"]):
        run.number(f"{f}.sens.c_breakeven", b["c_breakeven"], se=b["se_c_breakeven"], unit="", fmt=".4f",
                   source=S, desc=f"{f}: trading cost per unit traded at which P* of 07's hedge held fixed "
                   "equals P (gamma at base; exact for fixed positions, since W is linear in c)")


def register_book(run, rows: list) -> None:
    S = src("book")
    by = {r_["scenario"]: r_ for r_ in rows}
    run.number("book.sens.gamma_breakeven", by["base"]["gamma_breakeven"], se=by["base"]["se_gamma_breakeven"],
               unit="per USD", fmt=".3f", source=S,
               desc="book: risk aversion at which P*_book with each fund's own hedge equals 12.67 "
                    "(2 E[W_book] / Var(W_book), from 09's base W_book)")
    for s in ("gamma_low", "gamma_high"):
        r_ = by[s]
        run.number(f"book.sens.Pstar_{s}", r_["Pstar"], se=r_["se_Pstar"], unit="USD", fmt=".2f", source=S,
                   desc=f"book: P*_book with each fund's own hedge at gamma = {r_['gamma']:g} (c at base), "
                        "from 09's base W_book on its joint test paths, exact delta-method SE")
        run.number(f"book.sens.dPstar_{s}", r_["dPstar_vs_base"], se=r_["se_dPstar_vs_base"], unit="USD",
                   fmt="+.2f", source=S,
                   desc=f"book: P*_book at gamma = {r_['gamma']:g} minus at base gamma, same paths, SE")


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------

def main() -> None:
    with RunRecord(NAME, "P* under other trading costs and risk aversions, fixed and retuned hedges "
                         "(step 2, advice section)") as run:
        t_start = time.time()
        cal = contract_calendar()
        ins = [PATHS["tables"] / "garch_fits.csv", PATHS["tables"] / f"hedge_choice{SUFFIX}.csv",
               PATHS["tables"] / f"book_results{SUFFIX}.csv"]
        for p in ins:
            if p.exists():
                run.input(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        run.param(**{f"cost_risk_{k}": v for k, v in CR.items()}, c_base=C0, gamma_base=G0,
                  n_train=N_TRAIN, n_test=n_paths("test"), grids=GRIDS)
        rows_all, checks, be_all = [], [], []
        for f in FUNDS:
            for kind, stem in (("rule", f"06_exercise_rule_{f}"), ("target", f"02_lattice_grid_{f}")):
                p = PATHS["cache"] / f"{stem}{SUFFIX}.npz"
                if p.exists():
                    run.input(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), note=f"{kind} for {f}")
            rows, facts = fund_runs(run, f, cal, checks)
            rows_all += rows
            run.save_table(pretty_rows(rows), report_table(f))
            register(run, f, rows)
            be_all.append(facts["breakeven"])
            register_breakeven(run, facts["breakeven"])
            run.param(**{f"{f}_hedge": facts["spec"].key, f"{f}_retuned": facts["retuned"],
                         f"{f}_n_positions_train": facts["n_positions_train"],
                         f"{f}_seconds_train": facts["seconds_train"], f"{f}_seconds": facts["seconds"]})
            by = {(r_["scenario"], r_["view"]): r_ for r_ in rows}
            line = "; ".join(f"{s.name} {by[(s.name, 'fixed')]['Pstar']:.3f}/{by[(s.name, 'retuned')]['Pstar']:.3f}"
                             for s in SCEN)
            print(f"{f}: P* fixed/retuned: {line}; {facts['seconds']:.0f} s", flush=True)
        df = pd.DataFrame(rows_all)
        run.save_table(df, TABLES["sensitivities"])
        run.save_table(pd.DataFrame(be_all), TABLES["breakeven"])
        figure(run, df)
        book = book_rows(checks)
        if book is None:
            run.note("book_results.csv has no base row with full-precision moments; book skipped")
        else:
            run.save_table(pd.DataFrame(book), TABLES["book"])
            register_book(run, book)
        for s in CHANGED:
            run.number(f"sens.{s.name}", s.c if s.name.startswith("c_") else s.gamma, unit="" if
                       s.name.startswith("c_") else "per USD", fmt=".4g", source=src("sensitivities"),
                       desc=f"{'trading cost c' if s.name.startswith('c_') else 'risk aversion gamma'} in "
                            f"the {s.name} run of 12_cost_risk_sensitivities (handout: c = {C0:g}, gamma = {G0:g})")
        ck = pd.DataFrame(checks)
        run.save_table(ck, TABLES["checks"])
        run.param(seconds_total=round(time.time() - t_start, 1))
        with pd.option_context("display.width", 200, "display.max_colwidth", 50):
            print(ck[["fund", "check", "value", "bound", "result"]].to_string(index=False))
        failed = ck[ck["result"] == "fail"]
        if len(failed):
            raise RuntimeError("cost and risk sensitivity checks failed:\n" + failed.to_string(index=False))


if __name__ == "__main__":
    main()
