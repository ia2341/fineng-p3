"""06: fit, choose and freeze the holder's exercise rule (T13).

The holder exercises by a least-squares Monte Carlo rule (src.exercise.LSMCRule) fitted under
the same no-risk-premia GJR-GARCH-t model as the evaluation paths, then frozen and applied
unchanged to every hedge and to the unhedged book (DECISIONS.md, 2026-12-05, "The holder's
exercise rule"). For each fund this script:

1. Fit. Simulates n_paths("lsmc") GJR-GARCH-t paths from rng("lsmc", fund) with the fund's
   distribution schedule (src.distributions.q_schedule) and fits each basis in config.toml
   [exercise] bases, on the whole set and on its first 1/8, 1/4 and 1/2 (fit-size check).
2. Choose. Values every fitted rule on n_select paths from rng("train", fund,
   extra=select_extra), kept apart from the fitting and the test paths. The basis worth more at
   the full fit size is chosen: a feasible rule's value is a lower bound on the best holder's,
   so the rule worth more is the closer bound and the more conservative one for the desk
   (DECISIONS.md, 2026-12-05, "Volatility in the LSMC basis"). The chosen rule is saved to
   outputs/cache/06_exercise_rule_<fund>.npz (src.exercise.load_frozen_rule) and its
   coefficients to outputs/tables/exercise_rule_coef.csv, so the frozen rule is on record.
3. Report. On n_paths("test") paths from rng("test", fund), the paths T14 scores its hedges on,
   the option's value under the chosen rule, the other basis, European exercise and the
   lattice's constant-volatility rule (LatticeRule at check_vol), with paired differences, and
   how the options end (knocked out, exercised early, exercised at N, expired).
4. Check at constant volatility. At the fit's forecast average volatility over the contract
   (check_vol = "term_avg"), the lattice gives the exact American value and rule. The chosen
   basis is fitted on constant-volatility paths (where its volatility columns drop out) and
   valued on fresh ones, next to the lattice's rule on the same paths. This measures how much
   a frozen LSMC rule gives up against the best holder, which the report's limits section
   quotes. The value at this volatility is registered as F.exercise.value_lattice.
5. Model gap. The lattice value at check_vol is well above the GJR-GARCH-t value for GLD and
   XLK. The table exercise_model_gap shows where the difference comes from: European values on
   paths from the fitted model, from it with the asymmetry folded into alpha (asym = 0, same
   persistence), with normal innovations, with both, and at constant volatility.
6. Figure. The chosen rule's exercise boundary in (t, I) at three quantiles of the volatility
   over live, in-the-money test states, with the lattice rule's boundary at check_vol.

Every Monte Carlo check passes when |z| <= z_max; at full size the script stops if one fails.
Quick runs (run_all.py --quick) report the checks without bounds and write *_quick files.

Reads:  outputs/tables/garch_fits.csv (03_fit_returns, fits to 19 Nov 2026), config.toml
        [exercise] [simulation] [lattice], data/raw price and dividend files through
        src.distributions (cut at 19 Nov 2026)
Writes: outputs/cache/06_exercise_rule_<fund>[_quick].npz (not tracked),
        outputs/tables/exercise_selection, exercise_fit_size, exercise_values, exercise_checks,
        exercise_model_gap, exercise_rule_coef, exercise_boundary (each [_quick].csv),
        outputs/figures/exercise_boundary[_quick].png,
        outputs/runs/06_exercise_rule[_quick]_run.json, outputs/numbers/06_exercise_rule[_quick].csv
Seeds:  lsmc (fit); train with extra=select_extra (selection) and extra=gap_extra (model gap);
        test (reported values); lsmc and test with extra=check_extra (constant-volatility check)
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

from src.config import CFG, CONTRACT, FUNDS, PATHS, config_sha256, fund, n_paths, quick_mode, rng  # noqa: E402
from src.distributions import q_schedule  # noqa: E402
from src.exercise import (BASES, EuropeanRule, LatticeRule, LSMCRule,  # noqa: E402
                          frozen_rule_path, load_frozen_rule, option_value)
from src.interfaces import Paths  # noqa: E402
from src.lattice import solve_lattice, table_settings  # noqa: E402
from src.models import load_garch_params  # noqa: E402
from src.policies import GarchAverageVol  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.simulate import simulate_paths_with_info  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

NAME = Path(__file__).stem
EX = CFG["exercise"]
QUICK = quick_mode()
SUFFIX = "_quick" if QUICK else ""
Z_MAX = float(EX["z_max"])
I0 = float(CONTRACT["I0"])
ANN = math.sqrt(252)
BASES_USED = list(EX["bases"])
N_SELECT = int(EX["n_select_quick"] if QUICK else EX["n_select"])
LAT = table_settings()
FINE = CFG["lattice"]["checks"]
TABLES = {k: f"exercise_{k}{SUFFIX}" for k in
          ("selection", "fit_size", "values", "checks", "model_gap", "rule_coef", "boundary")}
FIGURE = f"exercise_boundary{SUFFIX}"

# figure colours: text inks, a recessive grid, and the blue ramp (light to dark) for the
# volatility level, as in scripts/03_fit_returns.py
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e8e8e8", "#9c9c9c"
RAMP = ["#84b9f3", "#257de0", "#0f4a96"]


def src(kind: str) -> str:
    return f"outputs/tables/{TABLES[kind]}.csv"


# ------------------------------------------------------------------------------------------
# Small tools
# ------------------------------------------------------------------------------------------

def vol_choices(p, N: int) -> dict:
    """Daily volatilities from a GJR-GARCH-t fit: forecast average over the N steps from sigma1
    (as src.policies.GarchAverageVol reads it at t = 0), long-run, and sigma1."""
    phi = p.alpha + 0.5 * p.asym + p.beta
    term = float(GarchAverageVol(p)(0, np.array([p.sigma1]), N)[0])
    return {"term_avg": term, "longrun": math.sqrt(p.omega / (1.0 - phi)), "sigma1": float(p.sigma1)}


def subset(paths: Paths, m: int) -> Paths:
    """The first m paths of a set (a nested subset for the fit-size check)."""
    sig = None if paths.sigma is None else paths.sigma[:, :m]
    g = paths.growth if paths.growth.ndim == 1 else paths.growth[:, :m]
    return Paths(I=paths.I[:, :m], dist=paths.dist[:, :m], growth=g, sigma=sig, cal=paths.cal)


def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def share(mask: np.ndarray) -> tuple[float, float]:
    p = float(mask.mean())
    return 100 * p, 100 * math.sqrt(p * (1 - p) / mask.size)


def ending_stats(ending, N: int) -> dict:
    early = ending.exercised & (ending.tau < N)
    at_n = ending.exercised & (ending.tau == N)
    expired = ~ending.exercised & ~ending.knocked_out
    out = {}
    for name, m in (("knocked_out", ending.knocked_out), ("exercised_early", early),
                    ("exercised_at_N", at_n), ("expired", expired)):
        out[f"pct_{name}"], out[f"se_pct_{name}"] = share(m)
    t = ending.tau[early]
    out["mean_tau_early"] = float(t.mean()) if t.size else float("nan")
    out["se_mean_tau_early"] = float(t.std(ddof=1) / math.sqrt(t.size)) if t.size > 1 else float("nan")
    out["mean_tau"] = float(ending.tau.mean())
    return out


def lattice_level(sol, K: float) -> np.ndarray:
    """(N+1,): highest level on the lattice's grid at which the exact rule exercises at close t;
    NaN where it never does (t = 0 included)."""
    I = np.exp(sol.x)
    pay = np.maximum(K - I, 0.0)
    ex = (sol.V <= pay[None, :] + 1e-10) & (I < K)[None, :]
    ex[0] = False
    lev = np.where(ex, I[None, :], -np.inf).max(axis=1)
    return np.where(np.isfinite(lev), lev, np.nan)


def check(rows: list, f: str, name: str, value: float, bound: float, passed, criterion: str,
          note: str = "") -> None:
    """passed=None: reported without a pass or fail (quick runs, or no criterion)."""
    rows.append({"fund": f, "check": name, "value": value, "bound": bound,
                 "result": "reported" if passed is None else ("pass" if passed else "fail"),
                 "criterion": criterion, "note": note})


def mc_check(rows, f, name, est, se, ref, grid_err, criterion):
    """|est - ref| <= Z_MAX * se + grid_err; quick runs report only."""
    gap = est - ref
    bound = Z_MAX * se + grid_err
    check(rows, f, name, gap, bound, None if QUICK else abs(gap) <= bound, criterion,
          note=f"MC {est:.4f} (SE {se:.4f}), reference {ref:.4f}, grid error {grid_err:.1e}, "
               f"z {gap / se:.2f}" if se > 0 else "")


def simulate(run, n, cal, r, q, vol, gen, label: str) -> Paths:
    paths, info = simulate_paths_with_info(n, cal, r, q, vol, gen)
    run.param(**{f"sim_{label}_n_nonpositive_level": info.n_nonpositive_level,
                 f"sim_{label}_n_bad": info.n_bad})
    return paths


# ------------------------------------------------------------------------------------------
# Stages
# ------------------------------------------------------------------------------------------

def fit_rules(run, f, terms, cal, q, params) -> tuple[dict, list]:
    """Stage 1: every basis on the full lsmc set and on its nested first-m subsets."""
    K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
    n_fit = n_paths("lsmc")
    fitp = simulate(run, n_fit, cal, r, q, params, rng("lsmc", f), f"{f}_lsmc")
    run.seed_used("lsmc", fund=f, n=n_fit)
    sizes = sorted({max(int(round(x * n_fit)), 1) for x in EX["fit_fractions"]} | {n_fit})
    rules, rows = {}, []
    for m in sizes:
        part = fitp if m == n_fit else subset(fitp, m)
        for b in BASES_USED:
            t0 = time.time()
            rule = LSMCRule.fit(part, B, K, basis=b, meta={"fund": f})
            rules[(b, m)] = rule
            rows.append({"fund": f, "basis": b, "n_fit": m, "in_sample_value": rule.in_sample_value,
                         "fit_seconds": round(time.time() - t0, 2),
                         "closes_without_regression": int(np.sum(~rule.cols[1:-1].any(axis=1))),
                         "median_cond": float(np.nanmedian(rule.cond)),
                         "max_cond": float(np.nanmax(rule.cond))})
    del fitp
    return rules, rows


def select_basis(run, f, terms, cal, q, params, rules, fit_rows) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Stage 2: value every fitted rule on the selection paths; choose at the full fit size."""
    K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
    n_fit = n_paths("lsmc")
    gen = rng("train", f, extra=int(EX["select_extra"]))
    sel = simulate(run, N_SELECT, cal, r, q, params, gen, f"{f}_select")
    run.seed_used("train", fund=f, n=N_SELECT)
    disc = {}
    for key, rule in rules.items():
        disc[key] = option_value(sel, rule.end(sel, B, K), K)
    del sel
    full = {b: disc[(b, n_fit)] for b in BASES_USED}
    chosen = max(BASES_USED, key=lambda b: (full[b][0], -BASES_USED.index(b)))
    ins = {(row["basis"], row["n_fit"]): row["in_sample_value"] for row in fit_rows}

    sel_rows = []
    for b in BASES_USED:
        v, se, d = full[b]
        dm, dse = paired(d, full[chosen][2]) if b != chosen else (0.0, 0.0)
        sel_rows.append({"fund": f, "basis": b, "n_fit": n_fit, "n_select": N_SELECT, "value": v,
                         "se": se, "minus_chosen": dm, "se_minus_chosen": dse,
                         "z": dm / dse if dse > 0 else 0.0, "in_sample_value": ins[(b, n_fit)],
                         "in_sample_minus_value": ins[(b, n_fit)] - v, "chosen": b == chosen})
    size_rows = []
    for (b, m), (v, se, d) in sorted(disc.items(), key=lambda kv: (BASES_USED.index(kv[0][0]), kv[0][1])):
        dm, dse = paired(d, disc[(b, n_fit)][2]) if m != n_fit else (0.0, 0.0)
        size_rows.append({"fund": f, "basis": b, "n_fit": m, "value": v, "se": se,
                          "minus_full_fit": dm, "se_minus_full_fit": dse,
                          "in_sample_value": ins[(b, m)], "n_select": N_SELECT})
    return chosen, pd.DataFrame(sel_rows), pd.DataFrame(size_rows)


def report_values(run, f, terms, cal, q, params, chosen_rule, other_rule, lat_rule) -> tuple[list, dict, dict]:
    """Stage 3: the rules on the test paths, paired; also the volatility quantiles for the figure."""
    K, B, r, N = float(terms["K"]), float(terms["B"]), float(terms["r"]), cal.N
    n = n_paths("test")
    test = simulate(run, n, cal, r, q, params, rng("test", f), f"{f}_test")
    run.seed_used("test", fund=f, n=n)
    rules = {"lsmc_chosen": chosen_rule, "lsmc_other": other_rule, "european": EuropeanRule(),
             "lattice_rule": lat_rule}
    res, ends = {}, {}
    for name, rule in rules.items():
        ends[name] = rule.end(test, B, K)
        res[name] = option_value(test, ends[name], K)
    base = res["lsmc_chosen"][2]
    rows = []
    for name, rule in rules.items():
        v, se, d = res[name]
        dm, dse = paired(base, d) if name != "lsmc_chosen" else (0.0, 0.0)
        rows.append({"fund": f, "paths": "gjr_t_test", "n_paths": n, "rule": name,
                     "rule_detail": rule.name, "value": v, "se": se, "chosen_minus_this": dm,
                     "se_chosen_minus_this": dse, **ending_stats(ends[name], N)})

    # the frozen file gives the same decisions as the rule in memory
    back = load_frozen_rule(f)
    e2 = back.end(test, B, K)
    same = bool(np.array_equal(e2.tau, ends["lsmc_chosen"].tau)
                and np.array_equal(e2.exercised, ends["lsmc_chosen"].exercised))

    # volatility at the states where the holder decides: alive, in the money, 1 <= t < N
    e = ends["lsmc_chosen"]
    t_idx = np.arange(N + 1)[:, None]
    decide = (t_idx >= 1) & (t_idx < N) & (t_idx <= e.tau[None, :]) & (test.I < K)
    decide &= ~(e.knocked_out[None, :] & (t_idx == e.tau[None, :]))
    sig = test.sigma[decide]
    qs = {float(p): float(np.quantile(sig, p)) for p in EX["boundary_quantiles"]}
    del test, sig, decide
    extra = {"frozen_same": same, "sigma_quantiles": qs, "res": res}
    return rows, extra, ends["lsmc_chosen"]


def constant_vol_check(run, f, terms, cal, q, s_c, chosen) -> tuple[list, dict, object]:
    """Stage 4: LSMC against the lattice's exact rule at one constant volatility."""
    K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
    nps, wsd = int(LAT["nodes_per_sd"]), float(LAT["width_sd"])
    sols, grid = {}, {}
    for american in (True, False):
        sol = solve_lattice(s_c, K, B, r, cal, q, american=american, nodes_per_sd=nps, width_sd=wsd)
        fine = solve_lattice(s_c, K, B, r, cal, q, american=american,
                             nodes_per_sd=int(FINE["fine_nodes_per_sd"]),
                             width_sd=float(FINE["fine_width_sd"]))
        sols[american] = sol
        grid[american] = abs(float(fine.value(0, I0)) - float(sol.value(0, I0)))
    extra_seed = int(EX["check_extra"])
    n_fit, n = n_paths("lsmc"), n_paths("test")
    fitp = simulate(run, n_fit, cal, r, q, s_c, rng("lsmc", f, extra=extra_seed), f"{f}_cv_lsmc")
    rule = LSMCRule.fit(fitp, B, K, basis=chosen, meta={"fund": f, "check": "constant volatility"})
    del fitp
    ev = simulate(run, n, cal, r, q, s_c, rng("test", f, extra=extra_seed), f"{f}_cv_test")
    run.seed_used("lsmc", fund=f, n=n_fit)
    run.seed_used("test", fund=f, n=n)
    rules = {"lsmc_chosen": rule, "lattice_rule": LatticeRule(sols[True]), "european": EuropeanRule()}
    res, rows = {}, []
    for name, ru in rules.items():
        e = ru.end(ev, B, K)
        res[name] = option_value(ev, e, K)
        res[name + "_end"] = e
    for name in rules:
        v, se, d = res[name]
        dm, dse = paired(res["lsmc_chosen"][2], d) if name != "lsmc_chosen" else (0.0, 0.0)
        rows.append({"fund": f, "paths": "constant_check", "n_paths": n, "rule": name,
                     "rule_detail": rules[name].name, "value": v, "se": se,
                     "chosen_minus_this": dm, "se_chosen_minus_this": dse,
                     **ending_stats(res[name + "_end"], cal.N)})
    del ev
    out = {"lat_am": float(sols[True].value(0, I0)), "lat_eu": float(sols[False].value(0, I0)),
           "grid_am": grid[True], "grid_eu": grid[False], "res": res,
           "in_sample": rule.in_sample_value}
    return rows, out, sols[True]


def model_gap(run, f, terms, cal, q, params, s_c, lat_eu) -> list:
    """Stage 5: European values under simpler variants of the fitted model."""
    K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
    n = n_paths("test")
    sym = dict(alpha=params.alpha + 0.5 * params.asym, asym=0.0)
    variants = {
        "gjr_t": ("GJR-GARCH-t as fitted", params),
        "gjr_t_symmetric": ("asymmetry folded into alpha (asym = 0, same persistence)",
                            dataclasses.replace(params, **sym)),
        "gjr_normal": ("normal innovations", dataclasses.replace(params, nu=float("inf"))),
        "gjr_symmetric_normal": ("both", dataclasses.replace(params, nu=float("inf"), **sym)),
        "constant": (f"constant volatility {100 * s_c * ANN:.1f}% a year, normal", s_c),
    }
    rows = []
    for i, (name, (desc, vol)) in enumerate(variants.items()):
        paths = simulate(run, n, cal, r, q, vol, rng("train", f, extra=int(EX["gap_extra"]) + 10 * i),
                         f"{f}_gap_{name}")
        e = EuropeanRule().end(paths, B, K)
        v, se, _ = option_value(paths, e, K)
        nb = EuropeanRule().end(paths, np.inf, K)
        v_nb, se_nb, _ = option_value(paths, nb, K)
        I_N = paths.I[-1]
        rows.append({"fund": f, "variant": name, "description": desc, "n_paths": n,
                     "value_european": v, "se": se, "pct_knocked_out": 100 * float(e.knocked_out.mean()),
                     "value_no_knockout": v_nb, "se_no_knockout": se_nb,
                     "sd_log_I_N": float(np.log(I_N).std(ddof=1)),
                     "lattice_european_const": lat_eu})
        del paths
    run.seed_used("train", fund=f, n=n * len(variants))
    return rows


def boundary_rows(f, rule, lat_sol, qs, K, N, s_c) -> list:
    rows = []
    lat = lattice_level(lat_sol, K)
    for t in range(1, N):
        row = {"fund": f, "t": t, "lattice_rule": lat[t], "lattice_sigma_ann": 100 * s_c * ANN}
        for p, s in qs.items():
            row[f"lsmc_q{int(round(100 * p)):02d}"] = rule.boundary(t, s if rule.basis == "x3_sigma" else None)
            row[f"sigma_q{int(round(100 * p)):02d}_ann"] = 100 * s * ANN
        rows.append(row)
    return rows


def coef_rows(f, rule) -> list:
    rows = []
    for t in range(rule.N + 1):
        row = {"fund": f, "basis": rule.basis, "t": t, "n_fit": int(rule.n_fit[t]),
               "cond": rule.cond[t], "sigma_scale": rule.sigma_scale}
        for j in range(rule.coef.shape[1]):
            row[f"b{j}"] = rule.coef[t, j]
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------------------------------

def figure(run, bdf: pd.DataFrame, K: float) -> None:
    qcols = sorted(c for c in bdf.columns if c.startswith("lsmc_q"))
    fig, axes = plt.subplots(1, len(FUNDS), figsize=(11, 3.9), sharey=True)
    for ax, f in zip(axes, FUNDS):
        d = bdf[bdf["fund"] == f]
        levels = []
        for col, colour in zip(qcols, RAMP):
            q = col.removeprefix("lsmc_q")
            levels.append(f"{d[f'sigma_q{q}_ann'].iloc[0]:.0f}%")
            ax.plot(d["t"], d[col], color=colour, lw=1.6,
                    label=f"frozen rule, volatility at its {int(q)}th percentile")
        ax.plot(d["t"], d["lattice_rule"], color=REF, lw=1.3, ls="--",
                label="lattice rule at constant volatility")
        ax.axhline(K, color=GRID, lw=1.0, zorder=0)
        ax.set_title(f"{f}\nfrozen rule at {', '.join(levels)} a year; lattice at "
                     f"{d['lattice_sigma_ann'].iloc[0]:.0f}%", fontsize=9, color=TEXT)
        ax.set_xlabel("close t (trading days after 19 Nov 2026)", fontsize=8.5, color=TEXT_2)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(colors=TEXT_2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[0].set_ylabel("reference level I where the holder exercises", fontsize=8.5, color=TEXT_2)
    axes[0].text(250, K - 0.8, f"strike K = {K:.0f}", fontsize=7.5, color=TEXT_2, va="top",
                 ha="right")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.05), labelcolor=TEXT)
    fig.text(0.5, -0.08, "The holder exercises at close t when I_t is at or below the line. "
             "Volatility percentiles are over the live, in-the-money test states; lines go light "
             "to dark as volatility rises.\nThe 90th-percentile line is ragged where few fitting "
             "paths reach high volatility deep in the money; gaps are closes with no exercise "
             "above 0.2 K.", ha="center", va="top", fontsize=8, color=TEXT_2)
    fig.tight_layout()
    run.save_figure(fig, FIGURE)
    plt.close(fig)


# ------------------------------------------------------------------------------------------
# Numbers
# ------------------------------------------------------------------------------------------

def register(run, f, chosen, sel_df, size_df, test_rows, extra, cv_rows, cv, gap_rows, s_c) -> None:
    def num(key, value, desc, unit="USD", fmt=".3f", se=None, source=None):
        run.number(f"{f}.exercise.{key}", value, se=se, unit=unit, fmt=fmt, desc=f"{f}: {desc}",
                   source=source)

    t = {row["rule"]: row for row in test_rows}
    c = {row["rule"]: row for row in cv_rows}
    other = next(b for b in BASES_USED if b != chosen)
    n_test = n_paths("test")
    on_test = f"on {n_test:,} GJR-GARCH-t test paths"
    num("value_lsmc", t["lsmc_chosen"]["value"], se=t["lsmc_chosen"]["se"], source=src("values"),
        desc=f"option value under the frozen LSMC rule ({chosen}), mean discounted payoff {on_test}")
    num("value_european", t["european"]["value"], se=t["european"]["se"], source=src("values"),
        desc=f"option value with exercise only at N, {on_test}")
    num("value_lattice", cv["lat_am"], source=src("values"),
        desc=f"American value on the lattice at constant volatility {100 * s_c * ANN:.1f}% a year "
             "(the fit's forecast average over the contract), with the distribution schedule")
    num("value_lattice_european", cv["lat_eu"], source=src("values"),
        desc=f"European value on the lattice at constant volatility {100 * s_c * ANN:.1f}% a year")
    num("sigma_lattice_ann", 100 * s_c * ANN, unit="percent", fmt=".1f", source=src("values"),
        desc="constant volatility of the lattice value and of the constant-volatility check, "
             "annualized")
    num("uses_sigma", 1.0 if chosen == "x3_sigma" else 0.0, unit="", fmt=".0f", source=src("selection"),
        desc="1 if the frozen rule's regression uses the model's volatility (basis x3_sigma), 0 if "
             "it uses I only (x3)")
    srow = sel_df.set_index("basis").loc[other]
    num("dvalue_select", -srow["minus_chosen"], se=srow["se_minus_chosen"], fmt=".4f",
        source=src("selection"),
        desc=f"value of the chosen basis minus {other}'s on the {N_SELECT:,} selection paths, "
             "paired")
    d_sig = (t["lsmc_other"]["chosen_minus_this"] if chosen == "x3_sigma"
             else -t["lsmc_other"]["chosen_minus_this"])
    num("dvalue_sigma_basis", d_sig, se=t["lsmc_other"]["se_chosen_minus_this"], fmt=".4f",
        source=src("values"),
        desc=f"value of the x3_sigma rule minus the x3 rule {on_test}, paired")
    num("early_premium", t["european"]["chosen_minus_this"], se=t["european"]["se_chosen_minus_this"],
        fmt=".4f", source=src("values"),
        desc=f"value under the frozen rule minus value with exercise only at N {on_test}, paired")
    num("value_lattice_rule", t["lattice_rule"]["value"], se=t["lattice_rule"]["se"],
        source=src("values"),
        desc=f"option value when the holder follows the lattice's constant-volatility rule "
             f"({100 * s_c * ANN:.1f}% a year) {on_test}")
    num("dvalue_lattice_rule", t["lattice_rule"]["chosen_minus_this"],
        se=t["lattice_rule"]["se_chosen_minus_this"], fmt=".4f", source=src("values"),
        desc=f"value under the frozen rule minus value under the lattice's constant-volatility "
             f"rule {on_test}, paired")
    ch = sel_df.set_index("basis").loc[chosen]
    num("value_lsmc_in_sample", ch["in_sample_value"], source=src("selection"),
        desc="value of the frozen rule on its own fitting paths (biased up; not reported as a price)")
    full = int(size_df["n_fit"].max())
    half = size_df[(size_df["basis"] == chosen) & (size_df["n_fit"] < full)].sort_values("n_fit").iloc[-1]
    num("fit_gain_last_doubling", -half["minus_full_fit"], se=half["se_minus_full_fit"], fmt=".4f",
        source=src("fit_size"),
        desc=f"value of the rule fitted on {full:,} paths minus the one fitted on the first "
             f"{int(half['n_fit']):,}, on the selection paths, paired")
    for k, lab in (("knocked_out", "knocked out"), ("exercised_early", "exercised before N"),
                   ("exercised_at_N", "exercised at N"), ("expired", "alive and out of the money at N")):
        num(f"pct_{k}", t["lsmc_chosen"][f"pct_{k}"], se=t["lsmc_chosen"][f"se_pct_{k}"], unit="percent",
            fmt=".1f", source=src("values"), desc=f"share of test paths whose option ends {lab}, "
                                                    "under the frozen rule")
    num("mean_tau_early", t["lsmc_chosen"]["mean_tau_early"], se=t["lsmc_chosen"]["se_mean_tau_early"],
        unit="closes", fmt=".0f", source=src("values"),
        desc="mean close of an early exercise under the frozen rule, test paths")
    cv_desc = f"constant volatility {100 * s_c * ANN:.1f}% a year"
    num("cv_value_lsmc", c["lsmc_chosen"]["value"], se=c["lsmc_chosen"]["se"], source=src("values"),
        desc=f"{cv_desc}: value of an LSMC rule with the chosen basis, fitted and valued on separate "
             "constant-volatility paths")
    num("cv_value_lattice_rule", c["lattice_rule"]["value"], se=c["lattice_rule"]["se"],
        source=src("values"), desc=f"{cv_desc}: value of the lattice's exact rule on the same paths")
    gap, gse = -c["lattice_rule"]["chosen_minus_this"], c["lattice_rule"]["se_chosen_minus_this"]
    num("cv_gap", gap, se=gse, fmt=".4f", source=src("values"),
        desc=f"{cv_desc}: value under the lattice's exact rule minus value under LSMC, same paths, "
             "paired (what a frozen LSMC rule gives up against the best holder)")
    num("cv_gap_pct", 100 * gap / cv["lat_am"], se=100 * gse / cv["lat_am"], unit="percent", fmt=".2f",
        source=src("values"), desc=f"{cv_desc}: cv_gap as a share of the lattice's American value")
    g = {row["variant"]: row for row in gap_rows}
    for v, lab in (("constant", cv_desc), ("gjr_t_symmetric", "GJR-GARCH-t with asym = 0 and the "
                                                              "same persistence"),
                   ("gjr_normal", "GJR-GARCH with normal innovations")):
        num(f"european_{v}", g[v]["value_european"], se=g[v]["se"], source=src("model_gap"),
            desc=f"European value on paths from {lab} (model-gap table)")


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------

def main() -> None:
    with RunRecord(NAME, "Fit, choose and freeze the holder's exercise rule (T13)") as run:
        t_start = time.time()
        cal = contract_calendar()
        N = cal.N
        fits = PATHS["tables"] / "garch_fits.csv"
        run.input(fits, sha256=hashlib.sha256(fits.read_bytes()).hexdigest(),
                  note="GJR-GARCH-t parameters fitted to 19 Nov 2026 by 03_fit_returns")
        run.param(**{f"exercise_{k}": v for k, v in EX.items()}, n_lsmc=n_paths("lsmc"),
                  n_select=N_SELECT, n_test=n_paths("test"),
                  lattice={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in LAT.items()})
        sel_all, size_all, val_all, checks, gap_all, coef_all, bnd_all, fit_all = ([] for _ in range(8))
        for f in FUNDS:
            t0 = time.time()
            terms = fund(f)
            K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
            q = q_schedule(f, cal)
            params = load_garch_params(f)
            vc = vol_choices(params, N)
            s_c = vc[EX["check_vol"]]

            rules, fit_rows = fit_rules(run, f, terms, cal, q, params)
            fit_all += fit_rows
            chosen, sel_df, size_df = select_basis(run, f, terms, cal, q, params, rules, fit_rows)
            sel_all.append(sel_df)
            size_all.append(size_df)
            n_fit = n_paths("lsmc")
            rule = rules[(chosen, n_fit)]
            other = next(b for b in BASES_USED if b != chosen)
            srow = sel_df.set_index("basis")
            rule.meta.update({
                "fund": f, "frozen_by": NAME, "chosen_over": other,
                "value_select": float(srow.loc[chosen, "value"]),
                "value_select_other": float(srow.loc[other, "value"]),
                "z_select": float(-srow.loc[other, "z"]), "n_select": N_SELECT,
                "seed": f"rng('lsmc', '{f}')", "garch_fit_end": params.fit_end,
                "q_sum": float(np.sum(q)), "config_sha256": config_sha256()})
            path = rule.save(frozen_rule_path(f))
            run.output(path)
            coef_all += coef_rows(f, rule)

            cv_rows, cv, lat_sol = constant_vol_check(run, f, terms, cal, q, s_c, chosen)
            test_rows, extra, _ = report_values(run, f, terms, cal, q, params, rule,
                                                rules[(other, n_fit)], LatticeRule(lat_sol))
            val_all += test_rows + cv_rows
            gap_rows = model_gap(run, f, terms, cal, q, params, s_c, cv["lat_eu"])
            gap_all += gap_rows
            bnd_all += boundary_rows(f, rule, lat_sol, extra["sigma_quantiles"], K, N, s_c)

            # checks -------------------------------------------------------------------
            res = cv["res"]
            mc_check(checks, f, "cv_lattice_rule_vs_lattice", res["lattice_rule"][0], res["lattice_rule"][1],
                     cv["lat_am"], cv["grid_am"],
                     "constant volatility: Monte Carlo value of the lattice's rule within z_max SE "
                     "plus grid error of the lattice's American value")
            mc_check(checks, f, "cv_lsmc_vs_lattice", res["lsmc_chosen"][0], res["lsmc_chosen"][1],
                     cv["lat_am"], cv["grid_am"],
                     "constant volatility: LSMC value on fresh paths within z_max SE plus grid "
                     "error of the lattice's American value (T7 done criterion)")
            mc_check(checks, f, "cv_european_vs_lattice", res["european"][0], res["european"][1],
                     cv["lat_eu"], cv["grid_eu"],
                     "constant volatility: European Monte Carlo value within z_max SE plus grid "
                     "error of the lattice's European value")
            d, dse = paired(res["lsmc_chosen"][2], res["lattice_rule"][2])
            check(checks, f, "cv_lsmc_not_above_exact", d / dse, Z_MAX, None if QUICK else d / dse <= Z_MAX,
                  "constant volatility: LSMC minus the exact rule, paired z <= z_max (no feasible "
                  "rule beats the optimal one beyond noise)", note=f"{d:+.4f} (SE {dse:.4f})")
            tr = {row["rule"]: row for row in test_rows}
            z_eu = tr["european"]["chosen_minus_this"] / tr["european"]["se_chosen_minus_this"]
            check(checks, f, "test_lsmc_not_below_european", z_eu, -Z_MAX,
                  None if QUICK else z_eu >= -Z_MAX,
                  "GJR-GARCH-t test paths: frozen rule minus European exercise, paired z >= -z_max",
                  note=f"{tr['european']['chosen_minus_this']:+.4f} "
                       f"(SE {tr['european']['se_chosen_minus_this']:.4f})")
            check(checks, f, "frozen_file_same_decisions", float(extra["frozen_same"]), 1.0,
                  extra["frozen_same"],
                  "the rule loaded from outputs/cache gives the same tau and exercise flags on the "
                  "test paths as the rule in memory")
            ins = srow.loc[chosen, "in_sample_minus_value"]
            check(checks, f, "in_sample_minus_out_of_sample", ins, float("nan"), None,
                  "reported: the fitting paths' value minus the selection paths' value (the "
                  "lecture expects it positive; the two sets differ by sampling error too)")
            check(checks, f, "selection_z", float(-srow.loc[other, "z"]), float("nan"), None,
                  f"reported: paired z of {chosen} over {other} on the selection paths")

            register(run, f, chosen, sel_df, size_df, test_rows, extra, cv_rows, cv, gap_rows, s_c)
            run.param(**{f"{f}_chosen_basis": chosen, f"{f}_check_sigma_daily": s_c,
                         f"{f}_sigma_quantiles": extra["sigma_quantiles"],
                         f"{f}_seconds": round(time.time() - t0, 1)})
            print(f"{f}: chose {chosen} (selection z {-srow.loc[other, 'z']:.1f}); test value "
                  f"{tr['lsmc_chosen']['value']:.4f} ({tr['lsmc_chosen']['se']:.4f}), European "
                  f"{tr['european']['value']:.4f}, lattice {cv['lat_am']:.4f}; cv LSMC "
                  f"{res['lsmc_chosen'][0]:.4f} vs exact rule {res['lattice_rule'][0]:.4f}; "
                  f"{time.time() - t0:.0f} s", flush=True)

        run.save_table(pd.concat(sel_all, ignore_index=True), TABLES["selection"])
        size = pd.concat(size_all, ignore_index=True)
        fit_df = pd.DataFrame(fit_all)[["fund", "basis", "n_fit", "fit_seconds",
                                        "closes_without_regression", "median_cond", "max_cond"]]
        run.save_table(size.merge(fit_df, on=["fund", "basis", "n_fit"]), TABLES["fit_size"])
        run.save_table(pd.DataFrame(val_all), TABLES["values"])
        run.save_table(pd.DataFrame(gap_all), TABLES["model_gap"])
        run.save_table(pd.DataFrame(coef_all), TABLES["rule_coef"])
        bdf = pd.DataFrame(bnd_all)
        run.save_table(bdf, TABLES["boundary"])
        figure(run, bdf, float(CONTRACT["K"]))
        ck = pd.DataFrame(checks)
        run.save_table(ck, TABLES["checks"])
        for key, n in (("n_paths_fit", n_paths("lsmc")), ("n_paths_select", N_SELECT),
                       ("n_paths_test", n_paths("test"))):
            run.number(f"exercise.{key}", n, unit="paths", fmt=".0f", source=src("selection"),
                       desc={"n_paths_fit": "paths each exercise rule is fitted on, per fund",
                             "n_paths_select": "paths that choose between the bases, per fund",
                             "n_paths_test": "test paths behind the reported option values, per fund"}[key])
        run.param(seconds_total=round(time.time() - t_start, 1))
        print(ck[["fund", "check", "value", "bound", "result"]].to_string(index=False))
        failed = ck[ck["result"] == "fail"]
        if len(failed):
            raise RuntimeError("exercise-rule checks failed:\n" + failed.to_string(index=False))


if __name__ == "__main__":
    main()
