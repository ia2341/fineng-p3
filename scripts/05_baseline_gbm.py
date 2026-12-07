"""05: the pipeline end to end at constant volatility, with the identity checks (T11).

For each fund, on one set of test paths (common random numbers), at one constant daily
volatility with normal innovations:
- simulate the paths (src.simulate), with the fund's distribution schedule from T10
  (src.distributions.q_schedule) or a zero schedule if that module is not on this branch;
- solve the American and European knock-out put on the lattice (src.lattice) at the same
  volatility, rate and schedule, and build the delta target from each;
- end each option by the lattice's exact American rule and by European exercise
  (src.exercise);
- run the account (src.engine) for the unhedged book and the daily delta hedge under each
  rule, and summarize E[C], SD(W), E[W], L and P* with Monte Carlo standard errors;
- check the identities in AGENTS.md ("Objective, and identities to test against") and stop
  with an error if any fails.

These numbers back the report's checks. They are not the reported model, which is
GJR-GARCH-t (T13, T14). The volatility is the fund's GJR-GARCH-t long-run volatility by
default (config.toml [baseline] vol; DECISIONS.md, 2026-12-07).

The lattice's step is lognormal and the simulator's is the gross return 1 + sigma z. Both have
the same conditional mean; at these volatilities the two give European values within about
0.002 of each other on paired draws (tests/test_identities.py, and the T11 notebook entry), far
below the Monte Carlo error here.

Reads:  outputs/tables/garch_fits.csv (03_fit_returns, fit to 19 Nov 2026), config.toml
Writes: outputs/tables/baseline_gbm_summary.csv, outputs/tables/baseline_gbm_checks.csv,
        outputs/tables/baseline_gbm_vol.csv,
        outputs/runs/05_baseline_gbm_run.json, outputs/numbers/05_baseline_gbm.csv
Seeds:  test (one stream per fund, n_paths("test") paths)
"""
import hashlib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG, CONTRACT, FUNDS, PATHS, fund, n_paths, quick_mode, rng  # noqa: E402
from src.engine import compare, run_account, summarize  # noqa: E402
from src.exercise import EuropeanRule, LatticeRule, option_value  # noqa: E402
from src.lattice import build_target, solve_lattice  # noqa: E402
from src.models import load_garch_params  # noqa: E402
from src.policies import DailyDelta, Unhedged  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.simulate import simulate_paths_with_info  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

try:
    from src.distributions import q_schedule  # T10
except ModuleNotFoundError as err:
    if err.name != "src.distributions":
        raise
    q_schedule = None

NAME = Path(__file__).stem
SET = CFG["baseline"]
Z_MAX = float(SET["z_max"])
TOL = float(SET["identity_tol"])
I0 = float(CONTRACT["I0"])
VOL_OPTIONS = ("longrun", "sigma1", "term_avg")
SUFFIX = "_quick" if quick_mode() else ""
T_SUMMARY = f"baseline_gbm_summary{SUFFIX}"
T_CHECKS = f"baseline_gbm_checks{SUFFIX}"
T_VOL = f"baseline_gbm_vol{SUFFIX}"
SRC_SUMMARY = f"outputs/tables/{T_SUMMARY}.csv"
SRC_CHECKS = f"outputs/tables/{T_CHECKS}.csv"
SRC_VOL = f"outputs/tables/{T_VOL}.csv"


# ------------------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------------------

def vol_choices(f: str) -> dict:
    """Daily volatilities from the fund's GJR-GARCH-t fit: long-run, at 19 Nov 2026, and the
    forecast average over the contract's N steps (for comparison only)."""
    p = load_garch_params(f)
    phi = p.alpha + 0.5 * p.asym + p.beta       # persistence for symmetric innovations
    if not 0 <= phi < 1:
        raise ValueError(f"{f}: GJR-GARCH persistence {phi} is not in [0, 1)")
    s2_bar = p.omega / (1.0 - phi)
    m = int(CONTRACT["N"])
    s2_avg = s2_bar + (p.sigma1 ** 2 - s2_bar) * (1.0 - phi ** m) / (m * (1.0 - phi))
    return {"longrun": math.sqrt(s2_bar), "sigma1": float(p.sigma1),
            "term_avg": math.sqrt(s2_avg), "persistence": phi}


def distribution_schedule(f: str, cal) -> tuple[np.ndarray, str]:
    N = cal.N
    if q_schedule is None:
        return np.zeros(N + 1), "zero (src.distributions not on this branch)"
    q = np.asarray(q_schedule(f, cal), dtype=float)
    if q.shape != (N + 1,) or q[0] != 0.0 or np.any(q < 0):
        raise ValueError(f"{f}: q_schedule must have shape ({N + 1},), q[0] = 0 and q >= 0")
    return q, f"src.distributions.q_schedule('{f}', cal): {int(np.count_nonzero(q))} ex-dates, " \
              f"sum {q.sum():.5f}"


# ------------------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------------------

def sd_influence(W: np.ndarray) -> np.ndarray:
    """Per-path influence values of SD(W) (delta method), as in src.engine.summarize."""
    d = W - W.mean()
    v = np.var(W, ddof=1)
    return (d * d - v) / (2.0 * math.sqrt(v))


def paired_sd_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """SD(a) - SD(b) on the same paths, with a paired standard error."""
    diff = sd_influence(a) - sd_influence(b)
    return (float(np.std(a, ddof=1) - np.std(b, ddof=1)),
            float(np.std(diff, ddof=1) / math.sqrt(len(diff))))


def check(rows: list, f: str, name: str, value: float, *, se: float = float("nan"),
          reference: float = float("nan"), tol: float = float("nan"), policy: str = "",
          rule: str = "", criterion: str, passed, note: str = "") -> None:
    """One row of the checks table. passed=None marks a number reported without a criterion."""
    z = (value - (0.0 if math.isnan(reference) else reference)) / se if se > 0 else float("nan")
    result = "reported" if passed is None else ("pass" if passed else "fail")
    rows.append({"fund": f, "check": name, "policy": policy, "rule": rule, "value": value,
                 "se": se, "reference": reference, "z": z, "tolerance": tol,
                 "criterion": criterion, "result": result, "note": note})


# ------------------------------------------------------------------------------------------
# One fund
# ------------------------------------------------------------------------------------------

def run_fund(f: str, cal, run: RunRecord, summary: list, checks: list, vols: list) -> dict:
    t0 = time.time()
    terms = fund(f)
    K, B, P = float(terms["K"]), float(terms["B"]), float(terms["P"])
    r, c, gamma = float(terms["r"]), float(terms["c"]), float(terms["gamma"])
    N = cal.N

    vc = vol_choices(f)
    if SET["vol"] not in VOL_OPTIONS:
        raise ValueError(f"config.toml [baseline] vol must be one of {VOL_OPTIONS}; got {SET['vol']!r}")
    sigma = vc[SET["vol"]]
    vols.append({"fund": f, "chosen": SET["vol"], "sigma_daily": sigma,
                 "sigma_ann": sigma * math.sqrt(252),
                 **{f"{k}_daily": vc[k] for k in VOL_OPTIONS},
                 **{f"{k}_ann": vc[k] * math.sqrt(252) for k in VOL_OPTIONS},
                 "persistence": vc["persistence"]})
    q, q_desc = distribution_schedule(f, cal)

    # lattice at the same volatility, rate and schedule; its grid error from a finer grid
    lat = {}
    for american in (True, False):
        sol = solve_lattice(sigma, K, B, r, cal, q, american=american)
        fine = solve_lattice(sigma, K, B, r, cal, q, american=american,
                             nodes_per_sd=int(SET["fine_nodes_per_sd"]),
                             width_sd=float(SET["fine_width_sd"]))
        lat[american] = (sol, float(sol.value(0, I0)), abs(float(fine.value(0, I0) - sol.value(0, I0))))
    targets = {american: build_target(K, B, r, cal, [sigma], q_sched=q, american=american,
                                      base_sigma=sigma)
               for american in (True, False)}

    n = n_paths("test")
    paths, info = simulate_paths_with_info(n, cal, r, q, sigma, rng("test", f))
    run.seed_used("test", fund=f, n=n)

    rules = {"lattice": (LatticeRule(lat[True][0]), True), "european": (EuropeanRule(), False)}
    results, values = {}, {}
    for rule_name, (rule, american) in rules.items():
        ending = rule.end(paths, B, K)
        v_mc, se_mc, disc_pay = option_value(paths, ending, K)
        values[rule_name] = (v_mc, se_mc, disc_pay)
        early = ending.exercised & (ending.tau < N)
        for pol in (Unhedged(), DailyDelta()):
            H = pol.positions(paths, ending, targets[american])
            res = run_account(paths, H, ending, P, K, c)
            del H
            s = summarize(res, P, gamma)
            results[(rule_name, pol.name)] = (res, s)
            summary.append({
                "fund": f, "rule": rule_name, "policy": pol.name, "n_paths": n,
                "sigma_daily": sigma, "sigma_ann": sigma * math.sqrt(252), "q_sched": q_desc,
                "P": P,
                **{k: s[k] for k in ("E_C", "se_E_C", "E_C_disc", "se_E_C_disc", "SD_W", "se_SD_W",
                                     "E_W", "se_E_W", "L", "se_L", "Pstar", "se_Pstar",
                                     "Pstar_payoff", "se_Pstar_payoff", "Pstar_costs")},
                "Pstar_gains": 0.0 - s["E_gains_disc"], "Pstar_risk": s["Pstar_risk"],
                "E_gains_disc": s["E_gains_disc"], "se_E_gains_disc": s["se_E_gains_disc"],
                # where SD(W) comes from: the spread of costs, and the hedging error
                "SD_C_disc": float(np.std(res.C_disc, ddof=1)),
                "SD_gains_minus_payoff": float(np.std(res.gains_disc - res.payoff_disc, ddof=1)),
                "p_knocked_out": float(ending.knocked_out.mean()),
                "p_exercised_early": float(early.mean()),
                "p_exercised_at_N": float((ending.exercised & (ending.tau == N)).mean()),
            })

    # ---- checks ------------------------------------------------------------------------
    for (rule_name, pol_name), (res, s) in results.items():
        kw = {"policy": pol_name, "rule": rule_name}
        g, se_g = s["E_gains_disc"], s["se_E_gains_disc"]
        if pol_name == "unhedged":
            check(checks, f, "mean_gains_disc_zero", g, se=se_g, tol=0.0,
                  criterion="exactly 0 (no position)", passed=bool(np.all(res.gains_disc == 0)), **kw)
        else:
            check(checks, f, "mean_gains_disc_zero", g, se=se_g,
                  criterion=f"|z| <= {Z_MAX:g}", passed=bool(abs(g / se_g) <= Z_MAX), **kw)
        gap = float(res.W.mean() - (P - res.payoff_disc.mean() - res.C_disc.mean()
                                    + res.gains_disc.mean()))
        check(checks, f, "E_W_identity", gap, tol=TOL, passed=bool(abs(gap) <= TOL),
              criterion="mean W - (P - mean payoff_disc - mean C_disc + mean gains_disc), |.| <= tol",
              **kw)
        W = res.W
        L = -W.mean() + 0.5 * gamma * np.var(W, ddof=1)
        X = W - P
        Pstar = -X.mean() + 0.5 * gamma * np.var(X, ddof=1)
        gap = float(Pstar - P - L)
        check(checks, f, "L_equals_Pstar_minus_P", gap, tol=TOL, passed=bool(abs(gap) <= TOL),
              criterion="P* - P - L from W and X = W - P, |.| <= tol", **kw)
        split = s["Pstar_payoff"] + s["Pstar_costs"] - s["E_gains_disc"] + s["Pstar_risk"]
        gap = float(s["Pstar"] - split)
        check(checks, f, "Pstar_split", gap, tol=TOL, passed=bool(abs(gap) <= TOL),
              criterion="P* - (payoff + costs - gains + risk), |.| <= tol", **kw)
        if pol_name == "unhedged":
            c_max = float(np.max(np.abs(res.C)))
            check(checks, f, "unhedged_C_zero", c_max, tol=0.0, passed=c_max == 0.0,
                  criterion="max |C| over paths = 0", **kw)
            w_gap = float(np.max(np.abs(res.W - (P - res.payoff_disc))))
            check(checks, f, "unhedged_W", w_gap, tol=TOL, passed=bool(w_gap <= TOL),
                  criterion="max over paths |W - (P - payoff_disc)| <= tol", **kw)

    for rule_name, american, label in (("lattice", True, "american"), ("european", False, "european")):
        v_mc, se_mc, _ = values[rule_name]
        _, v_lat, grid_err = lat[american]
        check(checks, f, f"value_{label}_mc_vs_lattice", v_mc, se=se_mc, reference=v_lat,
              tol=Z_MAX * se_mc + grid_err, rule=rule_name,
              passed=bool(abs(v_mc - v_lat) <= Z_MAX * se_mc + grid_err),
              criterion=f"|MC - lattice| <= {Z_MAX:g} SE + lattice grid error",
              note=f"lattice grid error {grid_err:.2e} (nodes_per_sd 8 against "
                   f"{SET['fine_nodes_per_sd']})")
        check(checks, f, f"lattice_grid_error_{label}", grid_err, tol=0.01, rule=rule_name,
              passed=bool(grid_err < 0.01),
              criterion="|V(finer grid) - V| < 0.01 (T2 done criterion)")
    d_pay = values["lattice"][2] - values["european"][2]
    prem_mc, prem_se = float(d_pay.mean()), float(d_pay.std(ddof=1) / math.sqrt(n))
    prem_lat = lat[True][1] - lat[False][1]
    check(checks, f, "early_exercise_premium_mc_vs_lattice", prem_mc, se=prem_se,
          reference=prem_lat, rule="lattice - european",
          passed=bool(abs(prem_mc - prem_lat) <= Z_MAX * prem_se),
          criterion=f"paired |MC - lattice| <= {Z_MAX:g} SE")

    un = results[("lattice", "unhedged")][0]
    dd = results[("lattice", "daily_delta")][0]
    d_sd, se_d_sd = paired_sd_diff(dd.W, un.W)
    check(checks, f, "dSD_W_delta_minus_unhedged", d_sd, se=se_d_sd, rule="lattice",
          policy="daily_delta - unhedged", passed=bool(d_sd / se_d_sd < -Z_MAX),
          criterion=f"z < -{Z_MAX:g} (the hedge lowers SD(W))")
    cmp_ = compare(dd, un, gamma)
    check(checks, f, "dL_delta_minus_unhedged", cmp_["dL"], se=cmp_["se_dL"], rule="lattice",
          policy="daily_delta - unhedged", passed=None,
          criterion="reported; no pass or fail", note="src.engine.compare, paired SE")
    check(checks, f, "simulator_redraws", float(info.n_nonpositive_level), tol=0.0,
          passed=info.n_nonpositive_level == 0,
          criterion="no draw redrawn (a redraw truncates the left tail)",
          note=f"n_bad {info.n_bad} of {info.n_draws} draws")

    run.param(**{f"{f}_sigma_daily": sigma, f"{f}_q_sched": q_desc,
                 f"{f}_sim_n_bad": info.n_bad, f"{f}_sim_n_nonpositive_level": info.n_nonpositive_level})
    run.note(f"{f}: sigma {sigma:.6f} a day ({SET['vol']}); q_sched {q_desc}; simulator bad draws "
             f"{info.n_bad}, redrawn {info.n_nonpositive_level} of {info.n_draws}")
    print(f"{f}: sigma {sigma * math.sqrt(252):.1%} a year, {n} paths, {time.time() - t0:.1f} s",
          flush=True)
    return {"sigma": sigma, "results": results, "values": values, "lat": lat,
            "prem": (prem_mc, prem_se), "dSD": (d_sd, se_d_sd), "dL": cmp_}


# ------------------------------------------------------------------------------------------
# Numbers for the report
# ------------------------------------------------------------------------------------------

def register(run: RunRecord, f: str, out: dict) -> None:
    sig_ann = 100 * out["sigma"] * math.sqrt(252)

    def num(key, value, desc, se=None, fmt=".3f", unit="USD", source=SRC_SUMMARY):
        run.number(f"{f}.gbm.{key}", value, se=se, unit=unit, fmt=fmt, source=source,
                   desc=f"{f}, constant volatility {sig_ann:.1f}% a year ({SET['vol']}): {desc}")

    num("sigma_ann", sig_ann, "daily volatility used, annualized with sqrt(252)", fmt=".1f",
        unit="percent", source=SRC_VOL)
    s = out["results"][("lattice", "unhedged")][1]
    for k, d in (("E_W", "E[W]"), ("SD_W", "SD(W)"), ("L", "L"), ("Pstar", "P*")):
        num(f"unhedged.{k}", s[k], f"{d}, unhedged, lattice exercise rule", se=s[f"se_{k}"])
    s = out["results"][("lattice", "daily_delta")][1]
    for k, d in (("E_C", "E[C], undiscounted sum of costs"),
                 ("E_C_disc", "E[C], costs discounted to t = 0"),
                 ("SD_W", "SD(W)"), ("E_W", "E[W]"), ("L", "L"), ("Pstar", "P*")):
        num(f"delta.{k}", s[k], f"{d}, daily delta, lattice exercise rule", se=s[f"se_{k}"])
    num("mean_gains_disc", s["E_gains_disc"], "mean discounted hedging gains, daily delta, "
        "lattice exercise rule (zero under the model)", se=s["se_E_gains_disc"], fmt=".4f")
    v_mc, se_mc, _ = out["values"]["lattice"]
    num("value_american_mc", v_mc, "mean discounted payoff under the lattice's exact rule",
        se=se_mc)
    num("value_american_lattice", out["lat"][True][1],
        "lattice value of the American knock-out put at t = 0, I = 100", fmt=".4f")
    v_mc, se_mc, _ = out["values"]["european"]
    num("value_european_mc", v_mc, "mean discounted payoff under European exercise", se=se_mc)
    num("value_european_lattice", out["lat"][False][1],
        "lattice value of the European knock-out put at t = 0, I = 100", fmt=".4f")
    num("early_exercise_premium_mc", out["prem"][0], "lattice rule minus European exercise, "
        "paired on the same paths", se=out["prem"][1], fmt=".4f", source=SRC_CHECKS)
    num("dSD_W_delta_minus_unhedged", out["dSD"][0], "SD(W) of daily delta minus unhedged, "
        "lattice exercise rule, paired", se=out["dSD"][1], source=SRC_CHECKS)
    num("dL_delta_minus_unhedged", out["dL"]["dL"], "L of daily delta minus unhedged, lattice "
        "exercise rule, paired", se=out["dL"]["se_dL"], source=SRC_CHECKS)


def main() -> None:
    with RunRecord(NAME, "Constant-volatility run end to end, with identity checks") as run:
        cal = contract_calendar()
        fits = PATHS["tables"] / "garch_fits.csv"
        run.input(fits, sha256=hashlib.sha256(fits.read_bytes()).hexdigest(),
                  note="GJR-GARCH-t parameters fitted to 19 Nov 2026 by 03_fit_returns; "
                       "used only for the volatility level")
        run.param(vol_choice=SET["vol"], z_max=Z_MAX, identity_tol=TOL, n_paths=n_paths("test"),
                  innovations="normal", fine_nodes_per_sd=SET["fine_nodes_per_sd"],
                  fine_width_sd=SET["fine_width_sd"], N=cal.N, u_N=float(cal.u[-1]),
                  q_sched_source="T10 q_schedule" if q_schedule is not None
                  else "zero schedule: src.distributions not on this branch")
        if q_schedule is None:
            run.note("Distribution schedule: zero for every fund, because src.distributions (T10) "
                     "is not on this branch. Rerun after T10 merges to pick up its schedule.")
        else:
            run.note("Distribution schedule: src.distributions.q_schedule(fund, cal) (T10).")
        summary, checks, vols, outs = [], [], [], {}
        for f in FUNDS:
            outs[f] = run_fund(f, cal, run, summary, checks, vols)
        run.save_table(pd.DataFrame(vols), T_VOL)
        run.save_table(pd.DataFrame(summary), T_SUMMARY)
        chk = pd.DataFrame(checks)
        run.save_table(chk, T_CHECKS)

        with pd.option_context("display.width", 200, "display.max_columns", 30):
            show = pd.DataFrame(summary)[["fund", "rule", "policy", "E_C", "E_C_disc", "SD_W",
                                          "E_W", "L", "Pstar", "se_Pstar", "E_gains_disc",
                                          "se_E_gains_disc"]]
            print(show.round(4).to_string(index=False))
            print(chk[["fund", "check", "policy", "rule", "value", "se", "reference", "z",
                       "result"]].to_string(index=False))

        failed = chk[chk["result"] == "fail"]
        if len(failed):
            raise RuntimeError("identity checks failed:\n" + failed.to_string(index=False))
        run.note(f"All {int((chk['result'] == 'pass').sum())} checks passed "
                 f"({int((chk['result'] == 'reported').sum())} rows reported without pass or fail).")
        for f in FUNDS:
            register(run, f, outs[f])
        run.number("gbm.n_paths", n_paths("test"), fmt=".0f", unit="paths", source=SRC_SUMMARY,
                   desc="Test paths per fund in the constant-volatility run")


if __name__ == "__main__":
    main()
