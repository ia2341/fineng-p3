"""11: checks of the lattice delta table on GJR-GARCH-t paths (T2 follow-up).

scripts/02_lattice_grid.py builds the table from config.toml [lattice] without any fitted
model, so a clean rebuild can run it before 03 fits the return models. This script runs after
03 and 04 and checks, per fund, that the table's volatility grid, its log-I range and the
lattice's own grid are fine enough for the GJR-GARCH-t paths that every reported hedge runs on
(DECISIONS.md, 2026-12-07, lattice grid entries). It stops with an error if a check fails, so a
later change to the model or the grid cannot quietly bring back clamping or a coarse table.
No later script reads its outputs.

1. Coverage. On n_paths("train") GJR-GARCH-t paths from rng("train", fund), with the fund's
   distribution schedule, the share of live (close, path) states whose volatility lies outside
   [sigma_min, sigma_max], for each volatility a policy may read (src.policies): the path's
   current sigma, GarchAverageVol (forecast average over the remaining life), and Leland's
   adjusted volatility on either. Live means t < tau with tau from EuropeanRule (knock-out or
   N), a superset of the states any early-exercise rule leaves alive. Standard errors treat
   paths as independent clusters. Also: each fund's GARCH variance floor sqrt(omega/(1-beta)),
   against sigma_min. Since s2_t >= omega + beta s2_{t-1}, a path started at sigma1 above the
   floor never goes below it; with alpha + asym/2 >= 0 the GARCH average cannot either, and
   Leland's volatility is above the one it adjusts.
2. Interpolation in sigma. At the geometric midpoint of each pair of neighbouring grid
   volatilities, the table's delta (linear in sigma) against a direct solve_lattice at that
   volatility, at every close t < N and every table level I_check_min <= I < B (pure sigma
   interpolation). Near the exercise boundary the delta of a daily-exercisable put jumps,
   so the error there does not shrink with more grid points; it is reported separately.
   The error away from the boundary is the maximum over levels more than boundary_sd daily
   SDs (of the higher grid volatility) above the highest exercise level over closes
   t .. t + boundary_closes, among the two grid volatilities and the midpoint. The excluded
   levels (the exercise region, the boundary, and levels where the holder waits a few days
   for an ex-date or expiry) are covered by the sampled live states of check 4.
3. Interpolation in log I. At each grid volatility, the table's delta at midpoints between
   table levels against the direct solve, away from the exercise boundary as above, with the
   last late_closes closes reported separately (there the delta is close to a step at K).
4. Total error on live states. n_states live states with sigma inside the grid, sampled from
   the paths with rng("train", fund, extra=sample_extra); the table's delta at each state's
   own (t, I, sigma) against a direct solve at that sigma. Also the delta error that clamping
   causes, on n_clamp_states sampled clamped states.
5. Lattice grid and log-I range. At sigma_min and sigma_max, values at t = 0 with the lattice
   refined (fine_nodes_per_sd, fine_width_sd), and the table's deep in-the-money limit below
   I_lo against the direct solve, at every grid volatility.
6. Reference values: the American and European value and the American delta at t = 0,
   I = 100, at each fund's GJR-GARCH-t forecast average volatility over the contract
   (config.toml [lattice.checks] ref_vol), registered as F.lattice.american_value etc. At
   t = 0 this is the volatility at which a policy with vol=GarchAverageVol reads the table, so
   american_delta0 is that daily delta hedge's first position.

Reads:  outputs/tables/garch_fits.csv (03_fit_returns, fits to 19 Nov 2026),
        outputs/cache/02_lattice_grid_<fund>[_quick].npz (02_lattice_grid), config.toml,
        data/raw price and dividend files through src.distributions (cut at 19 Nov 2026)
Writes: outputs/tables/lattice_coverage[_quick].csv, lattice_interp_error[_quick].csv,
        lattice_state_error[_quick].csv, lattice_grid_error[_quick].csv,
        lattice_ref_values[_quick].csv, lattice_checks[_quick].csv,
        outputs/runs/11_lattice_checks[_quick]_run.json, outputs/numbers/11_lattice_checks[_quick].csv
Seeds:  train (n_paths("train") paths per fund; the state samples use extra=sample_extra)
"""
import hashlib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG, CONTRACT, FUNDS, PATHS, fund, n_paths, rng  # noqa: E402
from src.data import load_fund  # noqa: E402
from src.distributions import q_schedule  # noqa: E402
from src.exercise import EuropeanRule  # noqa: E402
from src.lattice import (build_target, cache_path, load_target, solve_lattice,  # noqa: E402
                         table_settings)
from src.models import load_garch_params  # noqa: E402
from src.policies import GarchAverageVol, Leland  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.simulate import simulate_paths_with_info  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

NAME = Path(__file__).stem
SET = table_settings()
CHK = CFG["lattice"]["checks"]
QUICK = SET["quick"]
SUFFIX = "_quick" if QUICK else ""
ANN = math.sqrt(252)
I0 = float(CONTRACT["I0"])
MAX_CLAMP = float(CHK["max_clamp_share"])
MAX_INTERP = float(CHK["max_interp_err"])
MAX_GRID = float(CHK["max_grid_err"])
NEAR_SD = float(CHK["boundary_sd"])
NEAR_CLOSES = int(CHK["boundary_closes"])
LATE = int(CHK["late_closes"])
I_MIN = float(CHK["I_check_min"])
N_STATES = int(CHK["n_states_quick"] if QUICK else CHK["n_states"])
N_CLAMP = int(CHK["n_clamp_states"])
EXTRA = int(CHK["sample_extra"])
T_STRIDE = int(CHK["t_stride_quick"]) if QUICK else 1   # quick runs check fewer closes
VOL_OPTIONS = ("term_avg", "longrun", "sigma1")
TABLES = {k: f"lattice_{k}{SUFFIX}" for k in
          ("coverage", "interp_error", "state_error", "grid_error", "ref_values", "checks")}


def src(kind: str) -> str:
    return f"outputs/tables/{TABLES[kind]}.csv"


# ------------------------------------------------------------------------------------------
# Small tools
# ------------------------------------------------------------------------------------------

def vol_choices(p, N: int) -> dict:
    """Daily volatilities from a GJR-GARCH-t fit: forecast average over the N steps from
    sigma1, long-run, sigma1; and the variance floor sqrt(omega / (1 - beta))."""
    phi = p.alpha + 0.5 * p.asym + p.beta
    if not 0 <= phi < 1:
        raise ValueError(f"GJR-GARCH persistence {phi} is not in [0, 1)")
    s2_bar = p.omega / (1.0 - phi)
    s2_avg = s2_bar + (p.sigma1 ** 2 - s2_bar) * (1.0 - phi ** N) / (N * (1.0 - phi))
    return {"term_avg": math.sqrt(s2_avg), "longrun": math.sqrt(s2_bar),
            "sigma1": float(p.sigma1), "floor": math.sqrt(p.omega / (1.0 - p.beta))}


def cluster_share(mask: np.ndarray, live: np.ndarray) -> tuple[float, float]:
    """Share of live states with mask set, and its SE with paths as independent clusters."""
    c = (mask & live).sum(axis=0).astype(float)
    n = live.sum(axis=0).astype(float)
    share = c.sum() / n.sum()
    m = len(n)
    se = math.sqrt(np.sum((c - share * n) ** 2) / (m * (m - 1))) / n.mean()
    return float(share), float(se)


def exercise_level(sol, K: float) -> np.ndarray:
    """(N+1,): highest level at which the holder exercises at close t on the lattice's own
    grid (automatic exercise in the money at N included); 0 where nobody exercises."""
    I = np.exp(sol.x)
    pay = np.maximum(K - I, 0.0)
    ex = (sol.V <= pay[None, :] + 1e-10) & (I < K)[None, :]
    ex[0] = False                                   # no exercise at t = 0
    return np.where(ex, I[None, :], 0.0).max(axis=1)


def ahead(level: np.ndarray, closes: int) -> np.ndarray:
    """Highest exercise level over closes t .. t + closes."""
    pad = np.concatenate([level, np.zeros(closes)])
    return np.max(np.vstack([pad[i:i + len(level)] for i in range(closes + 1)]), axis=0)


def away_from_boundary(I: np.ndarray, level: float, sigma: float) -> np.ndarray:
    """True more than NEAR_SD daily SDs above the exercise level; False at or below it.

    The excluded side holds the exercise region (delta -1 at every volatility, error 0), the
    boundary itself (where the delta jumps), and levels below the coming week's exercise level
    at which the holder waits for an ex-date or for expiry. A two-sided band would test that
    last group, where the delta also moves fast with volatility; the sampled live states in
    state_errors cover it instead, weighted by how often paths visit it.
    """
    if level <= 0.0:
        return np.ones(I.shape, dtype=bool)
    return np.log(I / level) > NEAR_SD * sigma


def check(rows: list, f: str, name: str, value: float, bound: float, passed, criterion: str,
          note: str = "") -> None:
    """passed=None: reported without pass or fail (quick runs, or no criterion)."""
    rows.append({"fund": f, "check": name, "value": value, "bound": bound,
                 "result": "reported" if passed is None else ("pass" if passed else "fail"),
                 "criterion": criterion, "note": note})


# ------------------------------------------------------------------------------------------
# 1. Coverage
# ------------------------------------------------------------------------------------------

def coverage(f, paths, live, params, target, vc) -> tuple[list, dict]:
    N = paths.N
    sig = paths.sigma
    gav = np.empty_like(sig)
    avg = GarchAverageVol(params)
    for t in range(N + 1):
        gav[t] = avg(t, sig[t], N)
    lel = Leland()
    readings = {"sigma": sig, "garch_avg": gav, "leland": lel.leland_vol(sig),
                "leland_garch_avg": lel.leland_vol(gav)}
    lo, hi = target.sigma_range
    rows, shares = [], {}
    n_live = int(live.sum())
    for name, v in readings.items():
        below, se_b = cluster_share(v < lo, live)
        above, se_a = cluster_share(v > hi, live)
        total, se_t = cluster_share(target.clamped(v), live)
        x = v[live]
        shares[name] = (total, se_t)
        rows.append({"fund": f, "reading": name, "n_paths": paths.n, "n_live_states": n_live,
                     "sigma_min": lo, "sigma_max": hi, "share_below": below, "se_below": se_b,
                     "share_above": above, "se_above": se_a, "share_clamped": total,
                     "se_clamped": se_t, "bound": MAX_CLAMP,
                     "min": float(x.min()), "q005": float(np.quantile(x, 0.005)),
                     "median": float(np.median(x)), "q995": float(np.quantile(x, 0.995)),
                     "q999": float(np.quantile(x, 0.999)), "max": float(x.max()),
                     "garch_floor": vc["floor"]})
    below_lo, se_lo = cluster_share(paths.I < float(np.exp(target.logI[0])), live)
    for row in rows:
        row.update({"share_I_below_lo": below_lo, "se_I_below_lo": se_lo})
    shares["q995_sigma_ann"] = 100 * rows[0]["q995"] * ANN
    return rows, shares


# ------------------------------------------------------------------------------------------
# 2, 3 and 5. Deterministic tests on the table
# ------------------------------------------------------------------------------------------

def grid_tests(f, target, cal, q, K, B, r) -> tuple[list, dict]:
    N = cal.N
    nps, wsd = int(SET["nodes_per_sd"]), float(SET["width_sd"])
    sg = target.sigmas
    Inode = np.exp(target.logI)
    In = Inode[:-1][Inode[:-1] >= I_MIN]           # the top node is B itself (left limit)
    xm = 0.5 * (target.logI[1:] + target.logI[:-1])
    Im = np.exp(xm)
    Im = Im[Im >= I_MIN]
    I_lo = float(Inode[0])
    I_tail = np.exp(np.linspace(np.log(0.25 * I_lo), np.log(I_lo), 41))[:-1]
    ts = np.arange(0, N, T_STRIDE)

    def solve(s):
        return solve_lattice(s, K, B, r, cal, q, american=True, nodes_per_sd=nps, width_sd=wsd)

    sols = [solve(s) for s in sg]
    levels = [ahead(exercise_level(sol, K), NEAR_CLOSES) for sol in sols]
    rows = []
    worst = {"sigma_all": 0.0, "sigma_away": 0.0, "logI_away_early": 0.0, "logI_away_late": 0.0,
             "logI_all": 0.0, "tail": 0.0, "tail_value": 0.0}

    # 2. pure sigma interpolation, at table levels, midpoints between grid volatilities
    for k in range(len(sg) - 1):
        m = math.sqrt(sg[k] * sg[k + 1]) if SET["spacing"] == "log" else 0.5 * (sg[k] + sg[k + 1])
        sol = solve(m)
        lev = np.maximum.reduce([levels[k], levels[k + 1],
                                 ahead(exercise_level(sol, K), NEAR_CLOSES)])
        e_all, e_away, n_near, n_pts = 0.0, 0.0, 0, 0
        loc = (np.nan, np.nan)
        for t in ts:
            e = np.abs(target.opt_delta(t, In, np.full(In.shape, m)) - np.minimum(sol.delta(t, In), 0.0))
            away = away_from_boundary(In, lev[t], sg[k + 1])
            e_all = max(e_all, float(e.max()))
            if away.any() and e[away].max() > e_away:
                j = int(np.argmax(np.where(away, e, -1.0)))
                e_away, loc = float(e[j]), (int(t), float(In[j]))
            n_near += int((~away).sum())
            n_pts += In.size
        rows.append({"fund": f, "test": "sigma_midpoint", "sigma": m, "sigma_lo": sg[k],
                     "sigma_hi": sg[k + 1], "max_err": e_all, "max_err_away": e_away,
                     "worst_t_away": loc[0], "worst_I_away": loc[1],
                     "share_excluded": n_near / n_pts, "n_points": n_pts})
        worst["sigma_all"] = max(worst["sigma_all"], e_all)
        worst["sigma_away"] = max(worst["sigma_away"], e_away)

    # 3. pure log-I interpolation at the grid volatilities; 5. the tail below I_lo
    for k, (s, sol) in enumerate(zip(sg, sols)):
        e_all, e_early, e_late, n_near, n_pts = 0.0, 0.0, 0.0, 0, 0
        e_tail, e_tail_v = 0.0, 0.0
        for t in ts:
            sv = np.full(Im.shape, s)
            e = np.abs(target.opt_delta(t, Im, sv) - np.minimum(sol.delta(t, Im), 0.0))
            away = away_from_boundary(Im, levels[k][t], s)
            e_all = max(e_all, float(e.max()))
            if away.any():
                if t < N - LATE:
                    e_early = max(e_early, float(e[away].max()))
                else:
                    e_late = max(e_late, float(e[away].max()))
            n_near += int((~away).sum())
            n_pts += Im.size
            st = np.full(I_tail.shape, s)
            e_tail = max(e_tail, float(np.max(np.abs(
                target.opt_delta(t, I_tail, st) - np.minimum(sol.delta(t, I_tail), 0.0)))))
            e_tail_v = max(e_tail_v, float(np.max(np.abs(
                target.value(t, I_tail, st) - sol.value(t, I_tail)))))
        rows.append({"fund": f, "test": "logI_midpoint", "sigma": s, "sigma_lo": s, "sigma_hi": s,
                     "max_err": e_all, "max_err_away": e_early, "max_err_away_late": e_late,
                     "share_excluded": n_near / n_pts, "n_points": n_pts,
                     "tail_delta_err": e_tail, "tail_value_err": e_tail_v})
        worst["logI_all"] = max(worst["logI_all"], e_all)
        worst["logI_away_early"] = max(worst["logI_away_early"], e_early)
        worst["logI_away_late"] = max(worst["logI_away_late"], e_late)
        worst["tail"] = max(worst["tail"], e_tail)
        worst["tail_value"] = max(worst["tail_value"], e_tail_v)
    return rows, worst


def grid_error(f, target, cal, q, K, B, r) -> tuple[list, float]:
    """Values at t = 0 with the lattice refined, at the grid's two ends."""
    nps, wsd = int(SET["nodes_per_sd"]), float(SET["width_sd"])
    fnps, fwsd = int(CHK["fine_nodes_per_sd"]), float(CHK["fine_width_sd"])
    Inode = np.exp(target.logI)
    In = Inode[:-1][Inode[:-1] >= I_MIN]           # the top node is B itself (left limit)
    rows, worst = [], 0.0
    for s in target.sigma_range:
        row = {"fund": f, "sigma": s, "sigma_ann": s * ANN, "nodes_per_sd": nps, "width_sd": wsd,
               "fine_nodes_per_sd": fnps, "fine_width_sd": fwsd}
        for american, lab in ((True, "american"), (False, "european")):
            base = solve_lattice(s, K, B, r, cal, q, american=american, nodes_per_sd=nps,
                                 width_sd=wsd)
            fine = solve_lattice(s, K, B, r, cal, q, american=american, nodes_per_sd=fnps,
                                 width_sd=fwsd)
            v, vf = float(base.value(0, I0)), float(fine.value(0, I0))
            dmax, dloc = 0.0, (np.nan, np.nan)
            for t in range(0, cal.N, T_STRIDE):
                d = np.abs(base.delta(t, In) - fine.delta(t, In))
                if d.max() > dmax:
                    dmax, dloc = float(d.max()), (t, float(In[np.argmax(d)]))
            row.update({f"{lab}": v, f"{lab}_fine": vf, f"{lab}_change": vf - v,
                        f"{lab}_delta_change_max": dmax, f"{lab}_delta_change_worst_t": dloc[0],
                        f"{lab}_delta_change_worst_I": dloc[1]})
            worst = max(worst, abs(vf - v))
            if american:
                row["american_table"] = float(target.value(0, I0, s))
                row["american_table_minus_fine"] = row["american_table"] - vf
                worst = max(worst, abs(row["american_table_minus_fine"]))
                # the table's log-I step refined: twice the points, same range
                fine_I = build_target(K, B, r, cal, [s], q_sched=q, american=True,
                                      n_I=2 * len(target.logI) - 1, I_lo=float(Inode[0]),
                                      nodes_per_sd=nps, width_sd=wsd)
                row["american_table_2nI"] = float(fine_I.value(0, I0, s))
        rows.append(row)
    return rows, worst


# ------------------------------------------------------------------------------------------
# 4. Total error on sampled live states, and the clamp's error
# ------------------------------------------------------------------------------------------

def state_errors(f, paths, live, target, cal, q, K, B, r, g) -> tuple[dict, dict]:
    nps, wsd = int(SET["nodes_per_sd"]), float(SET["width_sd"])
    sig = paths.sigma
    clamp = target.clamped(sig)

    def direct(t, I, s):
        sol = solve_lattice(s, K, B, r, cal, q, american=True, nodes_per_sd=nps, width_sd=wsd)
        return min(float(sol.delta(int(t), I)), 0.0)

    out = {}
    for kind, mask, n_want in (("in_grid", live & ~clamp, N_STATES),
                               ("clamped", live & clamp, N_CLAMP)):
        ti, pi = np.nonzero(mask)
        n = min(n_want, ti.size)
        res = {"fund": f, "sample": kind, "n_candidates": int(ti.size), "n_sampled": n}
        if n:
            pick = g.choice(ti.size, n, replace=False)
            t, p = ti[pick], pi[pick]
            I, s = paths.I[t, p], sig[t, p]
            tab = np.array([float(target.opt_delta(int(t[j]), np.array([I[j]]),
                                                   np.array([s[j]]))[0]) for j in range(n)])
            ref = np.array([direct(t[j], I[j], s[j]) for j in range(n)])
            e = np.abs(tab - ref)
            j = int(np.argmax(e))
            share = float(np.mean(e > MAX_INTERP))
            res.update({"share_I_below_lo": float(np.mean(I < float(np.exp(target.logI[0])))),
                        "mean_err": float(e.mean()), "se_mean_err": float(e.std(ddof=1) / math.sqrt(n))
                        if n > 1 else float("nan"),
                        "p90_err": float(np.quantile(e, 0.90)), "p99_err": float(np.quantile(e, 0.99)),
                        "max_err": float(e.max()), "share_above_bound": share,
                        "se_share_above_bound": math.sqrt(share * (1 - share) / n),
                        "worst_t": int(t[j]), "worst_I": float(I[j]), "worst_sigma": float(s[j]),
                        "sigma_min_sampled": float(s.min()), "sigma_max_sampled": float(s.max())})
        out[kind] = res
    return out["in_grid"], out["clamped"]


# ------------------------------------------------------------------------------------------
# 6. Reference values
# ------------------------------------------------------------------------------------------

def reference_values(f, vc, target, cal, q, K, B, r) -> list:
    nps, wsd = int(SET["nodes_per_sd"]), float(SET["width_sd"])
    rows = []
    for name in VOL_OPTIONS:
        s = vc[name]
        am = solve_lattice(s, K, B, r, cal, q, american=True, nodes_per_sd=nps, width_sd=wsd)
        eu = solve_lattice(s, K, B, r, cal, q, american=False, nodes_per_sd=nps, width_sd=wsd)
        rows.append({"fund": f, "vol": name, "chosen": name == CHK["ref_vol"],
                     "sigma_daily": s, "sigma_ann": s * ANN,
                     "american": float(am.value(0, I0)), "european": float(eu.value(0, I0)),
                     "american_delta0": float(am.delta(0, I0)),
                     "american_gamma0": float(am.gamma(0, I0)),
                     "table_american": float(target.value(0, I0, s)),
                     "table_delta0": float(target.opt_delta(0, I0, s))})
    return rows


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------

def register(run, f, shares, cov_rows, worst, st, grid_worst, ref) -> None:
    def num(key, value, desc, unit="", fmt=".4f", se=None, source=None):
        run.number(f"{f}.lattice.{key}", value, se=se, unit=unit, fmt=fmt, desc=f"{f}: {desc}",
                   source=source)

    for name, label in (("sigma", "the path's current volatility"),
                        ("garch_avg", "the GJR-GARCH forecast average volatility over the "
                                      "remaining life"),
                        ("leland", "Leland's adjusted volatility")):
        share, se = shares[name]
        num(f"clamp_share_{name}", 100 * share, se=100 * se, unit="percent", fmt=".2f",
            source=src("coverage"),
            desc=f"live GJR-GARCH-t states whose {label} lies outside the delta table's "
                 "volatility grid (lookups clamped)")
    num("sigma_live_p995_ann", shares["q995_sigma_ann"], unit="percent", fmt=".0f",
        source=src("coverage"),
        desc="99.5th percentile of the current GJR-GARCH-t volatility over live states, "
             "annualized")
    num("sigma_floor_ann", 100 * cov_rows[0]["garch_floor"] * ANN, unit="percent", fmt=".1f",
        source=src("coverage"),
        desc="lowest volatility the GJR-GARCH-t fit can reach, sqrt(omega / (1 - beta)), "
             "annualized")
    num("interp_err_away_max", worst["sigma_away"], source=src("interp_error"),
        desc="largest delta error of the table's linear interpolation in volatility, at "
             "midpoints between grid volatilities, away from the exercise boundary")
    num("interp_err_max", worst["sigma_all"], source=src("interp_error"),
        desc="largest delta error of the table's linear interpolation in volatility, at "
             "midpoints between grid volatilities, exercise boundary included")
    num("logI_err_away_max", worst["logI_away_early"], source=src("interp_error"),
        desc=f"largest delta error of the table's linear interpolation in log I, away from "
             f"the exercise boundary, closes before the last {LATE}")
    if "mean_err" in st:
        num("state_err_mean", st["mean_err"], se=st["se_mean_err"], fmt=".5f",
            source=src("state_error"),
            desc=f"mean absolute delta error of the table against a direct lattice solve, "
                 f"{st['n_sampled']} sampled live GJR-GARCH-t states")
        num("state_err_p99", st["p99_err"], source=src("state_error"),
            desc="99th percentile of the absolute delta error of the table, sampled live states")
        num("state_err_max", st["max_err"], source=src("state_error"),
            desc="largest absolute delta error of the table, sampled live states")
    num("grid_err_ends", grid_worst, unit="USD", fmt=".1e", source=src("grid_error"),
        desc="largest change in the value at t = 0 when the lattice or the table is refined, "
             "at the lowest and highest grid volatility")
    num("tail_err_max", worst["tail"], source=src("interp_error"),
        desc="largest delta error of the table's deep in-the-money limit below I_lo, any grid "
             "volatility")
    r = next(x for x in ref if x["chosen"])
    vdesc = (f"constant volatility {r['sigma_ann']:.1%} a year (GJR-GARCH-t {r['vol']}), "
             "with the fund's distribution schedule")
    num("ref_sigma_ann", 100 * r["sigma_ann"], unit="percent", fmt=".1f", source=src("ref_values"),
        desc=f"volatility behind the lattice reference values ({r['vol']}), annualized")
    num("american_value", r["american"], unit="USD", fmt=".3f", source=src("ref_values"),
        desc=f"American knock-out put value at t = 0, I = 100, {vdesc}")
    num("european_value", r["european"], unit="USD", fmt=".3f", source=src("ref_values"),
        desc=f"European knock-out put value at t = 0, I = 100, {vdesc}")
    num("american_delta0", r["american_delta0"], fmt=".4f", source=src("ref_values"),
        desc=f"American knock-out put delta dV/dI at t = 0, I = 100, {vdesc}; on the trade "
             "date a policy with vol=GarchAverageVol reads the table at this volatility")


def main() -> None:
    with RunRecord(NAME, "Checks of the lattice delta table on GJR-GARCH-t paths") as run:
        t_start = time.time()
        cal = contract_calendar()
        N = cal.N
        fits = PATHS["tables"] / "garch_fits.csv"
        run.input(fits, sha256=hashlib.sha256(fits.read_bytes()).hexdigest(),
                  note="GJR-GARCH-t parameters fitted to 19 Nov 2026 by 03_fit_returns")
        run.param(**{k: v for k, v in CHK.items()}, t_stride=T_STRIDE,
                  n_states_used=N_STATES, n_paths=n_paths("train"),
                  table={k: (v.tolist() if isinstance(v, np.ndarray) else v)
                         for k, v in SET.items()})
        cov, interp, states, grid, refs, checks = [], [], [], [], [], []
        for f in FUNDS:
            t0 = time.time()
            terms = fund(f)
            K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
            load_fund(f, record=run)
            q = q_schedule(f, cal)
            params = load_garch_params(f)
            vc = vol_choices(params, N)
            target = load_target(f)
            run.input(cache_path(f), note="delta table written by 02_lattice_grid (not tracked)")
            if not np.allclose(target.sigmas, SET["sigmas"]) or len(target.logI) != int(SET["n_I"]):
                raise RuntimeError(f"{f}: the cached table does not match config.toml [lattice]; "
                                   "rerun scripts/02_lattice_grid.py")

            n = n_paths("train")
            paths, info = simulate_paths_with_info(n, cal, r, q, params, rng("train", f))
            run.seed_used("train", fund=f, n=n)
            ending = EuropeanRule().end(paths, B, K)
            live = np.arange(N + 1)[:, None] < ending.tau[None, :]

            rows, shares = coverage(f, paths, live, params, target, vc)
            cov += rows
            for row in rows:
                ok = row["share_clamped"] <= MAX_CLAMP
                check(checks, f, f"clamp_share_{row['reading']}", row["share_clamped"], MAX_CLAMP,
                      ok, "share of live states outside the volatility grid <= bound",
                      note=f"SE {row['se_clamped']:.2e}; above {row['share_above']:.2e}, "
                           f"below {row['share_below']:.2e}")
            check(checks, f, "garch_floor_above_sigma_min", vc["floor"], float(target.sigmas[0]),
                  bool(vc["floor"] > target.sigmas[0] and params.sigma1 >= vc["floor"]
                       and params.alpha + 0.5 * params.asym >= 0),
                  "sqrt(omega / (1 - beta)) > sigma_min, with sigma1 above it and "
                  "alpha + asym/2 >= 0: no simulated volatility, GARCH average or Leland "
                  "volatility can fall below the grid")

            rows, worst = grid_tests(f, target, cal, q, K, B, r)
            interp += rows
            check(checks, f, "interp_sigma_away_max", worst["sigma_away"], MAX_INTERP,
                  None if QUICK else worst["sigma_away"] <= MAX_INTERP,
                  "largest delta error at volatility midpoints, away from the exercise boundary")
            check(checks, f, "interp_sigma_max", worst["sigma_all"], float("nan"), None,
                  "reported: the delta jumps at the daily exercise boundary")
            check(checks, f, "interp_logI_away_max", worst["logI_away_early"], MAX_INTERP,
                  None if QUICK else worst["logI_away_early"] <= MAX_INTERP,
                  f"largest delta error at log-I midpoints, away from the exercise boundary, "
                  f"closes t < N - {LATE}")
            check(checks, f, "interp_logI_away_late_max", worst["logI_away_late"], float("nan"),
                  None, f"reported: the last {LATE} closes, where the delta nears a step at K")
            check(checks, f, "tail_below_I_lo", worst["tail"], MAX_INTERP,
                  None if QUICK else worst["tail"] <= MAX_INTERP,
                  "largest delta error of the deep in-the-money limit below I_lo",
                  note=f"value error {worst['tail_value']:.2e} USD")

            g = rng("train", f, extra=EXTRA)
            st, cl = state_errors(f, paths, live, target, cal, q, K, B, r, g)
            states += [st, cl]
            if "p99_err" in st:
                check(checks, f, "state_err_p99", st["p99_err"], MAX_INTERP,
                      None if QUICK else st["p99_err"] <= MAX_INTERP,
                      "99th percentile of |table delta - direct solve| on sampled live states",
                      note=f"mean {st['mean_err']:.2e}, max {st['max_err']:.3f}")

            rows, gw = grid_error(f, target, cal, q, K, B, r)
            grid += rows
            check(checks, f, "grid_error_ends", gw, MAX_GRID, None if QUICK else gw < MAX_GRID,
                  "largest value change at t = 0 when the lattice or table is refined, "
                  "at sigma_min and sigma_max (T2 done criterion)")

            ref = reference_values(f, vc, target, cal, q, K, B, r)
            refs += ref
            register(run, f, shares, [x for x in cov if x["fund"] == f], worst, st, gw, ref)
            run.param(**{f"{f}_sim_n_bad": info.n_bad,
                         f"{f}_sim_n_nonpositive_level": info.n_nonpositive_level,
                         f"{f}_seconds": round(time.time() - t0, 1)})
            run.note(f"{f}: {n} paths, {int(live.sum())} live states; simulator redrew "
                     f"{info.n_nonpositive_level} of {info.n_draws} draws")
            print(f"{f}: clamped {', '.join(f'{k} {100 * v[0]:.3f}%' for k, v in shares.items() if isinstance(v, tuple))}; "
                  f"interp away {worst['sigma_away']:.4f}, logI away {worst['logI_away_early']:.4f}, "
                  f"states p99 {st.get('p99_err', float('nan')):.4f}; {time.time() - t0:.0f} s",
                  flush=True)
            del paths, live

        run.save_table(pd.DataFrame(cov), TABLES["coverage"])
        run.save_table(pd.DataFrame(interp), TABLES["interp_error"])
        run.save_table(pd.DataFrame(states), TABLES["state_error"])
        run.save_table(pd.DataFrame(grid), TABLES["grid_error"])
        run.save_table(pd.DataFrame(refs), TABLES["ref_values"])
        ck = pd.DataFrame(checks)
        run.save_table(ck, TABLES["checks"])
        run.param(seconds_total=round(time.time() - t_start, 1))
        print(ck[["fund", "check", "value", "bound", "result"]].to_string(index=False))
        failed = ck[ck["result"] == "fail"]
        if len(failed):
            raise RuntimeError("lattice checks failed:\n" + failed.to_string(index=False))


if __name__ == "__main__":
    main()
