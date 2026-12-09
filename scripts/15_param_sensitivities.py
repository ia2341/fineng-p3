"""15: P* when the GJR-GARCH-t parameters change: estimation window and estimation error.

Two questions a committee asks of any fitted model, answered with the hedge, exercise rule and
lattice table held as chosen (as in 10_sensitivities, nothing is retuned):

1. Estimation window. The forward model is fitted on each fund's full history; 03 also fitted
   the last 10 years (and, for XLK, returns from 2003), which scored lower on the holdout.
   P* under each of those fits, on the n_paths("test") paths from rng("test", fund), the paths
   of the base case, so each difference from the base P* is paired.

2. Estimation error. The full-history fit is one draw from what the data could have given.
   Each of n_fits circular block-bootstrap resamples of the fund's daily returns (blocks of
   block_days, keeping volatility clustering within a block) is refitted by maximum likelihood;
   its sigma1 comes from filtering the actual returns to 19 Nov 2026 with the refitted
   parameters, so the starting volatility moves only through the parameters. P* under each
   refit uses n_paths_each paths from rng("test", fund), and the base case is rerun on the same
   paths, so each draw's difference is paired. Block resampling breaks volatility clusters at
   the joins, so the refits' persistence and P* sit below the full-sample fit's on average.
   Reported: the spread of P* across refits (its SD), and the 5% and 95% points and the share
   of refits under which the premium verdict flips after centring the refits on the base
   (P*_i - mean + base); the uncentred figures and the mean shift are registered too.
   Refits with persistence at or above max_persistence are kept in the table and counted, and
   left out of the spread (the simulator needs a stationary variance).

Reads:  data/raw prices and dividends to 19 Nov 2026; outputs/tables/garch_fits.csv (03);
        the frozen rule, lattice table and chosen hedge (06, 02, 07)
Writes: outputs/tables/param_sensitivities.csv, param_sensitivities_draws.csv,
        param_sensitivities_report.csv, outputs/runs/15_param_sensitivities_run.json,
        outputs/numbers/15_param_sensitivities.csv
Seeds:  rng("test", fund) for paths; rng("bootstrap", fund, extra=boot_extra) for resamples
"""
import dataclasses
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import data as D  # noqa: E402
from src import models as M  # noqa: E402
from src.backtest import block_indices  # noqa: E402
from src.config import CFG, FUNDS, fund, n_paths, quick_mode, rng  # noqa: E402
from src.distributions import q_schedule  # noqa: E402
from src.engine import run_account, summarize  # noqa: E402
from src.exercise import load_frozen_rule  # noqa: E402
from src.hedge_choice import load_chosen_spec  # noqa: E402
from src.lattice import load_target  # noqa: E402
from src.models import load_garch_params  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.sensitivities import paired_diff  # noqa: E402
from src.simulate import simulate_paths_with_info  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

NAME = Path(__file__).stem
QUICK = quick_mode()
SUFFIX = "_quick" if QUICK else ""
SC = CFG["param_sensitivity"]
CUTOFF = pd.Timestamp(CFG["data"]["cutoff"])
WINDOWS = {"VTI": ["10y"], "GLD": ["10y"], "XLK": ["10y", "from2003"]}
WINDOW_LABEL = {"10y": "GJR-GARCH-t fitted on the last 10 years",
                "from2003": "GJR-GARCH-t fitted on returns from 2003"}


def score(paths, ending, policy, target, terms) -> tuple[dict, np.ndarray]:
    P, K, c, gamma = terms["P"], terms["K"], terms["c"], terms["gamma"]
    H = policy.positions(paths, ending, target)
    res = run_account(paths, H, ending, P, K, c)
    return summarize(res, P, gamma), res.W


def main() -> None:
    with RunRecord(NAME, "P* under other GJR-GARCH-t fits: estimation window and estimation error") as run:
        cal = contract_calendar()
        n = n_paths("test")
        n_each = int(SC["n_paths_each_quick"] if QUICK else SC["n_paths_each"])
        n_fits = int(SC["n_fits_quick"] if QUICK else SC["n_fits"])
        block_days = int(SC["block_days"])
        max_p = float(SC["max_persistence"])
        extra = int(SC["boot_extra"])
        run.param(n_paths_window=n, n_paths_each=n_each, n_fits=n_fits, block_days=block_days,
                  max_persistence=max_p, boot_extra=extra,
                  held_fixed="chosen hedge (07), frozen exercise rule (06), lattice table (02)")
        rows, draws, report = [], [], []
        for f in FUNDS:
            terms = fund(f)
            K, B, r, P, gamma = (float(terms[k]) for k in ("K", "B", "r", "P", "gamma"))
            q = q_schedule(f, cal)
            base_p = load_garch_params(f)
            rule = load_frozen_rule(f)
            target = load_target(f)
            policy = load_chosen_spec(f).policy(base_p)
            src = f"outputs/tables/param_sensitivities{SUFFIX}.csv"

            # 1. estimation window, paired with the base on the full test paths ----------------
            paths, _ = simulate_paths_with_info(n, cal, r, q, base_p, rng("test", f))
            s_base, W_base = score(paths, rule.end(paths, B, K), policy, target, terms)
            del paths
            run.seed_used("test", fund=f, n=n)
            for w in WINDOWS[f]:
                pw = load_garch_params(f, window=w)
                paths, info = simulate_paths_with_info(n, cal, r, q, pw, rng("test", f))
                s_w, W_w = score(paths, rule.end(paths, B, K), policy, target, terms)
                del paths
                d, se = paired_diff(W_w, W_base, gamma)
                rows.append({"fund": f, "run": f"window_{w}", "label": WINDOW_LABEL[w], "n_paths": n,
                             "Pstar": s_w["Pstar"], "se_Pstar": s_w["se_L"], "dPstar": d, "se_dPstar": se,
                             "persistence": pw.alpha + pw.beta + pw.asym / 2,
                             "sigma1_ann": pw.sigma1 * math.sqrt(252),
                             "uncond_vol_ann": math.sqrt(pw.omega / (1 - (pw.alpha + pw.beta + pw.asym / 2)))
                             * math.sqrt(252), "n_bad": info.n_bad})
                run.number(f"{f}.param.Pstar_window_{w}", s_w["Pstar"], se=s_w["se_L"], unit="USD", fmt=".3f",
                           desc=f"P* with the chosen hedge when the model is {WINDOW_LABEL[w]}", source=src)
                run.number(f"{f}.param.dPstar_window_{w}", d, se=se, unit="USD", fmt=".3f",
                           desc=f"P* change from the base when the model is {WINDOW_LABEL[w]} "
                                f"(paired SE)", source=src)
            run.seed_used("test", fund=f, n=n * len(WINDOWS[f]))
            del W_base

            # 2. estimation error: block-bootstrap refits -----------------------------------------
            df = D.load_fund(f, record=run)
            rr = df.set_index(pd.to_datetime(df["date"]))["total_ret"].dropna()
            assert rr.index.max() <= CUTOFF
            x = rr.to_numpy(float)
            paths, _ = simulate_paths_with_info(n_each, cal, r, q, base_p, rng("test", f))
            s0, W0 = score(paths, rule.end(paths, B, K), policy, target, terms)
            del paths
            g = rng("bootstrap", f, extra=extra)
            for i in range(n_fits):
                idx = block_indices(len(x), block_days, g)
                fit = M.fit_gjr(pd.Series(x[idx], index=rr.index), asym=True, dist="t")
                p_i = fit.params
                _, s1 = M.filter_variance(p_i, x)
                pers = p_i.alpha + p_i.beta + p_i.asym / 2
                row = {"fund": f, "draw": i, "converged": bool(fit.converged), "omega": p_i.omega,
                       "alpha": p_i.alpha, "asym": p_i.asym, "beta": p_i.beta, "nu": p_i.nu,
                       "persistence": pers, "sigma1_ann": s1 * math.sqrt(252), "used": False}
                if fit.converged and pers < max_p:
                    p_i = dataclasses.replace(p_i, sigma1=float(s1))
                    paths, info = simulate_paths_with_info(n_each, cal, r, q, p_i, rng("test", f))
                    s_i, W_i = score(paths, rule.end(paths, B, K), policy, target, terms)
                    del paths
                    d, se = paired_diff(W_i, W0, gamma)
                    row.update({"used": True, "Pstar": s_i["Pstar"], "dPstar": d, "se_dPstar": se,
                                "n_bad": info.n_bad})
                draws.append(row)
            run.seed_used("bootstrap", fund=f, n=n_fits)
            run.seed_used("test", fund=f, n=n_each * (1 + n_fits))
            dr = pd.DataFrame([d for d in draws if d["fund"] == f])
            u = dr[dr["used"]]
            ps = u["Pstar"].to_numpy(float)
            # Block resampling breaks volatility clusters at the joins, so the refits' persistence,
            # and with it P*, sit below the full-sample fit's. Keep the spread, centre it on the
            # base (P*_i - mean + base, on the same paths) for the range and the flip share.
            pc = ps - ps.mean() + s0["Pstar"]
            below = s_base["Pstar"] <= P
            flips = (pc > P) if below else (pc <= P)
            flips_raw = (ps > P) if below else (ps <= P)
            summ = {"fund": f, "run": "param_bootstrap", "label": "block-bootstrap refits of GJR-GARCH-t",
                    "n_paths": n_each, "n_fits": n_fits, "n_used": len(u),
                    "n_dropped": int(len(dr) - len(u)), "Pstar_base_same_paths": s0["Pstar"],
                    "Pstar": float(ps.mean()), "sd_Pstar": float(ps.std(ddof=1)),
                    "mean_shift": float(ps.mean() - s0["Pstar"]),
                    "Pstar_q05": float(np.quantile(pc, 0.05)), "Pstar_q95": float(np.quantile(pc, 0.95)),
                    "share_flip": float(flips.mean()),
                    "Pstar_q05_raw": float(np.quantile(ps, 0.05)), "Pstar_q95_raw": float(np.quantile(ps, 0.95)),
                    "share_flip_raw": float(flips_raw.mean()),
                    "persistence_median": float(u["persistence"].median()),
                    "persistence_q05": float(u["persistence"].quantile(0.05)),
                    "persistence_q95": float(u["persistence"].quantile(0.95)),
                    "sigma1_ann_q05": float(u["sigma1_ann"].quantile(0.05)),
                    "sigma1_ann_q95": float(u["sigma1_ann"].quantile(0.95))}
            rows.append(summ)
            nb = f"{len(u)} refits on {n_each} paths each"
            run.number(f"{f}.param.sd_Pstar", summ["sd_Pstar"], unit="USD", fmt=".3f",
                       desc=f"SD of P* across block-bootstrap refits of GJR-GARCH-t ({nb})", source=src)
            run.number(f"{f}.param.Pstar_q05", summ["Pstar_q05"], unit="USD", fmt=".2f",
                       desc=f"5% point of P* across refits, centred on the base ({nb})", source=src)
            run.number(f"{f}.param.Pstar_q95", summ["Pstar_q95"], unit="USD", fmt=".2f",
                       desc=f"95% point of P* across refits, centred on the base ({nb})", source=src)
            run.number(f"{f}.param.share_flip", 100 * summ["share_flip"], unit="%", fmt=".1f",
                       desc=f"share of refits, centred on the base, under which the premium verdict "
                            f"flips ({nb})", source=src)
            run.number(f"{f}.param.share_flip_raw", 100 * summ["share_flip_raw"], unit="%", fmt=".1f",
                       desc=f"the same share before centring ({nb})", source=src)
            run.number(f"{f}.param.mean_shift", summ["mean_shift"], unit="USD", fmt="+.2f",
                       desc=f"mean P* across refits minus the base on the same paths ({nb})", source=src)
            run.number(f"{f}.param.persistence_median", summ["persistence_median"], fmt=".4f",
                       desc="median persistence across refits", source=src)
            run.number(f"{f}.param.n_used", len(u), fmt=".0f",
                       desc="block-bootstrap refits used (converged, persistence below the cap)",
                       source=src)
            run.number(f"{f}.param.persistence_q05", summ["persistence_q05"], fmt=".4f",
                       desc="5% point of persistence across refits", source=src)
            run.number(f"{f}.param.persistence_q95", summ["persistence_q95"], fmt=".4f",
                       desc="95% point of persistence across refits", source=src)
            win = [x for x in rows if x["fund"] == f and x["run"].startswith("window_")]
            report.append({"Fund": f, "Base P*": f"{s_base['Pstar']:.3f}",
                           **{f"{x['label'].replace('GJR-GARCH-t fitted on ', 'Fit on ')}":
                              f"{x['Pstar']:.3f} ({x['dPstar']:+.3f})" for x in win},
                           "P* across refits 5% to 95%": f"{summ['Pstar_q05']:.2f} to {summ['Pstar_q95']:.2f}",
                           "SD across refits": f"{summ['sd_Pstar']:.3f}",
                           "Verdict flips (centred)": f"{100 * summ['share_flip']:.0f}% of {len(u)}",
                           "Mean shift of refits": f"{summ['mean_shift']:+.2f}"})
            print(f"{f}: base {s_base['Pstar']:.3f}; " + "; ".join(
                f"{x['run']} {x['Pstar']:.3f} ({x['dPstar']:+.3f})" for x in win)
                + f"; refits {summ['Pstar_q05']:.2f}-{summ['Pstar_q95']:.2f}, sd {summ['sd_Pstar']:.3f}, "
                  f"flips {100 * summ['share_flip']:.0f}% of {len(u)}", flush=True)
        run.save_table(pd.DataFrame(rows), "param_sensitivities")
        run.save_table(pd.DataFrame(draws), "param_sensitivities_draws")
        run.save_table(pd.DataFrame(report), "param_sensitivities_report")


if __name__ == "__main__":
    main()
