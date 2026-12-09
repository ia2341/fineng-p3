"""13: the past-contract test scored by the handout's objective, hedged against unhedged.

Script 08 reports realized X, its spread and where it falls in the model's predicted
distribution. This step answers the question the verdicts rest on: on past contracts, did
the premium cover the realized analogue of the required premium, and did the hedge lower the
objective against no hedge? For each fund, over 08's contracts in trade-date order:

- realized L, hedged:   L = -mean(W) + (gamma/2) Var(W), with W = X + P (L = P*_real - P);
- realized L, unhedged: the same for X_unhedged, the same contracts without the hedge;
- realized L, hedged, without the realized premia: the hedged L plus the mean discounted
  hedging gain. Under the no-risk-premia model those gains average zero; in history a short
  hedge paid the funds' return over cash. Removing their realized mean (and keeping their
  spread) shows what the hedge did that the model expects it to do;
- the differences hedged minus unhedged, with and without the premia;
- the model's own L, predicted at each trade date: the mean over contracts of
  -(model mean X + P) + (gamma/2) model SD(W)^2, from 08's predicted distribution.

Standard errors: circular block bootstrap with 08's block length (one contract life), every
statistic on the same resampled contracts, so differences are paired. With about 18 to 24
blocks per fund the SEs are rough; quote the block count beside them.

Reads:  outputs/tables/backtest_contracts.csv and backtest_summary.csv (script 08)
Writes: outputs/tables/backtest_objective.csv, backtest_objective_report.csv,
        outputs/runs/13_backtest_objective_run.json, outputs/numbers/13_backtest_objective.csv
Seeds:  rng("backtest", fund, extra=[backtest_objective] boot_extra)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import backtest as BT  # noqa: E402
from src.config import CFG, FUNDS, PATHS, fund, quick_mode, rng  # noqa: E402
from src.runlog import RunRecord  # noqa: E402

NAME = Path(__file__).stem
SUFFIX = "_quick" if quick_mode() else ""
SC = CFG["backtest_objective"]
STATS = ["L_hedged", "L_unhedged", "L_hedged_ex_premia", "dL", "dL_ex_premia",
         "L_model", "L_hedged_minus_model", "mean_gains"]


def objective_stats(a: np.ndarray, P: float, gamma: float) -> np.ndarray:
    """Columns of a: X, X_unhedged, gains_disc, model_mean_X, model_sd_W."""
    X, Xu, g, mX, mS = (a[:, i] for i in range(5))
    L_h = -X.mean() - P + gamma / 2 * X.var(ddof=1)
    L_u = -Xu.mean() - P + gamma / 2 * Xu.var(ddof=1)
    gbar = g.mean()
    L_hx = L_h + gbar
    L_m = float(np.mean(-(mX + P) + gamma / 2 * mS ** 2))
    return np.array([L_h, L_u, L_hx, L_h - L_u, L_hx - L_u, L_m, L_h - L_m, gbar])


def main() -> None:
    with RunRecord(NAME, "past-contract test scored by the objective L, hedged and unhedged") as run:
        contracts = pd.read_csv(PATHS["tables"] / f"backtest_contracts{SUFFIX}.csv")
        summary = pd.read_csv(PATHS["tables"] / f"backtest_summary{SUFFIX}.csv")
        n_boot = int(SC["n_boot_quick"] if quick_mode() else SC["n_boot"])
        extra = int(SC["boot_extra"])
        run.param(n_boot=n_boot, boot_extra=extra,
                  definition="L = -mean(X + P) + (gamma/2) Var(X); ex premia adds the mean "
                             "discounted hedging gain back to the hedged L")
        rows, report = [], []
        for f in FUNDS:
            terms = fund(f)
            P, gamma = float(terms["P"]), float(terms["gamma"])
            c = contracts[contracts["fund"] == f].sort_values("trade_date")
            s = summary[(summary["fund"] == f) & (summary["policy"] != "unhedged")].iloc[0]
            block_len = int(s["block_len"])
            a = c[["X", "X_unhedged", "gains_disc", "model_mean_X", "model_sd_W"]].to_numpy(float)
            b = BT.block_bootstrap(a, block_len=block_len, n_boot=n_boot,
                                   rng=rng("backtest", f, extra=extra),
                                   stat=lambda x: objective_stats(x, P, gamma))
            run.seed_used("backtest", fund=f, n=n_boot)
            est = dict(zip(STATS, b.estimate))
            se = dict(zip(STATS, b.se))
            n_blocks = len(c) / block_len
            row = {"fund": f, "n_contracts": len(c), "first_trade_date": c["trade_date"].iloc[0],
                   "last_trade_date": c["trade_date"].iloc[-1], "block_len": block_len,
                   "n_blocks": n_blocks, "n_boot": n_boot, "P": P, "gamma": gamma}
            for k in STATS:
                row[k], row[f"se_{k}"] = float(est[k]), float(se[k])
            rows.append(row)
            src = f"outputs/tables/backtest_objective{SUFFIX}.csv"
            note = f"block bootstrap, {n_blocks:.1f} one-life blocks"

            def num(key, k, desc):
                run.number(f"{f}.backtest.{key}", est[k], se=se[k], unit="USD", fmt=".2f",
                           desc=f"{desc} ({note})", source=src)

            num("L_real", "L_hedged", "realized L = -mean(W) + (gamma/2) Var(W) on past contracts, "
                "chosen hedge, realized premia included")
            num("L_real_unhedged", "L_unhedged", "realized L on the same past contracts, no hedge")
            num("L_real_ex_premia", "L_hedged_ex_premia", "realized L, chosen hedge, with the mean "
                "discounted hedging gain (the realized premia) removed")
            num("dL_real", "dL", "realized L, hedged minus unhedged (negative: the hedge helped)")
            num("dL_real_ex_premia", "dL_ex_premia", "realized L hedged without the realized "
                "premia, minus unhedged")
            num("L_model_avg", "L_model", "the model's L predicted at each past trade date, averaged")
            num("L_real_minus_model", "L_hedged_minus_model", "realized L minus the model's "
                "average predicted L, hedged")
            report.append({"Fund": f,
                           "Realized L hedged": f"{est['L_hedged']:.2f} ({se['L_hedged']:.2f})",
                           "Realized L unhedged": f"{est['L_unhedged']:.2f} ({se['L_unhedged']:.2f})",
                           "Hedged minus unhedged": f"{est['dL']:+.2f} ({se['dL']:.2f})",
                           "Hedged without premia": f"{est['L_hedged_ex_premia']:.2f} "
                                                    f"({se['L_hedged_ex_premia']:.2f})",
                           "Without premia minus unhedged": f"{est['dL_ex_premia']:+.2f} "
                                                            f"({se['dL_ex_premia']:.2f})",
                           "Model L at trade dates": f"{est['L_model']:.2f}"})
        run.save_table(pd.DataFrame(rows), "backtest_objective")
        run.save_table(pd.DataFrame(report), "backtest_objective_report")


if __name__ == "__main__":
    main()
