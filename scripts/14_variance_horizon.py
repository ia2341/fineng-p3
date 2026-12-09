"""14: which variance persistence do the data support? Multi-day variance forecasts on the holdout.

The return model's holdout (03) scored one-step-ahead forecasts, which cannot tell apart two
models that agree on tomorrow's variance and differ in how long a shock lasts. That is the
difference between the two filtered-historical-simulation variants of T17:

- GJR-GARCH-t, and the matched FHS variant built to share its expected variance path:
  E_t[sigma^2_{t+k+1}] = omega + p E_t[sigma^2_{t+k}], with p = alpha + beta + asym * 0.5
  (half of a symmetric shock is negative);
- the plain FHS variant, the same fitted recursion driven by the fit window's standardized
  residuals: p = alpha + beta + asym * kappa, kappa = mean(z^2 1{z < 0}) of those residuals
  (demeaned and rescaled to variance 1, as the simulator draws them).

For each fund and each holdout refit of 03 (full-history GJR-GARCH-t on the anniversary of the
trade date, frozen until the next), at every close t of the holdout block whose next h closes
fall on or before 19 Nov 2026, each model forecasts the sum of the next h daily variances
from the filtered sigma^2_{t+1}. The realized value is the sum of squared demeaned returns
over the same h days. Loss: QLIKE, RV/F - log(RV/F) - 1, which ranks variance forecasts
consistently with a noisy proxy (Patton, 2011, Journal of Econometrics 160(1)). The difference
plain minus GJR-t is averaged over origins with a Newey-West SE (lags h + nw_lags_extra, since
windows overlap); positive means the GJR-t path forecast better. Bias: the mean of
realized/forecast - 1 over origins, with a Newey-West SE; zero for an unbiased forecast.

Reads:  data/raw prices and dividends to 19 Nov 2026 (src.data.load_fund); 03's holdout refits
        (outputs/tables/return_model_refits.csv, model gjr_t, window full)
Writes: outputs/tables/variance_horizon.csv, variance_horizon_report.csv,
        outputs/runs/14_variance_horizon_run.json, outputs/numbers/14_variance_horizon.csv
Seeds:  none
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import data as D  # noqa: E402
from src import models as M  # noqa: E402
from src.config import CFG, FUNDS, PATHS, quick_mode  # noqa: E402
from src.interfaces import GarchParams  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.simulate import fhs_vol  # noqa: E402

NAME = Path(__file__).stem
SUFFIX = "_quick" if quick_mode() else ""
SC = CFG["variance_horizon"]
CUTOFF = pd.Timestamp(CFG["data"]["cutoff"])


def params_of(row) -> GarchParams:
    return GarchParams(omega=float(row["omega"]), alpha=float(row["alpha"]), asym=float(row["asym"]),
                       beta=float(row["beta"]), nu=float(row["nu"]), sigma1=float(row["sigma1"]),
                       fit_start=str(row["fit_start"]), fit_end=str(row["fit_end"]),
                       mu_fit=float(row["mu"]))


def kappa_of(p: GarchParams, fit_r: np.ndarray) -> float:
    """mean(z^2 1{z<0}) of the fit window's standardized residuals, demeaned and rescaled."""
    z = M.standardized_residuals(p, fit_r)
    z = (z - z.mean()) / z.std()
    return float(np.mean(z ** 2 * (z < 0)))


def horizon_forecast(s2_next: np.ndarray, omega: float, pers: float, h: int) -> np.ndarray:
    """Sum over k = 1..h of E_t[sigma^2_{t+k}], from sigma^2_{t+1} = s2_next."""
    out = np.zeros_like(s2_next)
    v = s2_next.copy()
    for _ in range(h):
        out += v
        v = omega + pers * v
    return out


def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    x = rv / f
    return x - np.log(x) - 1.0


def main() -> None:
    with RunRecord(NAME, "multi-day variance forecasts on the holdout: GJR-t path against plain FHS") as run:
        horizons = [int(h) for h in SC["horizons"]]
        extra_lags = int(SC["nw_lags_extra"])
        run.param(horizons=horizons, nw_lags_extra=extra_lags, loss="QLIKE",
                  holdout_start=CFG["returns"]["holdout_start"])
        refits = pd.read_csv(PATHS["tables"] / "return_model_refits.csv")
        refits = refits[(refits["model"] == "gjr_t") & (refits["window"] == "full")]
        rows, report, per_refit = [], [], []
        for f in FUNDS:
            df = D.load_fund(f, record=run)
            r = df.set_index(pd.to_datetime(df["date"]))["total_ret"].dropna()
            assert r.index.max() <= CUTOFF
            rf = refits[refits["fund"] == f].sort_values("refit")
            losses = {h: {"gjr": [], "plain": [], "rv": [], "f_gjr": [], "f_plain": []} for h in horizons}
            for _, row in rf.iterrows():
                p = params_of(row)
                t0, t1 = pd.Timestamp(row["refit_date"]), pd.Timestamp(row["block_end"])
                fit_r = r[r.index <= t0].to_numpy(float)
                assert len(fit_r) == int(row["n"]), f"{f} refit {row['refit']}: fit window mismatch"
                kap = kappa_of(p, fit_r)
                p_gjr = p.alpha + p.beta + 0.5 * p.asym
                p_plain = p.alpha + p.beta + kap * p.asym
                per_refit.append({"fund": f, "refit": int(row["refit"]), "refit_date": str(t0.date()),
                                  "kappa": kap, "persistence_gjr_t": p_gjr,
                                  "persistence_plain_fhs": p_plain})
                allr = r[r.index <= CUTOFF].to_numpy(float)
                dates = r[r.index <= CUTOFF].index
                s, _ = M.filter_variance(p, allr)            # s[i]: SD of return i given earlier ones
                e2 = (allr - p.mu_fit) ** 2
                # origin i: close of day i (in the block); forecasts for days i+1 .. i+h
                in_block = np.flatnonzero((dates > t0) & (dates <= t1)) - 1
                in_block = in_block[in_block >= 0]
                for h in horizons:
                    o = in_block[in_block + h < len(allr)]
                    if o.size == 0:
                        continue
                    s2_next = s[o + 1] ** 2
                    f_g = horizon_forecast(s2_next, p.omega, p_gjr, h)
                    f_p = horizon_forecast(s2_next, p.omega, p_plain, h)
                    cs = np.concatenate([[0.0], np.cumsum(e2)])
                    rv = cs[o + 1 + h] - cs[o + 1]
                    L = losses[h]
                    L["gjr"].append(qlike(rv, f_g)); L["plain"].append(qlike(rv, f_p))
                    L["rv"].append(rv); L["f_gjr"].append(f_g); L["f_plain"].append(f_p)
            for h in horizons:
                L = {k: np.concatenate(v) for k, v in losses[h].items()}
                d = L["plain"] - L["gjr"]
                se = M.newey_west_se(d, lags=h + extra_lags)
                row = {"fund": f, "horizon": h, "n_origins": len(d),
                       "qlike_gjr_t": float(L["gjr"].mean()), "qlike_plain_fhs": float(L["plain"].mean()),
                       "diff_plain_minus_gjr": float(d.mean()), "se_diff": float(se),
                       "t_diff": float(d.mean() / se) if se > 0 else float("nan"),
                       "mean_rv_over_forecast_gjr_t": float(L["rv"].mean() / L["f_gjr"].mean()),
                       "mean_rv_over_forecast_plain_fhs": float(L["rv"].mean() / L["f_plain"].mean())}
                for lab, fc in (("gjr_t", L["f_gjr"]), ("plain_fhs", L["f_plain"])):
                    u = L["rv"] / fc - 1.0
                    row[f"bias_{lab}"] = float(u.mean())
                    row[f"se_bias_{lab}"] = float(M.newey_west_se(u, lags=h + extra_lags))
                rows.append(row)
                key = f"{f}.varh.h{h}"
                src = f"outputs/tables/variance_horizon{SUFFIX}.csv"
                run.number(f"{key}.dqlike", row["diff_plain_minus_gjr"], se=se, fmt=".3f",
                           desc=f"mean QLIKE of plain FHS minus GJR-GARCH-t, {h}-day variance "
                                f"forecasts on the 2021-26 holdout (positive: GJR-t better)", source=src)
                run.number(f"{key}.t", row["t_diff"], fmt=".1f",
                           desc=f"Newey-West t-statistic of that difference, {h} days", source=src)
                for lab, short in (("gjr_t", "gjr"), ("plain_fhs", "plain")):
                    run.number(f"{key}.bias_{short}", row[f"bias_{lab}"], se=row[f"se_bias_{lab}"],
                               fmt=".2f", desc=f"mean of realized/forecast - 1, {h}-day variance, "
                                               f"{lab}, Newey-West SE (0: unbiased)", source=src)
                run.number(f"{key}.ratio_gjr", row["mean_rv_over_forecast_gjr_t"], fmt=".2f",
                           desc=f"mean realized over mean forecast {h}-day variance, GJR-t", source=src)
                run.number(f"{key}.ratio_plain", row["mean_rv_over_forecast_plain_fhs"], fmt=".2f",
                           desc=f"mean realized over mean forecast {h}-day variance, plain FHS", source=src)
                report.append({"Fund": f, "Horizon (days)": h, "Origins": len(d),
                               "QLIKE plain FHS minus GJR-t": f"{d.mean():+.3f} ({se:.3f})",
                               "t": f"{row['t_diff']:.1f}",
                               "Bias GJR-t": f"{row['bias_gjr_t']:+.2f} ({row['se_bias_gjr_t']:.2f})",
                               "Bias plain FHS": f"{row['bias_plain_fhs']:+.2f} ({row['se_bias_plain_fhs']:.2f})"})
            fv = fhs_vol(f, match_persistence=False)
            run.number(f"{f}.varh.persistence_plain", float(fv.persistence), fmt=".4f",
                       desc="persistence of the forward fit (to 19 Nov 2026) driven by the empirical "
                            "residuals, the plain FHS variant (src.simulate.fhs_vol)",
                       source="src/simulate.py, fhs_vol(match_persistence=False)")
        run.save_table(pd.DataFrame(rows), "variance_horizon")
        run.save_table(pd.DataFrame(report), "variance_horizon_report")
        run.save_table(pd.DataFrame(per_refit), "variance_horizon_refits")


if __name__ == "__main__":
    main()
