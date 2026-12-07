"""02: lattice value, delta and gamma table of the knock-out put at constant volatility (T2).

For each fund, solves the American knock-out put on the contract calendar (src/lattice.py) at
every daily volatility of the configured grid, with the fund's distribution schedule from T10
(src.distributions.q_schedule; all zeros for GLD), and saves the value, delta and gamma table
that every hedge policy reads through src.lattice.load_target(fund). Also tabulates the
American, European and no-barrier European values at t = 0 for each grid volatility.

The grid comes from config.toml [lattice] (src.lattice.table_settings): log-spaced daily
volatilities from sigma_min to sigma_max, n_I points in log I from I_lo = I_lo_frac * K to B.
This script reads no fitted model, so a clean rebuild can run it before 03 and 04 (the
distribution schedule needs only data/raw). The evidence for the grid's ends and spacing,
which needs the GJR-GARCH-t fits, is in scripts/11_lattice_checks.py, which also registers the
lattice values at each fund's forecast average volatility (DECISIONS.md, 2026-12-07).

Reads:  config.toml; data/raw price and dividend files through src.distributions (cut at
        19 Nov 2026)
Writes: outputs/cache/02_lattice_grid_<fund>[_quick].npz,
        outputs/tables/02_lattice_grid_values[_quick].csv,
        outputs/tables/02_lattice_grid_build[_quick].csv,
        outputs/runs/02_lattice_grid[_quick]_run.json, outputs/numbers/02_lattice_grid[_quick].csv
Seeds:  none (deterministic)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CONTRACT, FUNDS, PATHS, fund  # noqa: E402
from src.data import load_fund  # noqa: E402
from src.distributions import q_schedule  # noqa: E402
from src.lattice import (build_target, cache_path, load_target, solve_lattice,  # noqa: E402
                         table_settings)
from src.runlog import RunRecord  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

NAME = Path(__file__).stem
SET = table_settings()
SUFFIX = "_quick" if SET["quick"] else ""
T_VALUES = f"{NAME}_values{SUFFIX}"
T_BUILD = f"{NAME}_build{SUFFIX}"


def main() -> None:
    with RunRecord(NAME, "Lattice value, delta and gamma table of the knock-out put") as run:
        cal = contract_calendar()
        I0 = float(CONTRACT["I0"])
        sig = SET["sigmas"]
        nps, wsd, n_I = int(SET["nodes_per_sd"]), float(SET["width_sd"]), int(SET["n_I"])
        run.param(sigma_grid=sig.tolist(), sigma_min=float(sig[0]), sigma_max=float(sig[-1]),
                  n_sigma=len(sig), spacing=SET["spacing"], base_sigma=float(SET["base_sigma"]),
                  n_I=n_I, I_lo_frac=float(SET["I_lo_frac"]), nodes_per_sd=nps, width_sd=wsd,
                  N=cal.N, u_N=float(cal.u[-1]))
        run.note("Distribution schedule: src.distributions.q_schedule(fund, contract_calendar()), "
                 "as of 19 Nov 2026 (T10); all zeros for GLD.")
        rows, build = [], []
        for f in FUNDS:
            terms = fund(f)
            K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
            load_fund(f, record=run)          # logs the raw files q_schedule reads
            q = q_schedule(f, cal)
            ex = np.flatnonzero(q)
            run.param(**{f"q_sched_{f}": {"closes": ex.tolist(), "q": q[ex].tolist()}})

            t0 = time.time()
            target = build_target(K, B, r, cal, sig, q_sched=q, american=True,
                                  base_sigma=float(SET["base_sigma"]), n_I=n_I,
                                  I_lo=float(SET["I_lo_frac"]) * K, nodes_per_sd=nps,
                                  width_sd=wsd)
            target.meta.update({"fund": f, "q_closes": ex.tolist(), "spacing": SET["spacing"]})
            seconds = time.time() - t0
            path = target.save(cache_path(f))
            run.output(path)
            back = load_target(f)  # the saved table loads back and gives the same deltas
            probe = np.linspace(60.0, B - 0.5, 50)
            for s in (sig[0], sig[len(sig) // 2], sig[-1], None):
                sv = None if s is None else np.full(probe.shape, s)
                assert np.allclose(back.opt_delta(10, probe, sv), target.opt_delta(10, probe, sv),
                                   rtol=1e-5, atol=1e-6)
            build.append({"fund": f, "n_sigma": len(sig), "sigma_min": float(sig[0]),
                          "sigma_max": float(sig[-1]), "spacing": SET["spacing"], "n_I": n_I,
                          "I_lo": float(SET["I_lo_frac"]) * K, "B": B, "nodes_per_sd": nps,
                          "width_sd": wsd, "n_ex_dates": int(ex.size), "q_sum": float(q.sum()),
                          "build_seconds": round(seconds, 2),
                          "cache_mb": round(path.stat().st_size / 2 ** 20, 1)})

            for s in sig:
                am = solve_lattice(s, K, B, r, cal, q, american=True, nodes_per_sd=nps,
                                   width_sd=wsd)
                eu = solve_lattice(s, K, B, r, cal, q, american=False, nodes_per_sd=nps,
                                   width_sd=wsd)
                eu_nob = solve_lattice(s, K, np.inf, r, cal, q, american=False, nodes_per_sd=nps,
                                       width_sd=wsd, I0=I0)
                rows.append({
                    "fund": f, "sigma_daily": s, "sigma_annual": s * np.sqrt(252),
                    "K": K, "B": B, "P": float(terms["P"]), "q_sum": float(q.sum()),
                    "american": float(am.value(0, I0)),
                    "european": float(eu.value(0, I0)),
                    "european_no_barrier": float(eu_nob.value(0, I0)),
                    "american_table": float(target.value(0, I0, s)),
                    "american_delta0": float(am.delta(0, I0)),
                    "american_gamma0": float(am.gamma(0, I0)),
                })
        values = run.save_table(pd.DataFrame(rows), T_VALUES)
        bt = pd.DataFrame(build)
        btab = run.save_table(bt, T_BUILD)
        run.param(build_seconds=bt.set_index("fund")["build_seconds"].to_dict(),
                  cache_mb=bt.set_index("fund")["cache_mb"].to_dict())

        # the grid itself, for the report's method text; the values at each fund's forecast
        # average volatility are registered by scripts/11_lattice_checks.py
        ann = np.sqrt(252)
        run.number("lattice.sigma_min_ann", 100 * sig[0] * ann, unit="percent", fmt=".1f",
                   desc="Lowest volatility in the lattice delta table, annualized", source=btab)
        run.number("lattice.sigma_max_ann", 100 * sig[-1] * ann, unit="percent", fmt=".0f",
                   desc="Highest volatility in the lattice delta table, annualized", source=btab)
        run.number("lattice.n_sigma", len(sig), unit="volatilities", fmt=".0f",
                   desc="Volatilities in the lattice delta table", source=btab)
        if SET["spacing"] == "log":
            run.number("lattice.sigma_step_pct", 100 * (sig[1] / sig[0] - 1), unit="percent",
                       fmt=".1f", desc="Ratio step between neighbouring volatilities in the "
                                       "lattice delta table, minus one", source=btab)
        run.number("lattice.n_I", n_I, unit="points", fmt=".0f",
                   desc="Points in log I in the lattice delta table, from I_lo to B", source=btab)
        run.number("lattice.I_lo", float(SET["I_lo_frac"]) * float(CONTRACT["K"]), unit="USD",
                   fmt=".2f", desc="Lowest level in the lattice delta table; below it the table "
                                   "uses the deep in-the-money limit", source=btab)
        print(bt.to_string(index=False))
        print(pd.DataFrame(rows).groupby("fund")[["american", "european"]]
              .agg(["min", "max"]).to_string())
        print(f"tables: {values}, {btab}; cache: {PATHS['cache']}")


if __name__ == "__main__":
    main()
