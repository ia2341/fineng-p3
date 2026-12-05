"""02: lattice value, delta and gamma grids of the knock-out put at constant volatility (T2).

For each fund, solves the American and European knock-out put on the contract calendar
(src/lattice.py) over a grid of daily volatilities, saves the delta and gamma table that
policies read through src.lattice.load_target(fund), and registers the lattice values at a
representative volatility.

Placeholders until other tasks land, both to be replaced and logged in DECISIONS.md:
- distributions: a zero schedule (q_t = 0) until T10 provides q_sched per fund;
- volatility: a representative grid of 0.5% to 3% a day (about 8% to 48% a year), with
  1% a day as the reference value, until T4 fits the return models.

Reads:  config.toml only (contract terms, calendar holidays); no market data
Writes: outputs/cache/02_lattice_grid_<fund>[_quick].npz,
        outputs/tables/02_lattice_grid_values[_quick].csv,
        outputs/runs/02_lattice_grid[_quick]_run.json, outputs/numbers/02_lattice_grid[_quick].csv
Seeds:  none (deterministic)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CONTRACT, FUNDS, PATHS, fund, quick_mode  # noqa: E402
from src.lattice import build_target, cache_path, load_target, solve_lattice  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

NAME = Path(__file__).stem

# Numerical settings (not contract values). Placeholder vol grid until T4, see docstring.
SIGMA_GRID = np.linspace(0.005, 0.03, 6) if quick_mode() else np.linspace(0.005, 0.03, 11)
SIGMA_REF = 0.01
N_I = 150 if quick_mode() else 300
NODES_PER_SD = 6 if quick_mode() else 8


def main() -> None:
    suffix = "_quick" if quick_mode() else ""
    with RunRecord(NAME, "Lattice value and delta grid of the knock-out put, constant vol") as run:
        cal = contract_calendar()
        run.param(sigma_grid=SIGMA_GRID.tolist(), sigma_ref=SIGMA_REF, n_I=N_I,
                  nodes_per_sd=NODES_PER_SD, width_sd=8.0, q_sched="zero (until T10)",
                  N=cal.N, u_N=float(cal.u[-1]))
        run.note("Volatility grid 0.5% to 3% a day is a placeholder until T4 fits the models.")
        run.note("Distribution schedule is zero until T10 provides q_sched per fund.")
        q = np.zeros(cal.N + 1)
        rows = []
        for f in FUNDS:
            terms = fund(f)
            K, B, r = float(terms["K"]), float(terms["B"]), float(terms["r"])
            target = build_target(K, B, r, cal, SIGMA_GRID, q_sched=q, american=True,
                                  base_sigma=SIGMA_REF, n_I=N_I, nodes_per_sd=NODES_PER_SD)
            path = target.save(cache_path(f))
            run.output(path)
            back = load_target(f)  # the saved grid loads back and gives the same deltas
            probe = np.linspace(60.0, B - 0.5, 50)
            assert np.allclose(back.opt_delta(10, probe, None), target.opt_delta(10, probe, None),
                               rtol=1e-5, atol=1e-6)
            I0 = float(CONTRACT["I0"])
            for s in SIGMA_GRID:
                am = solve_lattice(s, K, B, r, cal, q, american=True, nodes_per_sd=NODES_PER_SD)
                eu = solve_lattice(s, K, B, r, cal, q, american=False, nodes_per_sd=NODES_PER_SD)
                eu_nob = solve_lattice(s, K, np.inf, r, cal, q, american=False,
                                       nodes_per_sd=NODES_PER_SD, I0=I0)
                rows.append({
                    "fund": f, "sigma_daily": s, "sigma_annual": s * np.sqrt(252),
                    "K": K, "B": B, "P": float(terms["P"]),
                    "american": float(am.value(0, I0)),
                    "european": float(eu.value(0, I0)),
                    "european_no_barrier": float(eu_nob.value(0, I0)),
                    "american_delta0": float(am.delta(0, I0)),
                    "american_gamma0": float(am.gamma(0, I0)),
                })
        df = pd.DataFrame(rows)
        table = run.save_table(df, f"{NAME}_values{suffix}")
        ref = df[np.isclose(df["sigma_daily"], SIGMA_REF)]
        for _, row in ref.iterrows():
            f = row["fund"]
            run.number(f"{f}.lattice.american_value", row["american"], unit="USD", fmt=".3f",
                       desc=f"American knock-out put value at t=0, constant vol {SIGMA_REF:.1%} a "
                            "day, zero distributions (placeholders until T4 and T10)",
                       source=table)
            run.number(f"{f}.lattice.european_value", row["european"], unit="USD", fmt=".3f",
                       desc=f"European knock-out put value at t=0, constant vol {SIGMA_REF:.1%} "
                            "a day, zero distributions (placeholders until T4 and T10)",
                       source=table)
            run.number(f"{f}.lattice.american_delta0", row["american_delta0"], unit="",
                       fmt=".4f", desc=f"American knock-out put delta dV/dI at t=0, I=I0, "
                                       f"constant vol {SIGMA_REF:.1%} a day", source=table)
        print(ref[["fund", "american", "european", "european_no_barrier", "american_delta0"]]
              .to_string(index=False))
        print(f"cache: {PATHS['cache']}")


if __name__ == "__main__":
    main()
