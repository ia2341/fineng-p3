"""98: register the contract terms, so the report and deck read them from a file like every
other number (AGENTS.md, hard rules).

Reads:  config.toml only (the handout's terms, copied there and checked by tests/test_config.py)
Writes: outputs/numbers/98_contract_terms.csv, outputs/runs/98_contract_terms_run.json
Seeds:  none
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG, CONTRACT, FUNDS, fund  # noqa: E402
from src.runlog import RunRecord  # noqa: E402

NAME = Path(__file__).stem
SRC = "config.toml"


def main() -> None:
    with RunRecord(NAME, "Contract terms from the handout, for the report and deck") as run:
        run.number("contract.K", CONTRACT["K"], fmt=".0f", unit="USD", desc="Strike, all funds", source=SRC)
        run.number("contract.r_pct", 100 * CONTRACT["r"], fmt=".2f", unit="percent",
                   desc="Continuously compounded cash rate per year", source=SRC)
        run.number("contract.c_bp", 1e4 * CONTRACT["c"], fmt=".0f", unit="bp",
                   desc="Trading cost on the value traded", source=SRC)
        run.number("contract.gamma", CONTRACT["gamma"], fmt=".1f", unit="per USD",
                   desc="Risk aversion in L = -E[W] + (gamma/2) Var(W)", source=SRC)
        run.number("contract.N", CONTRACT["N"], fmt=".0f", unit="trading days",
                   desc="Closes after the trade date", source=SRC)
        for f in FUNDS:
            t = fund(f)
            run.number(f"{f}.S0", t["S0"], fmt=".2f", unit="USD", desc=f"{f} close on 19 Nov 2026", source=SRC)
            run.number(f"{f}.B", t["B"], fmt=".0f", unit="USD", desc=f"{f} knock-out level", source=SRC)
            run.number(f"{f}.P", t["P"], fmt=".2f", unit="USD", desc=f"{f} premium received", source=SRC)
        run.number("book.premium", CFG["book"]["premium"], fmt=".2f", unit="USD",
                   desc="Premium received for the three contracts", source=SRC)


if __name__ == "__main__":
    main()
