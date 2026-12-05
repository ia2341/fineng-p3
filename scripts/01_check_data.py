"""01: data checks and cleaned series for VTI, GLD, XLK and the short rate (T3).

Reads:  data/raw/VTI.csv, GLD.csv, XLK.csv (Yahoo prices), "VTI dividends.csv",
        "XLK dividends.csv" (Yahoo distributions), DTB3.csv (FRED), second_source_closes.csv;
        every file cut at the close of 19 Nov 2026
Writes: outputs/tables/data_checks.csv      one row per check: result pass / fail / note
        outputs/tables/data_dividends.csv   each ex-date: file amount, amount implied by Adj Close
        outputs/tables/data_outliers.csv    flagged daily returns (kept in the data)
        outputs/tables/data_second_source.csv
        outputs/tables/data_calendar_gaps.csv  missing trading days or rows on closures (empty if none)
        data/processed/<FUND>_daily.csv      date, close, div, total_ret (not tracked; rebuilt here)
        data/processed/short_rate_cc.csv     DTB3 as a continuously compounded rate
        outputs/runs/01_check_data_run.json, outputs/numbers/01_check_data.csv
Fails (after writing the tables) if any check's result is "fail".
Seeds:  none
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import data as D  # noqa: E402
from src.config import CUTOFF, FUNDS, PATHS  # noqa: E402
from src.data_io import load_raw_csv  # noqa: E402
from src.runlog import RunRecord  # noqa: E402

NAME = Path(__file__).stem
TABLE = "outputs/tables/data_checks.csv"


def main() -> None:
    with RunRecord(NAME, "Data checks and cleaned series (T3)") as run:
        prices = {f: D.load_prices(f, record=run) for f in FUNDS}
        divs = {f: D.load_dividends(f, record=run) for f in FUNDS}

        checks: list[D.Check] = []
        gaps, outliers, dividends = [], [], []
        for f in FUNDS:
            px, dv = prices[f], divs[f]
            checks += D.check_rows(px, f)
            c, g = D.check_calendar(px, f)
            checks += c
            gaps.append(g)
            c, o = D.check_outliers(px, f)
            checks += c
            outliers.append(o)
            checks += D.check_split(px, f) + D.check_split_dividends(dv, f)
            c, t = D.check_dividends(px, dv, f)
            checks += c
            dividends.append(t)
            checks += D.check_exdate_drop(px, dv, f)
        checks += D.check_cross_fund_dates(prices)
        c, ss = D.check_second_source(prices, load_raw_csv("second_source_closes", record=run))
        checks += c
        checks += D.check_dtb3(load_raw_csv("DTB3", record=run), prices)
        checks += D.check_cutoff(prices)

        table = pd.DataFrame([c.row() for c in checks])
        run.save_table(table, "data_checks")
        run.save_table(pd.concat([d for d in dividends if len(d)], ignore_index=True), "data_dividends")
        run.save_table(pd.concat(outliers, ignore_index=True), "data_outliers")
        run.save_table(ss, "data_second_source")
        gap_tab = pd.concat([g for g in gaps if len(g)], ignore_index=True) if any(len(g) for g in gaps) \
            else pd.DataFrame(columns=["fund", "date", "issue"])
        run.save_table(gap_tab, "data_calendar_gaps")

        # cleaned series for convenience; every module can rebuild them with src.data
        for f in FUNDS:
            out = D.load_fund(f)
            path = PATHS["processed"] / f"{f}_daily.csv"
            out.to_csv(path, index=False, date_format="%Y-%m-%d")
            run.output(path)
        rate = D.short_rate_cc()
        path = PATHS["processed"] / "short_rate_cc.csv"
        rate.rename_axis("date").to_csv(path, date_format="%Y-%m-%d")
        run.output(path)

        run.param(cutoff=CUTOFF, outlier_abs_ret=D.OUTLIER_ABS_RET, outlier_z=D.OUTLIER_Z,
                  outlier_window=D.OUTLIER_WINDOW, dtb3_days=D.DTB3_DAYS,
                  special_closures={str(k): v for k, v in D.SPECIAL_CLOSURES.items()})

        n_fail = int((table["result"] == "fail").sum())
        run.number("data.checks.n", len(table), fmt=".0f", unit="checks",
                   desc="Data checks run on the raw files", source=TABLE)
        run.number("data.checks.n_fail", n_fail, fmt=".0f", unit="checks",
                   desc="Data checks that failed", source=TABLE)
        for f in FUNDS:
            fund_daily = D.load_fund(f)
            run.number(f"data.{f}.first_date_year", fund_daily["date"].iloc[0].year, fmt=".0f",
                       unit="year", desc=f"First year of {f}'s price history", source=TABLE)
            run.number(f"data.{f}.n_returns", int(fund_daily["total_ret"].notna().sum()), fmt=".0f",
                       unit="days", desc=f"Daily total returns for {f} through {CUTOFF}", source=TABLE)
            run.number(f"data.{f}.n_distributions", len(divs[f]), fmt=".0f", unit="ex-dates",
                       desc=f"Distributions paid by {f} through {CUTOFF}",
                       source="outputs/tables/data_dividends.csv")
            run.number(f"data.{f}.n_outliers", len(outliers[FUNDS.index(f)]), fmt=".0f", unit="days",
                       desc=f"Flagged (and kept) outlier returns for {f}",
                       source="outputs/tables/data_outliers.csv")
        r_last = float(rate.iloc[-1])
        run.number("data.DTB3.r_cc_at_cutoff", 100 * r_last, fmt=".2f", unit="percent",
                   desc=f"DTB3 at {rate.index[-1].date()} as a continuously compounded rate",
                   source=TABLE)

        with pd.option_context("display.width", 200, "display.max_colwidth", 70):
            print(table[["check", "fund", "result", "value"]].to_string(index=False))
        if n_fail:
            failed = table.loc[table["result"] == "fail", ["check", "fund"]].to_records(index=False)
            raise RuntimeError(f"{n_fail} data checks failed: {list(failed)}; see {TABLE}")


if __name__ == "__main__":
    main()
