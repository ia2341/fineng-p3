# Raw data sources

Files in this folder are kept exactly as downloaded. `src/data_io.py` checks each file's SHA-256 against `config.toml` before reading it, and drops every row dated after the close of Thu 19 Nov 2026. Cleaning happens in code.

| File | Source | Retrieved | Rows in file | Dates in file | SHA-256 |
|---|---|---|---|---|---|
| `VTI.csv` | Yahoo Finance, VTI historical data, daily CSV, https://finance.yahoo.com/quote/VTI/history/ | 5 Dec 2026 | 6,406 | 2001-06-15 to 2026-12-04 | `9b55d558cc43f0fe54cbcd4458623e8a44877cd39ecb1047caa8272f7c501a8d` |
| `GLD.csv` | Yahoo Finance, GLD historical data, daily CSV, https://finance.yahoo.com/quote/GLD/history/ | 5 Dec 2026 | 5,546 | 2004-11-18 to 2026-12-04 | `abb5aec208e5a95e5f4f945ae3f5f1787ff998fd69bb96bf47ff300996ee1758` |
| `XLK.csv` | Yahoo Finance, XLK historical data, daily CSV, https://finance.yahoo.com/quote/XLK/history/ | 5 Dec 2026 | 7,031 | 1998-12-22 to 2026-12-04 | `31ac3e2d65a933940a4cc4668a3a721fd6c61dfe1c1669af975a1e5327931a8b` |
| `DTB3.csv` | FRED (Federal Reserve Bank of St. Louis), DTB3, 3-month Treasury bill secondary market rate, discount basis, percent, https://fred.stlouisfed.org/series/DTB3 | 28 Nov 2026 | 19,018 | 1954-01-04 to 2026-11-25 | `f0e3e7f0a737f0383e38a749d9ea40a8824e9a5d54fdca373b3990e4562abe6b` |
| `VTI dividends.csv` | Yahoo Finance, VTI historical data, "Dividends only", CSV download, https://finance.yahoo.com/quote/VTI/history/ | 5 Dec 2026 | 102 | 2001-06-25 to 2026-09-28 | `8accbd67b65c5101219d5c4d97a2c1ac642f6cafcec6b260be80a1ee031dd070` |
| `XLK dividends.csv` | Yahoo Finance, XLK historical data, "Dividends only", CSV download, https://finance.yahoo.com/quote/XLK/history/ | 5 Dec 2026 | 85 | 1999-12-17 to 2026-09-21 | `a7d9df860534cea08b2725bad6b1834af150f4865b3bba990cee35b527fd5a68` |
| `second_source_closes.csv` | Closes transcribed row by row from FinancialContent historical quotes (https://www.financialcontent.com/quote/NY:VTI/historical, and the GLD and XLK pages) and StockAnalysis price history (https://stockanalysis.com/etf/vti/history/, and the GLD and XLK pages); URL in each row | 5 Dec 2026 | 19 | 2025-10-10 to 2026-11-19 | `2438cfa949ae81d2ae9481feb4b179db6808029249c69f68a90b086cee6d02ff` |

Wonjun Jo downloaded every file in this folder except `second_source_closes.csv` (confirmed 7 Dec 2026). Retrieval dates of the price files are the file timestamps on Ishaan Agrawal's computer. The two dividend files were committed on 5 Dec 2026 (commit 94709aa). `second_source_closes.csv` was not downloaded: Claude read the six pages through a web-fetch tool on 5 Dec 2026 and typed the 19 closes in, with each row's URL (see DECISIONS.md, "Second source for the closing price").

## Columns

- Yahoo files: `Date, Open, High, Low, Close, Adj Close, Volume`. The contract uses `Close` (split-adjusted, not adjusted for distributions). `Adj Close` also strips distributions, so the code must not use it while crediting δ_t.
- Dividend files: `Date, Dividends`, the cash distribution per share on its ex-date, on the same split-adjusted basis as `Close`. GLD pays none and has no file.
- `second_source_closes.csv`: `fund, date, close, split_factor, source, url, note`. Divide `close` by `split_factor` to put it on Yahoo's split-adjusted basis (2 for XLK closes before 5 Dec 2025, as FinancialContent prints them as traded).
- `DTB3.csv`: `observation_date, DTB3`. 802 rows are blank, on days the bond market was closed (for example 2026-11-11, Veterans Day). The rate is on a discount basis and must be converted before use as a continuously compounded rate.

## Known gaps

- None for T3. The second-source closes cover Sep 2025 to Nov 2026 only.

## Checked so far

- The `Close` on 2026-11-19 equals the handout's S_0 for all three funds (352.41, 335.18, 160.69). Test: `tests/test_data_io.py::test_close_on_trade_date_matches_handout_S0`.
- `Close` and `Adj Close` are equal on every GLD row, consistent with GLD paying no distributions.
- Everything in `outputs/tables/data_checks.csv` (written by `scripts/01_check_data.py`): calendar, duplicates, outliers, splits, dividends against Adj Close, ex-date price drops, the second source, DTB3.
