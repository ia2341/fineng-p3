# Raw data sources

Files in this folder are kept exactly as downloaded. `src/data_io.py` checks each file's SHA-256 against `config.toml` before reading it, and drops every row dated after the close of Thu 19 Nov 2026. Cleaning happens in code.

| File | Source | Retrieved | Rows in file | Dates in file | SHA-256 |
|---|---|---|---|---|---|
| `VTI.csv` | Yahoo Finance, VTI historical data, daily CSV, https://finance.yahoo.com/quote/VTI/history/ | 5 Dec 2026 | 6,406 | 2001-06-15 to 2026-12-04 | `9b55d558cc43f0fe54cbcd4458623e8a44877cd39ecb1047caa8272f7c501a8d` |
| `GLD.csv` | Yahoo Finance, GLD historical data, daily CSV, https://finance.yahoo.com/quote/GLD/history/ | 5 Dec 2026 | 5,546 | 2004-11-18 to 2026-12-04 | `abb5aec208e5a95e5f4f945ae3f5f1787ff998fd69bb96bf47ff300996ee1758` |
| `XLK.csv` | Yahoo Finance, XLK historical data, daily CSV, https://finance.yahoo.com/quote/XLK/history/ | 5 Dec 2026 | 7,031 | 1998-12-22 to 2026-12-04 | `31ac3e2d65a933940a4cc4668a3a721fd6c61dfe1c1669af975a1e5327931a8b` |
| `DTB3.csv` | FRED (Federal Reserve Bank of St. Louis), DTB3, 3-month Treasury bill secondary market rate, discount basis, percent, https://fred.stlouisfed.org/series/DTB3 | 28 Nov 2026 | 19,018 | 1954-01-04 to 2026-11-25 | `f0e3e7f0a737f0383e38a749d9ea40a8824e9a5d54fdca373b3990e4562abe6b` |

Retrieval dates are the file timestamps on Ishaan Agrawal's computer. Who downloaded each file: to confirm.

## Columns

- Yahoo files: `Date, Open, High, Low, Close, Adj Close, Volume`. The contract uses `Close` (split-adjusted, not adjusted for distributions). `Adj Close` also strips distributions, so the code must not use it while crediting δ_t.
- `DTB3.csv`: `observation_date, DTB3`. 802 rows are blank, on days the bond market was closed (for example 2026-11-11, Veterans Day). The rate is on a discount basis and must be converted before use as a continuously compounded rate.

## Known gaps

- The Yahoo price files hold no distributions. Step 3 needs one file per fund with the cash distribution per share by ex-date, on the same split-adjusted basis as `Close` (Yahoo's historical data page with the "Dividends only" filter gives this). Add each to `config.toml` under `[data.raw.<FUND>_dividends]` with its hash.

## Checked so far

- The `Close` on 2026-11-19 equals the handout's S_0 for all three funds (352.41, 335.18, 160.69). Test: `tests/test_data_io.py::test_close_on_trade_date_matches_handout_S0`.
- `Close` and `Adj Close` are equal on every GLD row, consistent with GLD paying no distributions.
