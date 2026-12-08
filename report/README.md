# Report and deck

`report/main.tex` (the report) and `slides/deck.tex` (title slide plus six) are LaTeX and Beamer templates. Every number in them is a macro that reads `report/numbers.tex`, which `scripts/99_collect_numbers.py` writes from `outputs/numbers.csv`. Nothing is typed by hand.

## Build

```bash
python run_all.py              # scripts write outputs/numbers.csv and report/numbers.tex
python report/build.py         # draft: report/report.pdf and slides/deck.pdf
python report/build.py --final # submission: refuses any missing number, figure, table or \todo
```

The PDFs need a TeX distribution with `latexmk` (MacTeX on a Mac). Without one, `python report/build.py --no-latex` still writes the generated files. `report/generated/missing_keys.txt` lists every number key the templates use that no script has registered yet.

## Macros (`report/macros.tex`)

| Macro | Prints |
|---|---|
| `\pv{key}` | value and standard error, e.g. 3.41 (0.02) |
| `\pn{key}` | value only, in math mode so negatives get a proper minus |
| `\pnum{key}`, `\pse{key}` | raw value, raw standard error |
| `\todo{text}` | orange "To write" text in drafts; an error in final mode |
| `\outfig{width}{file.png}{what}` | `outputs/figures/file.png`, or a framed placeholder |
| `\outtable{name}{what}` | `outputs/tables/name.csv` as a booktabs table, or a placeholder |

A missing key prints as red `??key??` in the report and `??` on slides.

`\outtable` prints the CSV as it is, so a script that writes `*_report.csv` rounds its numbers and gives its columns printable headers.

## Number keys the templates expect

Register each with `run.number(key, value, se=..., fmt=..., unit=...)` in the script named. `F` is each of `VTI`, `GLD` and `XLK`. Pass the standard error wherever the table shows one (`\pv`).

| Keys | Script (task) | Meaning |
|---|---|---|
| `F.hedged.{E_C, SD_W, E_W, L, Pstar}` | `07_hedge_selection` (T14) | Headline statistics of the chosen hedge on the test paths, from `src.engine.summarize`; with SE |
| `F.hedged.{Pstar_payoff, Pstar_costs, Pstar_risk}` | `07_hedge_selection` (T14) | The P* split: expected discounted payout, discounted costs, (gamma/2) Var(W) |
| `F.hedged.E_gains_disc` | `07_hedge_selection` (T14) | Mean discounted hedging gains (should be zero within error); with SE |
| `F.unhedged.{E_C, SD_W, E_W, L}` | `07_hedge_selection` (T14) | The same statistics for H = 0, under the same exercise rule; with SE |
| `F.select.dL_runner_up` | `07_hedge_selection` (T14) | L of the runner-up minus L of the chosen hedge, paired SE (`src.engine.compare`) |
| `F.exercise.{value_european, value_lsmc, value_lattice}` | `06_exercise_rule` (T13) | Option value under each rule; SE for the two Monte Carlo values |
| `F.exercise.{early_premium, dvalue_sigma_basis, dvalue_lattice_rule, cv_gap, cv_gap_pct, pct_*, european_*}` and others | `06_exercise_rule` (T13, registered) | For the exercise and limits text: early-exercise premium, value of watching volatility, the gap to the exact rule at constant volatility, how the options end, the model-gap values; full list in `TASKS.md`, T13 |
| `F.backtest.{n_contracts, mean_X, sd_X, model_sd_W, mean_payoff, mean_gains, mean_costs}` | `08_backtest` (T15) | Past-contract test, out of sample; block-bootstrap SE on `mean_X` |
| `F.sens.{Pstar_vol_up, Pstar_vol_down, Pstar_fhs, Pstar_european, Pstar_dist_half, Pstar_dist_up}` | `10_sensitivities` (T17) | P* when one input changes (GLD has no distribution rows) |
| `book.{Pstar, L, SD_W, sum_Pstar}`, `book.cov.{VTI_GLD, VTI_XLK, GLD_XLK}` | `09_book` (T16) | Book of three; `cov.*` are the gamma Cov(W_i, W_j) terms |
| `book.stress.{2008,2020}.{mean_X, worst_X, worst_pct}` | `09_book` (T16) | Stress windows, chosen hedges, frozen LSMC holder (registered); `worst_pct` against the base case's model distribution |
| `book.stress.{2008,2020}.{mean_X, worst_X}_{first_itm, european}`, `book.stress.{2008,2020}.{mean_X, worst_X}_unhedged_{base, first_itm, european}`, `book.stress.{2008,2020}.exercised_share_{base, first_itm, european}` | `09_book` (step 1, 8 Dec) | The stress windows under three holder rules (frozen LSMC, first in-the-money close, European): hedged and unhedged mean and worst X_book, and the percent of contracts exercised; no SE (overlapping contracts). DECISIONS.md, 2026-12-08 |
| `contract.*`, `F.{S0, B, P}`, `book.premium` | `98_contract_terms` (T8) | Contract terms from `config.toml` (registered) |
| `F.garch.*`, `F.holdout.*`, `data.*` | `01_check_data`, `03_fit_returns` (T3, T4) | Data and return model (registered) |
| `F.holdout.{ll_gain_vs_M, t_vs_M}` for M in `const_normal`, `const_t`, `garch_t`, `gjr_normal`, `fhs_gjr_t`, `10y` (and `from2003` for XLK) | `03_fit_returns` (8 Dec) | Holdout (22 Nov 2021 to 19 Nov 2026) log-likelihood gain of GJR-GARCH-t on full history over each alternative model on full history, or over GJR-GARCH-t on a shorter window, and its Newey-West t-statistic (5 lags); positive means GJR-GARCH-t on full history scored higher. `ll_gain_vs_const_normal` prints with no decimals, the rest with one. No SE key: the t-statistic carries it |

### Trading cost and risk aversion, for the advice section (step 2)

Written by `scripts/12_cost_risk_sensitivities.py` (DECISIONS.md, 2026-12-08). The handout fixes c and gamma, so quote these only as sensitivities in the advice text. `S` is each of `c_vlow`, `c_low`, `c_high`, `gamma_low`, `gamma_high`; the other input stays at the handout's value.

| Keys | Meaning |
|---|---|
| `sens.{c_vlow, c_low, c_high, gamma_low, gamma_high}` | The changed input's value (c 0.001, 0.0025, 0.01; gamma 0.1, 0.4) |
| `F.sens.{Pstar_S, L_S}`, `F.sens.dPstar_S` | 07's hedge held fixed: P* and L under S, and P* minus `F.hedged.Pstar` (paired SE) |
| `F.sens.{Pstar_S_retuned, L_S_retuned}`, `F.sens.dPstar_S_retuned` | The hedge retuned in its family under S: P* and L, and P* retuned minus P* fixed (paired SE) |
| `F.sens.{k_S_retuned, w_S_retuned}` | Retuned parameters (`w` only for scaled delta; a Whalley-Wilmott `k` multiplies the band at S's c and gamma) |
| `F.sens.{E_C_c_*, E_C_S_retuned, SD_W_S_retuned}` | E[C] of the fixed hedge under each c; E[C] and SD(W) of the retuned hedge |
| `F.sens.{gamma_breakeven, c_breakeven}` | 07's hedge held fixed: the gamma, and the c, at which P* equals P (the other input at base); with SE |
| `book.sens.{Pstar_gamma_low, Pstar_gamma_high}`, `book.sens.dPstar_gamma_*` | P*_book with each fund's own hedge at gamma 0.1 and 0.4, from 09's base W_book (no c rows) |
| `book.sens.gamma_breakeven` | The gamma at which P*_book equals 12.67; with SE |

Tables: `outputs/tables/cost_risk_sensitivities.csv` (full precision), `cost_risk_F_report.csv` (rounded, for `\outtable`), `cost_risk_breakeven.csv`, `cost_risk_book.csv`, `cost_risk_checks.csv`. Figure: `outputs/figures/cost_risk_sensitivities.png` (P* against c and against gamma per fund, fixed and retuned, 2-SE bars, line at P).

## Figures and tables the templates expect

| File | Script (task) | Shows |
|---|---|---|
| `outputs/figures/exercise_boundary.png` | T13 | Exercise boundary of the frozen rule in (t, I), per fund |
| `outputs/figures/hedge_frontier.png` | T14 | E[C] against SD(W) for every candidate hedge, per fund |
| `outputs/tables/hedge_candidates_F_report.csv` | T14 | Candidate hedges on the test paths, rounded for print |
| `outputs/figures/backtest_X.png` | T15 | Realized X of past contracts by trade date, with the model's band |
| `outputs/tables/book_stress_report.csv` | T16 | The book in stressed historical windows |
| `outputs/figures/returns_condvol.png` | T4 | Fitted conditional volatility (exists) |
| `outputs/tables/return_model_holdout_report.csv` | T4 (8 Dec) | Holdout gains of GJR-GARCH-t over each alternative model and window, "gain (t)" per fund |

## Writing

Follow `tropes.md` (in the Claude project) and AGENTS.md, "Writing style". Two course conventions to keep (AGENTS.md, "Course conventions"):

- The handout's gamma is an absolute risk aversion, the lectures' Gamma.
- Call the expectation "the no-risk-premia model", not "risk-neutral".
