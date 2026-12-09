# DECISIONS.md

## How to run
Set up Python 3.12 with the pinned `requirements.txt` and run `python run_all.py`, which runs the tests and then scripts 00 to 99 in order. A clean rebuild takes about 60 minutes. `python report/build.py` then builds the report and deck PDFs. Raw data is hash-checked and cut off at 19 Nov 2026, and the seeds are in `config.toml`.

## Which scripts the numbers come from

| Script | What it does | Numbers it registers | Keys |
|---|---|---|---|
| 98_contract_terms | Registers the contract terms from `config.toml` | S0, B and P per fund; K, N, c, r, γ; book premium $12.67 | 15 |
| 00_verify_raw | Hash-checks the raw files | Rows used from each raw file | 7 |
| 01_check_data | Runs the 54 data checks | Check and failure counts, first dates, returns, distributions, outliers, DTB3 rate at the cutoff | 15 |
| 02_lattice_grid | Builds the lattice delta table | Grid settings (volatility range and step, level grid) | 6 |
| 03_fit_returns | Fits GJR-GARCH-t and scores the holdout | GARCH parameters, starting and long-run volatility, half-life; holdout log-likelihood gains against the other models and windows | 74 |
| 04_distributions | Builds the distribution schedule | Projected ex-dates, yields q, backtests of the projection rule | 97 |
| 05_baseline_gbm | Constant-volatility run | Unhedged against daily delta (E[C], SD(W), E[W], L, P*); lattice against MC values | 58 |
| 06_exercise_rule | Fits and freezes the LSMC exercise rule | Option values, basis choice, early-exercise premium, exercise and knock-out shares, gap to the lattice rule | 78 |
| 07_hedge_selection | Tunes and chooses the hedge | Hedged and unhedged E[C], SD(W), E[W], L, P*; hedge parameters; runner-up gaps | 77 |
| 08_backtest | Past-contract test | Mean X; payoff, gains and cost split; realized against model SD; PIT; contract and block counts | 59 |
| 09_book | Book of three | P*_book, copula choice, correlations and covariances, gap by pair, book hedge, 2008 and 2020 stress windows | 91 |
| 10_sensitivities | Reruns with one input changed | Starting volatility ±25%, FHS, European exercise, distributions ×0.5 and ×1.5, gap stress, MC-error cross-checks | 76 |
| 11_lattice_checks | Lattice accuracy checks | Clamp shares, interpolation and grid errors; American and European values at the forecast volatility | 51 |
| 12_cost_risk_sensitivities | c and γ sensitivities | P* at other c and γ (fixed and retuned hedges), break-even c and γ, book γ | 170 |
| 13_backtest_objective | Realized L on past contracts | Realized L hedged and unhedged, with premia removed, against the model | 21 |
| 14_variance_horizon | Multi-day variance forecasts | Persistence, bias and QLIKE at 21, 63 and 126 days, GJR against plain FHS | 57 |
| 15_param_sensitivities | P* under other model fits | 10-year and 2003 windows; spread of P* across parameter refits | 38 |

`99_collect_numbers` registers nothing itself. It merges the files above into `numbers.csv` and `numbers.tex`.

## Decisions
Wonjun Jo confirmed nearly every entry. Ishaan Agrawal confirmed the steps 1, 2 and 5 entries. Status is "kept" unless it says otherwise.

### 2026-12-05 - Language
- Decision: Python 3.12, with versions pinned to the course kit.

### 2026-12-05 - Repository layout and run conventions
- Decision: one command, `run_all.py`, runs numbered scripts that each log a run record. Every reported number goes through a registry, so none is typed by hand.

### 2026-12-05 - Settings file
- Decision: `config.toml`, read with `tomllib`, instead of YAML.

### 2026-12-05 - Raw data snapshot
- Decision: Yahoo daily CSVs (5 Dec) and FRED DTB3 (28 Nov), stored unchanged with SHA-256 hashes.

### 2026-12-05 - Account engine
- Decision: one implementation of the handout's recursion, driven by a cash-growth index, so forward and past contracts share the same code.

### 2026-12-05 - Monte Carlo standard errors
- Decision: delta-method SEs, with paired SEs when two policies run on the same paths.

### 2026-12-05 - Path simulator
- Decision: simulate the gross total return with calendar-time drift, so the drift condition holds exactly on every path. Infeasible draws are redrawn and counted.

### 2026-12-05 - Lattice (T2)
- Decision: a log-I lattice with daily exercise and daily barrier checks gives the American and European value and delta at constant volatility. The barrier sits exactly on a node.

### 2026-12-05 - Distribution files and total return
- Decision: Yahoo's dividend files for VTI and XLK are registered, and GLD has none. The total return is (I_t + δ_t) / I_{t-1} - 1.

### 2026-12-05 - Data checks
- Decision: 54 checks that stop the rebuild on any failure. No data was removed.

### 2026-12-05 - Second source for closes
- Decision: 19 Yahoo closes were matched to the cent against FinancialContent and StockAnalysis.
- Status: kept; a team member may want to spot-check the rows Claude transcribed.

### 2026-12-05 - Historical short rate
- Decision: DTB3 converted from discount basis to continuous compounding, act/365. Blank days carry the last published rate forward.

### 2026-12-05 - GARCH fitting code
- Decision: our own SLSQP maximum-likelihood fit, not the `arch` package.

### 2026-12-05 - Holdout design
- Decision: one-step forecasts on 1,254 days per fund (Nov 2021 to Nov 2026), with the model refitted on each anniversary.

### 2026-12-05 - Estimation window
- Decision: full history for every fund, including XLK's 1999 to 2002, because it beat the shorter windows on the holdout.

### 2026-12-05 - Return model
- Decision: GJR-GARCH(1,1) with t errors is the base model, filtered historical simulation (FHS) is the model-risk alternative, and constant-volatility GBM is the baseline.

### 2026-12-05 - Hedge policy candidates
- Decision: six families: unhedged, daily delta, fixed band, Whalley-Wilmott, Leland, and scaled delta in a band. Every band trades only to its nearest edge.

### 2026-12-05 - Volatility for reading the delta
- Decision: a policy can read the lattice delta at the current σ_t, at a fixed value, or at the GARCH forecast of average volatility.
- Status: kept as an option; T14 makes the choice.

### 2026-12-05 - Holder's exercise rule
- Decision: the base case is a value-maximizing LSMC rule, fitted on separate paths and frozen. European exercise is the sensitivity, and the lattice rule is the constant-volatility check.

### 2026-12-05 - LSMC implementation (T7)
- Decision: implemented in `src/exercise.py`.

### 2026-12-05 - LSMC basis
- Decision: build both `x3` and `x3_sigma`; T13 keeps whichever is worth more out of sample.

### 2026-12-07 - Report and deck
- Decision: LaTeX and Beamer, with every number read through a `\pv` or `\pn` macro.

### 2026-12-07 - Distribution model
- Decision: a proportional yield on projected ex-dates, δ_t = q·I_{t-1}. GLD's yield is zero.

### 2026-12-07 - Projected ex-dates
- Decision: take the last four ex-dates, roll each forward by 52-week steps, and move it to the next trading day if needed.

### 2026-12-07 - Per-event yield
- Decision: q is the mean of the last four cash distributions divided by the latest close, giving VTI 0.280% and XLK 0.130% per event. This changes the AGENTS.md plan.

### 2026-12-07 - Number keys
- Decision: keys are named `<fund>.<group>.<stat>`, and the report templates fix them.

### 2026-12-07 - Constant-volatility run settings (T11)
- Decision: GBM at each fund's GJR-GARCH-t long-run volatility, with normal innovations.

### 2026-12-07 - Constant-volatility run results (T11)
- Decision: all 81 identity checks pass. Daily delta costs more than it removes for VTI.

### 2026-12-07 - Terms from the lecture decks
- Decision: the handout's γ is the lectures' absolute risk aversion Γ. The report says "no-risk-premia model", not "risk-neutral".

### 2026-12-07 - Book may trade all three funds
- Decision: each contract priced alone is hedged in its own fund only; the book of three may trade all three funds.

### 2026-12-07 - Past contracts: life and data
- Decision: each past contract lives the next 251 rows of the price file, with I and distributions taken from Yahoo's Close.

### 2026-12-07 - Past contracts: cash
- Decision: cash earns the DTB3 rate known at the previous close.

### 2026-12-07 - Past trade dates
- Decision: trade dates start once a fund has at least 756 returns of history.
- Status: kept; T15 trades every fifth day.

### 2026-12-07 - Past contracts: volatility
- Decision: parameters are frozen at the trade date, and the variance is filtered through each close.

### 2026-12-07 - Past contracts: standard errors
- Decision: circular block bootstrap with one-year blocks.

### 2026-12-07 - FHS in the simulator
- Decision: FHS is added as a volatility option with the same gross-return form and GARCH recursion.

### 2026-12-07 - FHS residual set
- Decision: the full-history filter residuals, demeaned and rescaled to unit variance exactly.

### 2026-12-07 - FHS variance dynamics
- Decision: resampling residuals independently makes VTI and XLK volatility shocks last much longer than under the fit. Both variants are kept, and the variant with persistence matched to the fit is the headline.

### 2026-12-07 - Book joint model, first proposal
- Decision: a Gaussian copula with t marginals, with a common-date bootstrap as the sensitivity.
- Status: replaced by the t-copula entry below.

### 2026-12-07 - Copula correlation
- Decision: correlation of the normal scores over 5,535 common dates. VTI-XLK is 0.87.

### 2026-12-07 - Joint path simulator
- Decision: reuses the single-fund step and redraws whole cross-fund vectors.

### 2026-12-07 - Lattice volatility grid
- Decision: 36 log-spaced points from 0.35% to 12% a day.

### 2026-12-07 - Lattice level grid
- Decision: 600 log steps from 0.05·K up to B. The lattice spacing itself is unchanged.

### 2026-12-07 - Lattice uses the distribution schedule
- Decision: the table includes T10's ex-dates, and its checks move to a new script 11.

### 2026-12-07 - Lattice reference values
- Decision: script 11 now registers the lattice values at each fund's GARCH forecast of average volatility.

### 2026-12-07 - Wave 2b rerun
- Decision: scripts 02, 04, 05, 09 and 11 were rerun on the merged code in Claude's workspace.
- Status: superseded by the clean rebuild (step 5).

### 2026-12-07 - Exercise basis (T13)
- Decision: `x3_sigma` for every fund. It is worth 0.03 to 0.15 more than `x3` (z-scores 8 to 12).

### 2026-12-07 - LSMC fitting paths
- Decision: raised from 50,000 to 200,000 per fund to shrink the shortfall of the fitted rule.

### 2026-12-07 - LSMC against the exact rule
- Decision: at constant volatility the frozen rule gives up about 0.3% of the value, about 3 SE. The limits section reports this gap.

### 2026-12-07 - GARCH against lattice value gap
- Decision: under GJR-GARCH-t the put is worth 30% (GLD) and 19% (XLK) less than the lattice value. A table explains why.
- Status: kept as a diagnostic.

### 2026-12-07 - Hedge selection protocol (T14)
- Decision: tune on 50,000 training paths, choose the simplest candidate within 2 SE of the best, and report on 200,000 untouched test paths.

### 2026-12-07 - Chosen hedges (T14)
- Decision: VTI uses a scaled delta (k 1.15, band 0.10), GLD a Whalley-Wilmott band (k 1), and XLK a scaled delta (k 1.1, band 0.08). Each reads the delta at the GARCH forecast of average volatility and removes 55% to 67% of the unhedged SD(W).

### 2026-12-07 - E[C] definition
- Decision: the tables show the undiscounted sum of costs (the handout's C), with the discounted sum registered alongside.

### 2026-12-07 - Hedge specification type
- Decision: a `HedgeSpec` type and a loader for the chosen hedge, so later tasks never copy parameters by hand.

### 2026-12-07 - One rebuild in one environment
- Decision: tiny differences in scipy versions move results downstream, so reported numbers must come from one clean, pinned rebuild.
- Status: note, acted on in step 5.

### 2026-12-07 - Sensitivity design (T17)
- Decision: the chosen hedge stays fixed, one input changes at a time, and the rerun uses paired paths with no retuning.

### 2026-12-07 - FHS sensitivity
- Decision: matched FHS moves P* by 0.22 or less, while plain FHS raises VTI's and XLK's P* by 1.2 to 1.3. The exercise rule is refitted on FHS paths.

### 2026-12-07 - Monte Carlo error on L
- Decision: batch means and a bootstrap both match the delta-method SE. With |L|/SE of 92, 88 and 5.9, Monte Carlo error cannot flip any verdict.

### 2026-12-07 - Gap stress
- Decision: a one-day fall of 1.5 times the fund's worst day, forced at close 10, adds 7 to 11.5 to P*.

### 2026-12-08 - c and γ sensitivities (step 2)
- Decision: P* is reported at other values of c and γ, with fixed and retuned hedges, for the advice section only. XLK's verdict turns with either input, and P*_book breaks even at γ = 0.217.

### 2026-12-07 - Book joint model
- Decision: a Student-t copula, which beats the Gaussian on the holdout by 33.7 log-likelihood points (SE 10.5).

### 2026-12-07 - Book base case
- Decision: each fund keeps its own hedge on the joint paths. P*_book is 12.41 against $12.67, 0.99 above the sum of the three priced alone.

### 2026-12-07 - Book hedge across funds
- Decision: the plan's covariance penalty loses by 0.19. The anchored penalty (λ 0.5) lowers P*_book by 0.046.
- Status: kept as advice only.

### 2026-12-07 - Book stress windows
- Decision: mean X_book in 2008 is -20.2 hedged against -32.5 unhedged. In 2020 it is -18.4 against 0.0, because every contract knocked out unexercised.

### 2026-12-08 - 2020 window under other holder rules (step 1)
- Decision: a holder who exercises at the first in-the-money close cuts the hedged 2020 loss to -5.6. European exercise matches the frozen rule.

### 2026-12-07 - Past-contract test design (T15)
- Decision: trade every fifth day with quarterly refits. The test is out of sample except for the hedge design, which is labelled in-sample.

### 2026-12-07 - Past contracts: exercise rule
- Decision: refitted each quarter on 20,000 paths.

### 2026-12-07 - Past contracts: lattice table
- Decision: rebuilt at each refit date.

### 2026-12-07 - Past contracts: predicted distribution
- Decision: 1,000 model paths per contract, used to place each realized X within the model's distribution.

### 2026-12-07 - GLD's early refits
- Decision: GLD's early refits sit on the parameter bounds. The 756-return minimum stays so that 2008 remains in the sample.

### 2026-12-07 - Team decisions on the open items
- Decision: Wonjun Jo accepted matched FHS, the t copula, the per-fund book hedge, GLD's Whalley-Wilmott band, undiscounted E[C] and DTB3.

### 2026-12-08 - Clean rebuild (step 5)
- Decision: all numbers come from one Python 3.12 rebuild on Ishaan Agrawal's Mac. 455 tests pass, and no number moved by more than 0.089 SE.

### 2026-12-08 - Realized L on past contracts (review fix 1)
- Decision: script 13 scores past contracts by realized L. Every premium covered its realized required premium.

### 2026-12-08 - Variance persistence check (review fix 3)
- Decision: multi-day variance forecasts on the holdout reject plain FHS's long-lived shocks for VTI, which supports the matched FHS variant.

### 2026-12-08 - P* under other fits (review fix 4)
- Decision: a 10-year fit puts XLK's P* at the break-even point (6.42 against 6.43). Estimation error turns XLK's verdict in 41% of parameter refits.

### 2026-12-08 - Recommendation framed by model risk (review fixes 2 and 5)
- Decision: the recommendation now leads with the inputs that turn each verdict and quotes an XLK premium of 7.65 to 7.79 for safety. It also names the hedges we did not try.
