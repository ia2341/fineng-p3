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
- Tested: Alternatives were log returns (undefined, since the t has no moment generating function) and clipping the level at a floor (biases the mean). `tests/test_simulate.py` checks the drift, and the base runs redrew 5 (VTI), 0 (GLD) and 71 (XLK) of about 50 million draws per fund (`outputs/runs/10_sensitivities_run.json`).
- Status: kept.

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
- Tested: Alternatives were a 10-year window and, for XLK, history from 2003. On the holdout log-likelihood (`scripts/03_fit_returns.py`, `outputs/tables/return_model_holdout.csv`) full history won every time (t = -4.5 VTI, -1.7 GLD, -4.3 XLK for 10 years; -3.3 for XLK from 2003).
- Status: kept.

### 2026-12-05 - Return model
- Decision: GJR-GARCH(1,1) with t errors is the base model, filtered historical simulation (FHS) is the model-risk alternative, and constant-volatility GBM is the baseline.
- Tested: Constant volatility, symmetric GARCH-t, GJR with normal errors and FHS were scored on the 2021 to 2026 holdout (`scripts/03_fit_returns.py`, `outputs/tables/return_model_holdout.csv`). GJR-GARCH-t beat the parametric alternatives on log-likelihood and tied FHS, but its 1% VaR was breached too often for XLK (1.91%), so FHS stays as the model-risk alternative.
- Status: kept.

### 2026-12-05 - Hedge policy candidates
- Decision: six families: unhedged, daily delta, fixed band, Whalley-Wilmott, Leland, and scaled delta in a band. Every band trades only to its nearest edge.
- Tested: Dropped before testing: rebalancing on a fixed calendar (ignores where the position is) and a neural-network policy trained on L (a stretch goal, never built). `tests/test_policies.py` (26 tests) checks every policy against hand calculations.
- Status: kept.

### 2026-12-05 - Volatility for reading the delta
- Decision: a policy can read the lattice delta at the current σ_t, at a fixed value, or at the GARCH forecast of average volatility.
- Tested: The alternative was the current σ_t alone, which over-hedges early when volatility starts high (XLK 2.97% a day against a 2.46% forecast average). `scripts/07_hedge_selection.py` tried both in every family, and the forecast average won for all three funds (`outputs/tables/hedge_candidates.csv`).
- Status: kept; T14 chose the forecast average for every fund.

### 2026-12-05 - Holder's exercise rule
- Decision: the base case is a value-maximizing LSMC rule, fitted on separate paths and frozen. European exercise is the sensitivity, and the lattice rule is the constant-volatility check.
- Tested: Alternatives were European exercise (understates a sophisticated holder) and the lattice rule (exact only at constant volatility, worth less on GARCH paths). Both are reported as comparisons (`scripts/06_exercise_rule.py`, `outputs/tables/exercise_values.csv`).
- Status: kept.

### 2026-12-05 - LSMC basis
- Decision: build both `x3` and `x3_sigma`; keep whichever is worth more out of sample.

### 2026-12-07 - Report and deck
- Decision: LaTeX and Beamer, with every number read through a `\pv` or `\pn` macro.

### 2026-12-07 - Distribution model
- Decision: a proportional yield on projected ex-dates, δ_t = q·I_{t-1}. GLD's yield is zero.

### 2026-12-07 - Projected ex-dates
- Decision: take the last four ex-dates, roll each forward by 52-week steps, and move it to the next trading day if needed.

### 2026-12-07 - Per-event yield
- Decision: q is the mean of the last four cash distributions divided by the latest close, giving VTI 0.280% and XLK 0.130% per event. This changes the AGENTS.md plan.
- Tested: Alternatives were the mean of the events' yields (the AGENTS.md plan), the latest yield, a seasonal rule and a fixed cash amount. In a back-check on past events (`scripts/04_distributions.py`) this rule had the lowest or near-lowest mean absolute error (0.057% VTI, 0.064% XLK per event), so it replaced the plan's rule.
- Status: replaced the AGENTS.md rule; kept.

### 2026-12-07 - Number keys
- Decision: keys are named `<fund>.<group>.<stat>`, and the report templates fix them.

### 2026-12-07 - Constant-volatility run settings 
- Decision: GBM at each fund's GJR-GARCH-t long-run volatility, with normal innovations.

### 2026-12-07 - Constant-volatility run results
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
- Tested: Alternatives were plain FHS alone, matching persistence through α or β (α is 0 for VTI, and β would shorten every shock) and a volatility-binned bootstrap (an extra tuning choice). `tests/test_simulate.py::test_fhs_persistence_is_the_mean_variance_update` checks the matched persistence.
- Status: kept, both variants.

### 2026-12-07 - Book joint model, first proposal
- Decision: a Gaussian copula with t marginals, with a common-date bootstrap as the sensitivity.
- Tested: Dead end. The Gaussian copula produced too few joint VTI-XLK tail days against the data (`scripts/09_book.py`, `outputs/tables/book_joint_sim_check.csv`). A dynamic correlation model (DCC) was not attempted.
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
- Status: superseded by the clean rebuild.

### 2026-12-07 - Exercise basis
- Decision: `x3_sigma` for every fund. It is worth 0.03 to 0.15 more than `x3` (z-scores 8 to 12).
- Tested: The lecture's level-only `x3` basis was dropped after `scripts/06_exercise_rule.py` valued both bases on the same selection paths (`outputs/tables/exercise_values.csv`).
- Status: kept.

### 2026-12-07 - LSMC fitting paths
- Decision: raised from 50,000 to 200,000 per fund to shrink the shortfall of the fitted rule.
- Tested: Fits on 25,000 to 200,000 paths were compared (`scripts/06_exercise_rule.py`, `outputs/tables/exercise_fit_size.csv`). 200,000 beat 50,000 by up to 0.026 (XLK), and an exploratory 400,000-path fit added nothing measurable, so it was not adopted.
- Status: kept.

### 2026-12-07 - LSMC against the exact rule
- Decision: at constant volatility the frozen rule gives up about 0.3% of the value, about 3 SE. The limits section reports this gap.

### 2026-12-07 - GARCH against lattice value gap
- Decision: under GJR-GARCH-t the put is worth 30% (GLD) and 19% (XLK) less than the lattice value. A table explains why.
- Status: kept as a diagnostic.

### 2026-12-07 - Hedge selection protocol
- Decision: tune on 50,000 training paths, choose the simplest candidate within 2 SE of the best, and report on 200,000 untouched test paths.
- Tested: Choosing on the test paths was rejected because it biases the reported L. `scripts/07_hedge_selection.py` runs 90 checks, all of which pass (`outputs/tables/hedge_checks.csv`).
- Status: kept.

### 2026-12-07 - Chosen hedges
- Decision: VTI uses a scaled delta (k 1.15, band 0.10), GLD a Whalley-Wilmott band (k 1), and XLK a scaled delta (k 1.1, band 0.08). Each reads the delta at the GARCH forecast of average volatility and removes 55% to 67% of the unhedged SD(W).
- Tested: Daily delta, Leland and the runners-up lost on paired L (`scripts/07_hedge_selection.py`, `outputs/tables/hedge_candidates.csv`). For GLD a scaled delta came 0.009 ahead on the test paths, which is reported but not acted on.
- Status: kept.

### 2026-12-07 - Hedge specification type
- Decision: a `HedgeSpec` type and a loader for the chosen hedge, so later tasks never copy parameters by hand.

### 2026-12-07 - One rebuild in one environment
- Decision: tiny differences in scipy versions move results downstream, so reported numbers must come from one clean, pinned rebuild.
- Status: note, acted on in step 5.

### 2026-12-07 - Sensitivity design
- Decision: the chosen hedge stays fixed, one input changes at a time, and the rerun uses paired paths with no retuning.

### 2026-12-07 - FHS sensitivity
- Decision: matched FHS moves P* by 0.22 or less, while plain FHS raises VTI's and XLK's P* by 1.2 to 1.3. The exercise rule is refitted on FHS paths.

### 2026-12-07 - Monte Carlo error on L
- Decision: batch means and a bootstrap both match the delta-method SE. With |L|/SE of 92, 88 and 5.9, Monte Carlo error cannot flip any verdict.

### 2026-12-07 - Gap stress
- Decision: a one-day fall of 1.5 times the fund's worst day, forced at close 10, adds 7 to 11.5 to P*.

### 2026-12-08 - c and γ sensitivities
- Decision: P* is reported at other values of c and γ, with fixed and retuned hedges, for the advice section only. XLK's verdict turns with either input, and P*_book breaks even at γ = 0.217.

### 2026-12-07 - Book joint model
- Decision: a Student-t copula, which beats the Gaussian on the holdout by 33.7 log-likelihood points (SE 10.5).
- Tested: The Gaussian copula and a common-date bootstrap were the alternatives, kept as comparison rows. On the 2021 to 2026 holdout (`scripts/09_book.py`, `outputs/tables/book_copula_choice.csv`) the t copula also matched the joint 1% tail days better (32.0 against 27.1, data 36).
- Status: kept; replaced the Gaussian copula.

### 2026-12-07 - Book base case
- Decision: each fund keeps its own hedge on the joint paths. P*_book is 12.41 against $12.67, 0.99 above the sum of the three priced alone.

### 2026-12-07 - Book hedge across funds
- Decision: the plan's covariance penalty loses by 0.19. The anchored penalty (λ 0.5) lowers P*_book by 0.046.
- Tested: Dead end. The plan's single covariance penalty lost to the per-fund hedges at every setting (best +0.189 in L_book, SE 0.009; `scripts/09_book.py`, `outputs/tables/book_results.csv`).
- Status: kept as advice only.

### 2026-12-07 - Book stress windows
- Decision: mean X_book in 2008 is -20.2 hedged against -32.5 unhedged. In 2020 it is -18.4 against 0.0, because every contract knocked out unexercised.

### 2026-12-08 - 2020 window under other holder rules
- Decision: a holder who exercises at the first in-the-money close cuts the hedged 2020 loss to -5.6. European exercise matches the frozen rule.

### 2026-12-07 - Past-contract test design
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

### 2026-12-08 - Clean rebuild
- Decision: all numbers come from one Python 3.12 rebuild on Ishaan Agrawal's Mac. 455 tests pass, and no number moved by more than 0.089 SE.

### 2026-12-08 - Realized L on past contracts
- Decision: script 13 scores past contracts by realized L. Every premium covered its realized required premium.

### 2026-12-08 - Variance persistence check
- Decision: multi-day variance forecasts on the holdout reject plain FHS's long-lived shocks for VTI, which supports the matched FHS variant.
- Tested: The one-step holdout cannot separate the two variance paths, and a skewed-t refit was not done for time. `scripts/14_variance_horizon.py` (`outputs/tables/variance_horizon.csv`) found plain FHS over-forecasts VTI's 126-day variance (bias -0.40, SE 0.09) while GJR-GARCH-t is unbiased; XLK falls between.
- Status: kept.

### 2026-12-08 - P* under other fits
- Decision: a 10-year fit puts XLK's P* at the break-even point (6.42 against 6.43). Estimation error turns XLK's verdict in 41% of parameter refits.
- Tested: Dead ends: moving β by ±2 SE pushed every fund's persistence past one, and the uncentred bootstrap overstated XLK's flip share (74% against 41%). Both were dropped for centred block-bootstrap refits (`scripts/15_param_sensitivities.py`, `outputs/tables/param_sensitivities.csv`).
- Status: kept.

### 2026-12-08 - Recommendation framed by model risk
- Decision: the recommendation now leads with the inputs that turn each verdict and quotes an XLK premium of 7.65 to 7.79 for safety. It also names the hedges we did not try.
