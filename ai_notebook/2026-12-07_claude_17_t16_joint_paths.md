# 2026-12-07, Claude (Opus 5.5), session 17: T16 first stage, joint paths for the book of three

- Tool and model: Claude Opus 5.5, an agent started from Ishaan Agrawal's Claude session, which is running three tasks in parallel worktrees. This one worked on branch `t16-joint-paths`, created from `main` at 91243c0. Full transcript in that session's history.
- Python: 3.13.18 with numpy 2.5.3, scipy 1.18.1, pandas 3.0.5 (the container's interpreter, as for T10 and T11; `requirements.txt` pins 3.12 versions).
- Prompt (summary): task A6, the first stage of T16. Write `src/book.py` with a joint innovation model fitted to the three funds' GJR-GARCH-t standardized residuals on common dates through 19 Nov 2026: a Gaussian copula with each fund's t marginal and a common-date residual bootstrap. Measure whether the Gaussian copula understates joint left-tail moves, compare the full common history with the last five years, propose the base and the sensitivity, and write `simulate_book_paths` with the single-fund step of `src/simulate.py` and whole-vector redraws. Extend `[book]` in `config.toml`; write the joint-model stage of `scripts/09_book.py` and `tests/test_book.py`; run the unhedged book on 50,000 joint paths under both models as exploration for T16. Do not edit files owned by other tasks; report problems instead.
- Sources read: AGENTS.md, TASKS.md (T4, T5, T10, T16), the DECISIONS.md entries on the return model, the path simulator and the book; `src/interfaces.py`, `config.py`, `runlog.py`, `simulate.py`, `models.py`, `data.py`, `distributions.py`, `exercise.py`, `engine.py`, `backtest.py` (block bootstrap); `scripts/_template.py`, `03_fit_returns.py`, `05_baseline_gbm.py`; `tests/test_simulate.py`.

## Output (branch `t16-joint-paths`)

- `src/book.py`: `joint_residuals`, `copula_corr` (normal scores, Spearman, Kendall, Pearson), `check_corr`, `coexceedance`, `gauss_copula_coexceedance`, `gauss_copula_loglik`, `t_copula_loglik`, `normal_to_std_t` (tabulated) and its exact version, `fit_joint_model` (kinds `gauss_copula_t`, `common_date_bootstrap`, `empirical_copula_t`), `draw_innovations`, `simulate_book_paths`, `forward_inputs`, `book_paths`.
- `tests/test_book.py`: 34 tests, about 11 s.
- `scripts/09_book.py`, joint-model stage only, ending in a marked place for T16's hedge stage. About 25 s at full size. Outputs committed: `outputs/tables/book_joint_model.csv`, `book_joint_sim_check.csv`, `book_corr_by_year.csv`, `outputs/numbers/09_book.csv` (18 numbers), `outputs/runs/09_book_run.json`.
- `config.toml` `[book]`: joint model, estimator, window, recent years, tail levels, bootstrap settings, window-test years, t-copula grid, check path counts and tolerance.
- Three DECISIONS.md entries dated 2026-12-07, all proposed.

## How each output was checked

- Units: residual variances 1.003, 0.991, 1.001 over each fit window, so the decimal returns and decimal parameters match (the fit itself runs in percent inside `src.models`). `joint_residuals` raises if a variance leaves (0.8, 1.25).
- Cutoff: `load_fund` drops the 10 rows after 19 Nov 2026 in each price file; `joint_residuals` asserts the last common date and every `fit_end`; a test checks that the raw file has later rows and none reach the residuals.
- The tabulated t quantile against `scipy.special.stdtrit`: relative error at most 1.3e-9 (nu 2.5) and 7e-11 or less for the fitted nu; tested.
- Tests on joint paths: drift per fund at every close, a KS test of the copula innovations against t(nu), the simulated correlation against the target, the law of each fund's joint paths against `src.simulate` single-fund paths, whole rows under the bootstrap (also after forced bad draws), reproducibility, positive definiteness for every estimator and window, input checks. Five deliberate mutations of `src/book.py` were each caught (DECISIONS.md, joint path simulator entry).
- The script's 45 simulation checks all pass at 20,000 paths per model; a second full run reproduced every table and number exactly (only the run record's time changed).
- A suspicious z of -2.5 for the simulated VTI-XLK correlation in the script's check was followed up: four independent draws of 1,000,000 copula vectors gave z between -1.1 and 0.4, so it was chance.
- Full suite: 325 passed, 1 skipped (`python3 -m pytest -q`, about 60 s). `python3 run_all.py --quick --no-tests` finished in 66 s. As T11 found, the quick run rewrites tracked outputs of `01_check_data` and `03_fit_returns` with last-digit differences; they were restored with `git checkout`, and every `*_quick` file was deleted.

## Results worth passing on

- 5,535 common dates, 19 Nov 2004 to 19 Nov 2026. Copula correlations (normal scores, block-bootstrap SE): VTI-GLD 0.090 (0.029), VTI-XLK 0.873 (0.006), GLD-XLK 0.053 (0.027). Last five years: 0.210 (0.058), 0.876 (0.014), 0.147 (0.050).
- Co-exceedance against the Gaussian copula: VTI-XLK both below 1% on 36 days against 27.1 (z 2.5); the GLD pairs show excess in all four tail corners at 5% (ratios 1.5 to 2.1). A t copula with nu = 7 gains 191 log-likelihood points.
- Window test (fit to 19 Nov 2021, score the next five years): full history beats the last 10 and 5 years (t -5.0 and -4.9).
- Exploratory unhedged book, European exercise, 50,000 paths, `rng("book")`. Code, run from the repository root with the repository on `PYTHONPATH` (one kind per process to keep memory near 1 GB):

  ```python
  joint = BK.fit_joint_model(kind, window=window)          # window None or "recent"
  P, info = BK.book_paths(50000, rng("book"), joint)
  for f in FUNDS:
      t = fund(f); end = EuropeanRule().end(P[f], t["B"], t["K"])
      W[f] = run_account(P[f], np.zeros_like(P[f].I), end, t["P"], t["K"], t["c"]).W
  # gap = gamma * sum_{i<j} Cov(W_i, W_j); SE from the influence values (W_i - mean)(W_j - mean) - Cov
  ```

  ```
  | Joint model | P*_book | Sum of P*_i | Gap (SE) | VTI-XLK term | corr(W_VTI, W_XLK) |
  |---|---|---|---|---|---|
  | Gaussian copula, full history | 39.19 | 29.17 | 10.01 (0.27) | 9.60 (0.26) | 0.63 |
  | Gaussian copula, last 5 years | 39.98 | 29.16 | 10.81 (0.29) | 9.69 (0.26) | 0.63 |
  | Empirical copula, t marginals | 39.41 | 28.84 | 10.56 (0.28) | 9.94 (0.26) | 0.67 |
  | Common-date bootstrap | 59.64 | 41.66 | 17.98 (0.44) | 17.12 (0.41) | 0.66 |
  ```

  Before any hedge the book costs about 10 more than the three contracts priced alone, almost all from VTI against XLK. The dependence model moves this by about 0.5; the bootstrap's marginals by about 7.
- The bootstrap's marginals: the GJR filters were fit with a symmetric t, but the residuals are skewed, so alpha + asym E[z^2 1{z<0}] + beta is 0.9957 (VTI), 0.9956 (GLD) and 1.0001 (XLK) under the empirical residuals, against 0.9821, 0.9966 and 0.9941 under the t. This applies to any filtered historical simulation with these filters, including the single-fund version being added to `src/simulate.py` in parallel.

## Errors found and corrected during the session

- A first draft of `coexceedance` carried a leftover expression multiplied by zero; replaced by a matrix product before any test ran.
- The first draft of `scripts/09_book.py` had a placeholder with invalid syntax and an undefined type name; rewritten before the first run.
- The co-exceedance ratio divided by an expected count of zero for VTI-XLK in opposite tails (a runtime warning); it is now NaN there.
- The module docstring first said the tabulated quantile was ten times faster and that the empirical copula's rows reach |z| of about 4.5; measured, it is about five times faster and the rows reach 5.1 to 6.3. Corrected.

## Problems found in other modules (reported, not fixed)

- None that break anything. The finding above about the GJR filter's persistence under the empirical residuals belongs to the return model (T4) and to the filtered-historical-simulation alternative.

## Decisions touched

- New, proposed: the joint innovation model (Gaussian copula with t marginals as base, common-date bootstrap as sensitivity, empirical copula as a diagnostic); the copula correlation (normal scores, full common history, last five years as sensitivity); the joint path simulator (single-fund step, whole-vector redraws, tabulated t quantile).
- Read, not changed: the return model, the path simulator, and "The book of three may trade all three funds".

## Left for the team and for T16

- Confirm or overrule the base joint model and the correlation window.
- Decide whether a t copula should replace the Gaussian copula as base or join the sensitivities, given the 191-point likelihood gain.
- Decide what filtered historical simulation should mean for VTI and XLK, given the persistence above.
