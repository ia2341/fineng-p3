# TASKS.md

Task board for parallel work, 5 to 9 Dec 2026. Claim a task by putting your name in its Owner cell, committing this file on its own, and pushing before you start, so two people never take the same task. Pick from wave 1 in priority order. When you finish, mark it done here in the same pull request as the code. From wave 3 on, the team splits the work among themselves and does not record owners here (Ishaan Agrawal, 7 Dec 2026).

## Path to submission (read this first)

Written 8 Dec 2026, 00:00, by Claude for Wonjun Jo, at the end of his session. Do these in order. Each step says who does it, how long it takes and when it is done. Put your name next to a step when you take it, commit TASKS.md on its own and push, so two people never take the same step.

### Where things stand

Updated Tue 8 Dec 2026, evening, after pull request #35.

- Steps 1 to 5 are done and merged on `main` (pull requests #21 to #32). Every `\todo` in the report and the deck is filled except the two `run report/build.py` notes, which the build fills, and `report/generated/missing_keys.txt` is empty.
- The reported numbers come from step 5's clean rebuild in the pinned Python 3.12 environment on Ishaan Agrawal's Mac. 455 tests pass and every script check passes. Against the earlier Python 3.13 numbers, no key moved by more than 0.089 SE.
- Headline results, unchanged by the rebuild:
  - VTI: P* 2.47 against P 3.20; premium enough.
  - GLD: P* 2.45 against 3.04; premium enough.
  - XLK: P* 6.51 against 6.43; short by 0.08, 5.9 SE.
  - Book: P*_book 12.41 against $12.67; enough.
- Every DECISIONS.md entry is confirmed by a named team member. Ishaan Agrawal confirmed the last three (steps 1, 2 and 5) on 8 Dec.
- Step 6 is done: the final PDFs are on `main` (pull request #35).
- Review fixes, 8 Dec evening (branch `review-fixes`): Wonjun Jo asked Claude to grade the draft against the handout's rubric and to fix what it found. New scripts 13 to 15 and text changes in the report and deck; the PDFs are rebuilt with `--final` on that branch. Four new DECISIONS.md entries (dated 2026-12-08, "review fix") are proposed and need a team member to confirm them in step 7.
- What remains: step 7 (review, now including the four review-fix entries), steps 8 and 9 (freeze, upload), then step 10 if the team is called to present.

### Steps

1. Tue 8 Dec, morning. 2020 stress bracket, wanted by Wonjun Jo (DECISIONS.md, "The book in stressed windows").
   - Who: Claude, on request; about 30 minutes, in its own branch.
   - What: rerun the Feb to Mar 2020 window of `scripts/09_book.py` with a holder who exercises at the first in-the-money close, so the report shows both holder rules. Under the frozen rule the hedged book lost 18.4 against 0.0 unhedged, because the rule never exercised at the March trough.
   - Done when: merged, with the result added to the stress entry in DECISIONS.md.
   - Status (8 Dec): done, merged in pull request #21. It adds `FirstInTheMoneyRule` and reruns both stress windows under three holders. Feb to Mar 2020, mean X_book hedged against unhedged: frozen rule -18.42 against 0.00; first in the money -5.63 against -4.44; European the same as the frozen rule. Its DECISIONS.md entry was confirmed by Ishaan Agrawal on 8 Dec.
2. Tue 8 Dec, morning. Optional: c and gamma sensitivities for the advice section (AGENTS.md, "Checks and uncertainty").
   - Who: Claude, if the team wants it; about 30 minutes. Skip it if time is short; nothing else depends on it.
   - Status (8 Dec): done, merged in pull request #22. New `scripts/12_cost_risk_sensitivities.py` adds about 11 minutes to step 5. XLK's verdict flips with either input (enough at c 25 bp or gamma 0.1, short at c 100 bp or gamma 0.4); VTI and GLD hold throughout; P*_book is short at gamma 0.4. Its DECISIONS.md entry was confirmed by Ishaan Agrawal on 8 Dec.
3. Tue 8 Dec, morning to early afternoon. Write the report text: fill every `\todo` in `report/sections/`.
   - Each note says what to write. Every number goes through `\pv{key}` or `\pn{key}`, never typed (keys in `report/README.md`, values in `outputs/numbers.csv`). Follow `tropes.md`.
   - Suggested split (names to be filled in):
     - Member A: `02_data.tex` (1 note), `03_model.tex` (2), `04_exercise.tex` (1).
     - Member B: `05_hedge.tex` (4), `06_cost_risk.tex` (1), `07_premium.tex` (1), `08_evidence.tex` (3).
     - Member C: `09_limits.tex` (1), `10_book.tex` (2), then `00_summary.tex` (9), written last.
   - Points the text must make:
     - T15's hedge design (family, k, w) is in sample; everything else in the past-contract test is out of sample. Quote n_blocks next to each SE.
     - In history, hedging gains are negative in every fund, because a short-fund hedge pays the equity and gold premia.
     - The gap stress and the stress windows are conditional, not probabilities.
     - The 2020 window depends on the holder rule (step 1).
     - Starting volatility moves P* most: plus or minus 25% flips GLD's and XLK's verdicts.
     - Plain FHS raises VTI's and XLK's P* by about 1.25.
     - The book hedge reported is each fund's own hedge; the anchored book hedge is advice only.
   - Claude can draft any section on request, for a team member to review and edit.
   - Done when: no `\todo` is left in the sections except the two `run report/build.py` notes, which the build fills.
   - Status (8 Dec): done. Text drafted by Claude and merged in pull requests #24 (data, model, exercise rule), #25 (hedge, cost and risk, premium, evidence) and #29 (limits, book, summary), with #26 (a T15 figure in DECISIONS.md), #27 (wording of the LSMC rule's gap to the exact rule) and #28 (holdout comparisons as number keys).
4. Tue 8 Dec, in parallel with step 3. AI-use appendix (`report/sections/appendix_ai.tex`) and the deck (`slides/deck.tex`).
   - Appendix:
     - what AI did, from `ai_notebook/` entries 01 to 23;
     - how its output was checked: tests, identity checks, full-size reruns, every decision confirmed by a member;
     - the material errors found: T16's wrong correlation check, two misdescriptions corrected before confirmation, conflict markers committed to `main` and repaired in #18, T14's grid-end check;
     - that no decision was overruled.
   - Deck: a title slide plus six, for 10 minutes. The first slide after the title gives, per fund, the hedge in one sentence, P* against P and whether to write the option again, and P*_book against $12.67 and whether to write the three together again (18 `\todo` notes).
   - Done when: no `\todo` is left in either file.
   - Status (8 Dec, evening): done, merged in pull requests #31 (appendix) and #32 (deck). Drafted by Claude, then edited at Ishaan Agrawal's request (the team's role in decisions, the read-through line). Every deck slide was rendered and read back with no overfull box. One sentence in the appendix becomes true only at step 7: that each member read the report and deck in full.
5. Tue 8 Dec, start by 1 pm. Clean rebuild, on one Mac.
   - `python3.12 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`, then `python run_all.py --clean`.
   - It takes about 1.5 to 2 hours (08 alone about 40 minutes); each script stops if one of its checks fails. Start it while steps 3 and 4 are under way: the text reads its numbers from macros, so it does not wait for the rebuild.
   - Then:
     - compare the new `outputs/numbers.csv` with the one on `main`. No reported number should move beyond its standard error; Claude can write the comparison script.
     - fill "Expected runtime" in DECISIONS.md, "How to run", from `outputs/runs/run_all.json`.
   - Done when: every script ran, every check passed, and the rebuilt outputs are committed and merged.
   - Status (8 Dec): done, merged in pull request #30. `run_all.py --clean` took about 55 minutes after two fixes: tests now run after the scripts with `--clean`, and `PROJECT_TOL` went from 1e-8 to 1e-6 for GLD's 2008 refit. "Expected runtime" is filled in DECISIONS.md. Its DECISIONS.md entry was confirmed by Ishaan Agrawal on 8 Dec.
6. Tue 8 Dec, evening. Build the PDFs: `python report/build.py --final` (needs MacTeX with `latexmk`).
   - It refuses any missing number, figure, table or `\todo`.
   - Done when: `report/report.pdf` and `slides/deck.pdf` build with no error.
   - Status (8 Dec): done, merged in pull request #35. Ishaan Agrawal built both PDFs with `report/build.py --final` on `main` at `1dc24fe` and committed them with `git add -f`, since `.gitignore` excludes PDFs. The report has 88 pages and the deck a title slide plus six; neither has a missing number or an unfilled `\todo`, and all three members are named in both. If step 7 changes any text, rebuild with `--final` and commit both PDFs again before step 8.
6b. Tue 8 Dec, evening. Review fixes (branch `review-fixes`, after a mock grading by Claude at Wonjun Jo's request).
   - Fix 1, `scripts/13_backtest_objective.py`: the past-contract test scored by L, hedged and unhedged (new table in Section 9). Every premium covered its realized required premium; XLK's realized L matches the model's at those dates, so its forward shortfall is today's volatility. History cannot tell whether the hedge lowers L.
   - Fix 2: the recommendation leads with the inputs that turn each verdict (new column in Table 1, deck slide 2), not Monte Carlo error.
   - Fix 3, `scripts/14_variance_horizon.py`: multi-day variance forecasts on the holdout (new table in Section 4). VTI's data reject the plain FHS variant's long-lived shocks; XLK's lie between the two variants.
   - Fix 4, `scripts/15_param_sensitivities.py`: P* under the 10-year (and XLK from-2003) fits and under 40 block-bootstrap refits per fund (new rows in Table 11). XLK's estimation error (SD 0.80) is about ten times its shortfall, so the report now calls XLK's premium thin, not clearly too low.
   - Fix 5: Section 6 names the hedges not built (minimum-variance, deep hedging) and bounds what a better hedge could save.
   - Status (8 Dec): built and checked in Claude's workspace with caches regenerated from `main` (02 and 06 reproduce the rebuild's numbers to 1e-13); 466 tests pass; `report/build.py --final` builds with no missing key, no `\todo` and no overfull slide. To merge: review the four DECISIONS.md entries, then merge `review-fixes` before step 8.

7. Tue 8 Dec, evening. Review.
   - Each member reads the report and the deck in full and checks that:
     - every verdict sentence still holds with the rebuilt numbers;
     - the in-sample labels are present;
     - all three members are named.
   - Rehearse the deck once against 10 minutes.
   - Done when: all three members have signed off in the team chat.
8. Tue 8 Dec, night. Freeze.
   - Final commit on `main`, tagged `submission`.
   - Done when: the tag is pushed.
9. Wed 9 Dec, before 9:00 am. Upload to Canvas, one member for the team, naming all three members:
   - the report PDF, with the AI-use appendix and the relevant `ai_notebook/` entries attached;
   - the deck PDF;
   - the code: a zip of the `submission` tag, with `DECISIONS.md` at the top and `data/raw/`.
10. Wed 9 Dec, afternoon. If called to present, use the deck. AGENTS.md, "Questions to expect from the red team", lists the likely questions; each has an output file behind it.

If time runs short, keep steps 3 to 9 and drop step 2, then step 1. Record any cut in DECISIONS.md.

Pull requests #21 and #22 were both merged before step 5, so the clean rebuild includes them.

## Rules

- One task, one branch: `t<number>-<short-name>`, for example `t1-engine`. Pull `main` before you branch and again before you push.
- The files listed under a task belong to it. Do not edit another task's files; message its owner instead.
- Code against `src/interfaces.py`. It fixes the shapes, units and sign conventions every module shares (time first, arrays `(N+1, n)`, `dist` for distributions, `opt_delta <= 0` for the long put, so the desk's delta hedge is `H = opt_delta`). Adding an optional field is fine; changing an existing one needs a message to the team first.
- Shared files (`config.toml`, `DECISIONS.md`, `AGENTS.md`, `requirements.txt`): add your own section or entry. If git reports a conflict in one of them, keep both sides.
- Until the distribution model (T10) lands, use a zero distribution schedule. Until the lattice (T2) lands, tests may use a Black-Scholes put delta as a stand-in target.
- Before pushing: `python -m pytest -q` and `python run_all.py --quick` pass in the Python 3.12 environment from `requirements.txt`.
- Each decision that shapes a result gets a dated `DECISIONS.md` entry. Each AI session gets a file in `ai_notebook/`.
- Reserved script numbers, so two branches never create the same one: 01 T3, 02 T2, 03 T4, 04 T10, 05 T11, 06 T13, 07 T14, 08 T15, 09 T16, 10 T17, 11 T2 follow-up (lattice checks), 12 cost and risk sensitivities, 13 to 15 review fixes, 98 T8.

## Wave 1: can start now

Priority 1 is on the critical path. Take those first.

| Task | Priority | Owner | Files it owns | Inputs it needs |
|---|---|---|---|---|
| T1 Calendar and account engine | 1 | Ishaan Agrawal (Claude); done, PR `t1-engine` | `src/trading_calendar.py`, `src/engine.py`, `tests/test_trading_calendar.py`, `tests/test_engine.py` | None |
| T3 Data checks and cleaned series | 1 | Wonjun Jo (Claude); done, branch `T3-T4` | `src/data.py`, `scripts/01_check_data.py`, `tests/test_data.py` | Dividend files for the dividend checks (price and DTB3 checks can start now) |
| T4 Return model fitting | 1 | Wonjun Jo (Claude); done, branch `T3-T4` | `src/models.py`, `scripts/03_fit_returns.py`, `tests/test_models.py` | None for GLD (no distributions); VTI and XLK total returns need T3 |
| T5 Path simulator | 1 | Shaurik Deshpande (Claude); done, branch `shaurik-branch` | `src/simulate.py`, `tests/test_simulate.py` | None (`GarchParams` is in `src/interfaces.py`) |
| T2 Lattice value and delta | 2 | Shaurik Deshpande (Claude); done, branch `shaurik-branch` | `src/lattice.py`, `scripts/02_lattice_grid.py`, `tests/test_lattice.py` | None (build a `ContractCalendar` with `np.busday_offset` until T1 merges) |
| T7 Exercise rules | 2 | Wonjun Jo (Claude); done, branch `T7` | `src/exercise.py`, `tests/test_exercise.py` | None (`course_kit/lsm/` has the lecture's LSMC code) |
| T6 Hedge policies | 2 | Ishaan Agrawal (Claude); done, branch `t6-policies` | `src/policies.py`, `tests/test_policies.py` | None |
| T8 Report and deck skeletons | 3 | Ishaan Agrawal (Claude); done, branch `t8-t9-report-decks` | `report/main.tex`, `report/sections/`, `slides/deck.tex` | None |
| T9 Lecture decks into AGENTS.md | 3 | Ishaan Agrawal (Claude); done, branch `t8-t9-report-decks` | `AGENTS.md`, sections "Course topics" and "Source documents" | None |

### T1 Calendar and account engine

- `contract_calendar() -> ContractCalendar` for 19 Nov 2026 to 19 Nov 2027 from the holidays in `config.toml`; `calendar_from_dates(dates)` for a past contract's actual trading days.
- `run_account(paths, H, ending, P, K, c) -> AccountResult`: the handout's recursion, vectorized across paths. It raises if `H[t]` is non-zero for `t >= tau`.
- `summarize(result, P, gamma) -> dict` with E[C], SD(W), E[W], L and P*, each with a Monte Carlo standard error.
- Done when: N = 251, u_N = 1 and the step lengths are 198 of 1 day, 1 of 2, 43 of 3 and 9 of 4; a hand-worked five-day example (an ex-date while short, a knock-out on one path, an early exercise on another) matches to 1e-12; the unhedged result equals P minus the discounted payoff; L = P* - P holds exactly.
- Status: done in branch `t1-engine`. What other tasks can call:
  - `src.trading_calendar`: `contract_calendar()`, `calendar_from_dates(dates)`, `cash_growth(cal, r=None)`, `trading_days(start, end, holidays)`, `step_days(cal)`.
  - `src.engine`: `run_account(paths, H, ending, P, K, c)`, `summarize(result, P, gamma)`, `compare(a, b, gamma)`, `influence_L(W, gamma)`.
  - `run_account` raises `AccountError` if H is non-zero from tau on, if an option ends before N without exercise or knock-out, or if an option alive and in the money at N is not marked exercised. Memory is O(n) beyond the inputs; split very large path sets into batches.

### T3 Data checks and cleaned series

- Download the dividend files first (Yahoo historical data, "Dividends only", one CSV per fund into `data/raw/`). Add each to `config.toml` and `data/raw/SOURCES.md` with its hash.
- Checks:
  - Missing or duplicate dates, zero prices and outlier returns.
  - XLK's history before the December 2025 split is halved in both prices and dividends.
  - Prices drop on each ex-date.
  - GLD pays nothing.
  - Yahoo's close agrees with a second source on a few dates.
- `load_fund(name) -> DataFrame` with columns `date, close, div, total_ret`, where `div` is the cash distribution per share on its ex-date and `total_ret = (close + div) / close.shift() - 1`.
- `short_rate_cc() -> Series`: DTB3 converted from discount basis to a continuously compounded rate, with blank days filled forward.
- Done when: `outputs/tables/data_checks.csv` lists each check and its result, and each cleaning choice has a `DECISIONS.md` entry.
- Status: done in branch `T3-T4`. All 54 checks pass or are notes (`outputs/tables/data_checks.csv`); `scripts/01_check_data.py` stops the rebuild if one fails. What other tasks can call:
  - `src.data`: `load_fund(name, cutoff=None)` (date, close, div, total_ret), `load_prices(name)` (adds open and adj_close), `load_dividends(name)` (date, div; empty for GLD), `short_rate_cc(dates=None, cutoff=None)` (DTB3 continuously compounded, decimal, on any dates), `discount_to_cc(d)`, `nyse_holidays(y0, y1)`, `nyse_trading_days(start, end)`.
  - Dividend files and `data/raw/second_source_closes.csv` are hashed in `config.toml`. T10 can start.

### T4 Return model fitting

- GJR-GARCH(1,1) with Student-t errors by maximum likelihood, returning `GarchParams` with `sigma1` at 19 Nov 2026. Decide and log: the `arch` package (add it to `requirements.txt`) or your own scipy fit.
- Compare against constant volatility and filtered historical simulation on a holdout period that ends 19 Nov 2026 (log-likelihood, VaR coverage, residual QQ plots).
- Start with GLD. VTI and XLK need T3's total returns, so use price returns as a placeholder and switch when T3 merges.
- Done when: the fit recovers known parameters on simulated data within its standard errors, and `outputs/tables/garch_fits.csv` holds parameters with standard errors, fit window and holdout scores per fund.
- Status: done in branch `T3-T4`, with total returns from T3 for all three funds (no price-return placeholder). Own scipy fit, not `arch`. Full-history window for every fund, chosen on a 5-year holdout; base model `gjr_t` with filtered historical simulation as the alternative, pending team confirmation (`DECISIONS.md`). What other tasks can call:
  - `src.models`: `load_garch_params(fund, model="gjr_t", window=None)` returns the `GarchParams` fitted to 19 Nov 2026 for the window in `config.toml` `[returns]`; `fit_gjr(returns, asym=True, dist="t")` and `fit_constant(returns, dist)` for refits (T15 quarterly refits: about 0.2 s each); `filter_variance(params, returns)` and `standardized_residuals(params, returns)` (filtered historical simulation in T5, joint residuals for the book in T16); `simulate_gjr_returns` (tests only).
  - `outputs/tables/garch_fits.csv`: every model and window, fitted through 19 Nov 2026, with plain and robust standard errors and holdout scores; `selected` marks the base case.

### T5 Path simulator

- `simulate_paths(n, cal, r, q_sched, vol, rng) -> Paths` for constant volatility and GJR-GARCH-t. Use the gross-return form in `AGENTS.md` ("Imposing the drift condition") so E_t[I_{t+1} + dist_{t+1}] = growth_{t+1} I_t holds exactly; `dist_t = q_sched[t] * I[t-1]`.
- Done when: at every t the simulated mean of `(I[t] + dist[t]) / (growth[t] * I[t-1])` is 1 within Monte Carlo error; draws with `1 + sigma z <= 0` are counted and reported; the same `rng(...)` call gives the same paths.

### T2 Lattice value and delta

- Value of the American knock-out put with exercise and barrier checks at each close only, at constant volatility, with a distribution schedule; also the European version.
- A delta and gamma table over a grid of volatilities that implements `HedgeTarget` (interpolate in t, I and sigma). Save the grid to `outputs/cache/`.
- Done when: with no barrier and no early exercise it matches Black-Scholes within tolerance; the American value is at least the European; the value goes to zero at B; refining the grid changes the value by less than 0.01.

### T7 Exercise rules

- `EuropeanRule` (exercise only at N) and `LSMCRule` (fit on separate paths, regress on functions of I and sigma over alive, in-the-money paths, then frozen). Both check knock-out from t = 1.
- Start from `course_kit/lsm/lsm_american_put.py` (basis 1, x, x^2, x^3 with x = I/K, in-the-money paths only).
- Done when: a test shows that changing prices after close t does not change any decision at t; on constant-volatility paths the LSMC value falls within two standard errors of T2's American lattice value (add this check once T2 merges).
- Status: done in branch `T7`. Both done criteria are tests in `tests/test_exercise.py`: no look-ahead, and LSMC within 1.06 SE of the lattice's American value (GLD barrier, 1.5% a day, quarterly distributions). What other tasks can call:
  - `src.exercise`: `EuropeanRule()`, `LSMCRule.fit(paths, B, K, basis="x3" | "x3_sigma")` then `rule.end(paths, B, K)`, `rule.save(path)` / `LSMCRule.load(path)`, `rule.boundary(t, sigma)` for figures, `LatticeRule(solve_lattice(...))` (the exact rule at constant volatility), `option_value(paths, ending, K)` (mean discounted payoff, SE, per-path values for paired comparisons), `knockout_time(I, B)`.
  - T13: fit both bases on the `lsmc` path set and keep the one worth more on independent paths (`DECISIONS.md`); a 50,000-path fit takes about 0.4 s. A rule is tied to its B, K and N and refuses other contracts.
  - T12 and T15: `"x3_sigma"` needs `paths.sigma`. Past-contract paths must carry the model's volatility at each close (`src.models.filter_variance` with the refit parameters), or use `"x3"`.

### T6 Hedge policies

- `Unhedged`, `DailyDelta`, `FixedBand(w)`, `WhalleyWilmottBand(k)`, `Leland`, `ScaledTarget(k, w)`, each implementing `Policy`. Bands trade only to the nearest edge.
- Check the Whalley-Wilmott half-width against the paper (Whalley and Wilmott, 1997) and cite the equation; same for Leland (1985).
- Done when: every policy returns zeros from tau on; a test shows that changing prices after close t does not change `H[t]`; band policies trade only when outside the band and only to its edge.
- Status: done in branch `t6-policies`. What other tasks can call (`src.policies`):
  - Policies: `Unhedged()`, `DailyDelta()`, `FixedBand(w)`, `WhalleyWilmottBand(k, c=0.005, gamma=0.2)`, `Leland(c=0.005, dt=1)`, `ScaledTarget(k, w)`. Each has `.name` and `.positions(paths, ending, target)`.
  - Volatility fed to the target, as the keyword `vol=`: `current_vol` (default, the path's `sigma[t]`), `FixedVol(s)`, `GarchAverageVol(params)` (forecast average volatility over the remaining life, as AGENTS.md's plan asks). Leland needs a volatility: paths with `sigma`, or `vol=FixedVol(...)`.
  - Formulas, with sources, are in the module docstring and DECISIONS.md. Speed on XLK GARCH paths with T2's table: 2 to 4 s per 200,000 paths per policy.
- Follow-ups for other tasks:
  - T2 (`scripts/02_lattice_grid.py`, `SIGMA_GRID`): the volatility grid stops at 3% a day and lookups above it are clamped. On 20,000 XLK GJR-GARCH-t paths, 15% of the (close, path) points while the option is alive have sigma above 3% a day (7% above 4%), and 24% once Leland's adjustment is applied. Extend the grid upward before T14, or T14 must show the clamp does not matter.
  - T14: with k = 1 the Whalley-Wilmott band is wide for this contract. At t = 0, I = 100 and 1% a day on the VTI lattice, the half-width is 0.075 against a delta of -0.099, so the hedge starts at -0.024; at 2% a day it starts at -0.246 against -0.298. Fit k over a range that includes values well below 1.

### T8 Report and deck skeletons

- LaTeX report with `\input{numbers.tex}`, sections for handout items 1 to 6 (one subsection per fund, then the book), data and model sections, and an AI-use appendix that includes the `ai_notebook/` entries.
- Beamer deck: a title slide plus six slides; the first after the title follows handout section 7 (per fund: hedge in one sentence, headline numbers, P* against P, write again or not; then P*_book against $12.67).
- Decision to log: LaTeX and Beamer, so every number comes from `\pnum{...}`, versus another tool.
- Done when: both compile with placeholder numbers from the current `outputs/numbers.csv`.
- Status: done in branch `t8-t9-report-decks`. Both compile (18-page report, 7-frame deck) with today's 85 registered numbers; the 95 keys still missing show as red placeholders.
  - Files: `report/main.tex`, `report/macros.tex`, `report/sections/*.tex` (one per handout item, plus data, model, exercise rule and two appendices), `slides/deck.tex`, `report/build.py`, `report/README.md`, `scripts/98_contract_terms.py` (registers the contract terms so the report reads them from a file), `tests/test_report_build.py`.
  - Build: `python report/build.py` after `run_all.py`; `--final` refuses any missing number, figure, table or `\todo`. Needs MacTeX (`latexmk`) for the PDFs.
  - The appendix lists every registered number with its script, and includes the `ai_notebook/` entries converted to LaTeX.
- Follow-ups for other tasks: `report/README.md`, "Number keys the templates expect", names every key, figure and table T13 to T17 must write, with the script that should write it (for example `F.hedged.Pstar` with its SE from `07_hedge_selection`). `report/generated/missing_keys.txt`, rewritten by each build, lists the keys still missing.

### T9 Lecture decks into AGENTS.md

- Read the five lecture decks and the two readings in the Claude project. Map each course method we use to its deck and frame title, and flag any course convention that differs from `AGENTS.md`'s plan (LSMC basis, the no-trade results in `Kritzman-Page-Optimal_Rebalancing_2009.pdf` and `KMP_suboptimality_cost_derivation.pdf`, notation).
- Done when: the course-topics table in `AGENTS.md` cites decks instead of the syllabus outline.
- Status: done in branch `t8-t9-report-decks`. All five decks and both readings read. `AGENTS.md` now maps each method to deck, frame title and page, and lists the course conventions to keep. Those that touch other tasks:
  - The handout's gamma is the decks' absolute risk aversion Gamma.
  - Call the expectation "the no-risk-premia model", not risk-neutral.
  - An LSMC rule's value is a lower bound on the best holder's (T13 and the limits section).
  - A one-step penalty band (half-width 2.5 units of I) is far too wide, so T14 must tune band widths by simulation.

## Wave 2: starts when its inputs merge

| Task | Owner | Files it owns | Starts after |
|---|---|---|---|
| T10 Distribution schedule | Ishaan Agrawal (Claude agent); done, branch `t10-distributions` | `src/distributions.py`, `scripts/04_distributions.py`, `tests/test_distributions.py` | T3 with dividend files |
| T11 Constant-volatility run, end to end | Ishaan Agrawal (Claude agent); done, branch `t11-baseline-gbm` | `scripts/05_baseline_gbm.py`, `tests/test_identities.py` | T1, T2, T5, T6 (`DailyDelta`), T7 (`EuropeanRule`) |
| T12 Past-contract harness | Ishaan Agrawal (Claude agent); done, branch `t12-backtest-harness` | `src/backtest.py`, `tests/test_backtest.py` | T1, T3 |

- T10: project the 2027 ex-dates from each fund's last four, set the per-event yield q from the last year, and return `q_sched` of shape (N+1,). Include the half-up and half-down scalings for the sensitivity runs.
  - Status: done in branch `t10-distributions`; three DECISIONS.md entries (2026-12-07) proposed, pending team confirmation. As of 19 Nov 2026: VTI pays on 21 Dec 2026, 29 Mar, 25 Jun and 27 Sep 2027 (closes 21, 86, 148, 212) at q = 0.280% of I_{t-1} each, 1.12% over the year; XLK on 21 Dec 2026, 22 Mar, 21 Jun and 20 Sep 2027 (closes 21, 82, 144, 207) at 0.130%, 0.52%; GLD nothing (asserted from the data). q is the last four distributions' mean cash amount over the close at the as-of date, a change from AGENTS.md's mean of yields that won the back-check (`scripts/04_distributions.py`, every past year from 2002 for VTI and 2005 for XLK). What other tasks can call (`src.distributions`):
    - `q_schedule(fund_name, cal=None, *, scale=1.0, asof=None) -> np.ndarray`, shape (cal.N + 1,): pass it as `q_sched` to `src.simulate.simulate_paths` and to `src.lattice.solve_lattice` or `build_target`. `scale=SCALE_DOWN` (0.5) and `scale=SCALE_UP` (1.5) are T17's runs.
    - `projected_ex_dates(fund_name, cal=None, *, asof=None) -> np.ndarray` (datetime64[D]), `per_event_yield(fund_name, *, asof=None) -> float`, `event_history(fund_name, *, asof=None) -> pd.DataFrame` (ex_date, div, prev_date, prev_close, yield), `recent_events(fund_name, *, asof=None)` (the events behind q), `asof_close(fund_name, *, asof=None)`, `schedule_table(fund_name, cal=None, *, asof=None)`.
    - Past contracts (T12, T15): `q_schedule(f, calendar_from_dates(dates), asof=trade_date)`. Only closes and distributions dated on or before `asof` are used, and an `asof` after `cal.dates[0]` raises, so a past calendar without `asof` fails. About 30 ms per new `asof`, cached after.
    - Number keys (`outputs/numbers/04_distributions.csv`): `F.dist.q` (percent per event, with SE), `F.dist.n_events` and `F.dist.annual_yield` for all three funds; for VTI and XLK also `F.dist.annual_yield_half`, `F.dist.annual_yield_up`, and the back-check summaries `F.dist.check_*`, among them `check_n_windows`, `check_count_mae`, `check_date_mae_td`, `check_yield_mae_pct`, `check_yield_mean_pct`, `check_window_mae_pct`, `check_yield_mae_mean_pct`, `check_yield_dmae_mean_pct`, `check_yield_mae_fixed_cash_pct`, `check_window_ratio_min`, `check_window_ratio_max`, `check_months_beats_mean` and their `check_monthly_*` counterparts.
  - Follow-ups for other tasks:
    - T2 (Shaurik Deshpande): `scripts/02_lattice_grid.py` still uses `q = np.zeros(cal.N + 1)` for every fund. Inside the fund loop, use `q = q_schedule(f, cal)` (`from src.distributions import q_schedule`) before `build_target` and `solve_lattice`; GLD stays zero. In an exploratory run at 1.5% a day the schedule raises the American value from 2.165 to 2.333 (VTI) and from 2.376 to 2.458 (XLK).
    - T3: `src.data_io.load_raw_csv` fails its "cutoff not applied" assertion when the cutoff is before a file's first row (the frame is empty, its last date NaT), so `load_fund("VTI", cutoff=...)` before 25 Jun 2001 and `load_fund("XLK", cutoff=...)` before 17 Dec 1999 raise. `src.distributions` works around it. Changing the assertion to `df.empty or df["date"].max() <= ...` fixes it for T12 and T15.
    - T13, T14, T16: simulate with `q_schedule(f)`. T17: `scale=SCALE_DOWN` and `scale=SCALE_UP` for `F.sens.Pstar_dist_half` and `F.sens.Pstar_dist_up`.
    - Team: confirm the yield rule, or set `yield_rule = "mean"` in `config.toml` to return to AGENTS.md's default.
- T11: unhedged and daily-delta results through the engine at constant volatility. Tests: discounted hedging gains average zero, the E[W] identity holds, L = P* - P, and lattice and Monte Carlo agree on the European and American values.
  - Status: done in branch `t11-baseline-gbm`. `scripts/05_baseline_gbm.py` runs the unhedged book and daily delta, under the lattice's exact rule and under European exercise, at each fund's GJR-GARCH-t long-run volatility (16.8%, 24.1%, 27.6% a year), on 200,000 `test` paths per fund (about 30 s, 2 GB). All 81 checks in `outputs/tables/baseline_gbm_checks.csv` pass, and the script stops if one fails. `tests/test_identities.py` (39 tests, about 12 s) checks the same identities with a zero and a synthetic four-ex-date schedule. Decisions: DECISIONS.md, 2026-12-07, "Constant-volatility run" (two entries).
  - What other tasks can call: nothing new in `src/`. Tables `outputs/tables/baseline_gbm_summary.csv` (fund, rule, policy; E[C] undiscounted and discounted, SD(W), E[W], L, P* with SEs; P* split; SD of costs and of the hedging error), `baseline_gbm_checks.csv` and `baseline_gbm_vol.csv` (long-run, sigma1 and term-average volatility per fund). Number keys, per fund F, all under the lattice rule unless named: `F.gbm.sigma_ann`; `F.gbm.unhedged.{E_W,SD_W,L,Pstar}`; `F.gbm.delta.{E_C,E_C_disc,SD_W,E_W,L,Pstar}`; `F.gbm.mean_gains_disc`; `F.gbm.value_american_mc`, `F.gbm.value_american_lattice`, `F.gbm.value_european_mc`, `F.gbm.value_european_lattice`; `F.gbm.early_exercise_premium_mc`; `F.gbm.dSD_W_delta_minus_unhedged`, `F.gbm.dL_delta_minus_unhedged`; and `gbm.n_paths`. Monte Carlo numbers carry SEs.
  - Follow-ups for other tasks:
    - After T10 merges: rerun `python scripts/05_baseline_gbm.py`. It imports `src.distributions.q_schedule` by itself; the committed outputs use a zero schedule.
    - T14: daily delta's discounted costs (1.16 VTI, 1.48 GLD, 1.64 XLK) are most of its P*, and the spread of those costs is most of its SD(W). For VTI at 16.8% a year, daily delta has a higher L than no hedge (+0.615, paired SE 0.010). Bands that trade less should win.
    - T13: the lattice rule's value matches the lattice within 1.7 SE for every fund; the early-exercise premium at these volatilities is 0.04 to 0.09.
- T12: one `Paths` per past trade date, with its own calendar, dates and DTB3 cash growth; a block bootstrap for standard errors; the split of X into option payoff, hedging gains and costs.
  - Status: done in branch `t12-backtest-harness` (`src/backtest.py`, `tests/test_backtest.py`, 20 tests in about 2.5 s; `config.toml` `[backtest]`; five DECISIONS.md entries dated 2026-12-07, all proposed). No script and no registered numbers. A past contract lives the next 251 rows of the fund's price file, from Yahoo Close with distributions credited on ex-dates t = 1..N, and its cash grows at DTB3 known at the previous close. Contracts per fund at step 1 with 756 returns of history: VTI 5,389, GLD 4,529, XLK 6,014, traded up to 19 Nov 2025. What other tasks can call (`src.backtest`):
    - `past_trade_dates(fund, *, step=None, min_history_days=None, last_final=None) -> np.ndarray` (datetime64[D]); None reads `config.toml` `[backtest]`, `last_final` defaults to 19 Nov 2026.
    - `build_contracts(fund, trade_dates) -> ContractSet` with `.paths` (one stacked `Paths`: I, dist, growth and dates of shape (N+1, n), `cal=None`), `.info` (trade_date, final_date, S0, n_ex_dates, sum_dist, G_N, r_avg, u_N), `.rows`, `.trade_dates`, `.u` (N+1, n), `.calendar(j)`, `.subset(mask_or_idx)`, `.with_sigma(sigma, **info_cols)`.
    - `contract_sigma(fund, contracts, params_for, *, allow_in_sample=False, returns=None) -> np.ndarray` (N+1, n), with `params_for(t0: np.datetime64) -> GarchParams`; `attach_sigma(contracts, params_for, *, allow_in_sample=False) -> ContractSet` sets `paths.sigma` and adds info columns fit_start, fit_end, in_sample. Contracts sharing a parameter set share one filter run.
    - `refit_dates(fund, trade_dates, *, months=None) -> np.ndarray`: the latest quarter end (`refit_months = 3`) on or before each trade date.
    - `evaluate(contracts, H, ending, P, K, c) -> pd.DataFrame` per contract: trade_date, final_date, end_date, tau, knocked_out, exercised, I_tau, payoff, payoff_disc, gains_disc, C_disc, C, W, X; raises `BacktestError` if X = gains_disc - payoff_disc - C_disc fails. `run_policy(contracts, policy, rule, target, terms=None)` runs `rule.end`, `policy.positions` and `evaluate`, with terms from `src.config.fund`.
    - `block_bootstrap(x, *, block_len, n_boot, rng, stat=np.mean) -> BootstrapResult` (estimate, se, draws; x of shape (n,) or (n, k), stat may return a vector); `block_indices(n, block_len, rng)`; `default_block_len(step=None)` = round(251 / step).
    - `summarize_backtest(table, *, block_len, n_boot, rng) -> dict`: n_contracts, mean_X, sd_X, mean_payoff, mean_gains, mean_costs (discounted) and mean_C (undiscounted), each with `se_<name>`; also se_mean_X_iid, se_mean_X_nw, n_blocks, first and last trade dates, fractions knocked out and exercised. Pass `rng("backtest", fund)`.
  - Follow-ups for T15 (not solved here):
    - Register `F.backtest.{n_contracts, mean_X, sd_X, mean_payoff, mean_gains, mean_costs}` from `summarize_backtest` with `se=` from the matching `se_` key; `model_sd_W` comes from T14. Quote n_blocks next to each SE: 18 to 24 independent years per fund.
    - `EuropeanRule` works on stacked past contracts as they are. `LSMCRule` is tied to B, K and N, which match (N = 251); `"x3_sigma"` needs `paths.sigma`, so call `attach_sigma` first (tested). `LSMCRule.fit` sets its sigma scale from the fitting paths' median sigma, so fit on paths whose starting volatility covers the quarter's contracts.
    - The lattice `HedgeTarget` from T2 is built on the forward calendar (2026-27 u_t, r = 3.71%, the forward distribution schedule) and indexed by t. Using it on past contracts is an approximation that T15 must state or fix, for example by building a target per refit date at that date's DTB3 rate.
    - Each past contract's distribution forecast for the hedge target and any simulation should come from T10's `q_schedule(fund, contracts.calendar(j), asof=trade_date)`. Not imported here.
    - Choose the minimum history, perhaps per fund. GJR-GARCH-t fits on GLD's first 504 to 1,008 returns end at the stationarity bound (persistence 1.0); the fit to Nov 2009 (1,260 returns) is interior. `GarchAverageVol` accepts persistence 1 - 1e-6, but the forecast is then close to a random walk in variance.
    - `simulate_paths` starts GARCH paths at `params.sigma1`, the forecast at the refit date. For a contract-specific start use `dataclasses.replace(params, sigma1=contracts.paths.sigma[0, j])`.
    - Realized prices carry risk premia, so mean gains_disc need not be zero: report it as the split of X shows it.

## Wave 2b: before wave 3 (7 Dec 2026, evening)

Asked for by Ishaan Agrawal and done by three Claude agents in parallel worktrees, merged on branch `t2-t5-t16-prework` (one pull request). Every choice below is logged in DECISIONS.md as proposed, pending team review.

| Task | Status | Files | Unblocks |
|---|---|---|---|
| T2 follow-up: lattice target with distributions and a wider volatility grid | done, branch `t2-vol-grid` | `scripts/02_lattice_grid.py`, `scripts/11_lattice_checks.py` (new), `src/lattice.py` (additions), `tests/test_lattice.py`, `config.toml` `[lattice]` | T13, T14 |
| T5 follow-up: filtered historical simulation (FHS) in the simulator | done, branch `t5-fhs` | `src/simulate.py` (additions), `tests/test_simulate.py` | T17 (`F.sens.Pstar_fhs`), T16 sensitivity |
| T16 part 1: joint paths for the book of three | done, branch `t16-joint-paths` | `src/book.py`, `tests/test_book.py`, `scripts/09_book.py` (joint-model stage), `config.toml` `[book]` | T16 hedge stage |
| Pipeline rerun on the merged code | done, branch `t2-t5-t16-prework` | outputs of 02, 04, 05, 09, 11 and 99 | T14 (05's checks now run with T10's schedule), T18 |

- T2 follow-up. The table now uses `q_schedule(f, cal)` and covers 0.35% to 12% a day (5.6% to 190% a year) in 36 log-spaced volatilities, with levels from 0.05 K to B in 600 log steps.
  - On 20,000 GJR-GARCH-t `train` paths, the share of live states outside the grid is at most 0.31% for XLK (current sigma; 0.20% at the GARCH average, 0.35% for Leland), at most 0.03% for VTI and zero for GLD. Delta interpolation error in volatility is at most 0.003 away from the exercise boundary.
  - Script 11 runs after the fits, checks coverage, interpolation and grid error, stops if a clamped share exceeds 0.5%, and now registers `F.lattice.american_value`, `european_value` and `american_delta0` at each fund's GJR-GARCH-t forecast average volatility, with distributions.
  - What other tasks can call (`src.lattice`): `sigma_grid(sigma_min, sigma_max, n_sigma, spacing="log")`, `table_settings(quick=None)`, and on `LatticeTarget` the property `sigma_range` and the methods `clamped(sigma)` and `clamp_share(sigma)`.
  - Cost: 02 takes about 55 s; each fund's cache is 63 MB on disk and about 131 MB once loaded.
- T5 follow-up. `src.simulate.simulate_paths` accepts an `FHSVol`: the fund's GJR-GARCH filter with innovations drawn from its standardized residuals over the fit window (demeaned and rescaled to variance 1 exactly). Constant-volatility and GJR-t paths are unchanged bit for bit.
  - What other tasks can call: `fhs_vol(fund, *, model="gjr_t", window=None, params=None, match_persistence=False)` and `standardized_residual_set(fund, *, model="gjr_t", window=None, params=None, standardize=True)`.
  - Found: drawn i.i.d., the skewed residuals lengthen volatility shocks (VTI half-life 38 to about 163 trading days; XLK persistence reaches 1.0001). `match_persistence=True` scales the asymmetry so the variance dynamics match GJR-t. This is an open decision (below).
- T16 part 1. `src.book.simulate_book_paths(n, cal, r, q_scheds, params, rng, model="gauss_copula_t")` simulates the three funds jointly with the single-fund step; `book_paths(n, rng, model=None)` builds the forward inputs from config. Joint models: `gauss_copula_t` (each fund's own t marginal, proposed base), `common_date_bootstrap` (proposed sensitivity) and `empirical_copula_t` (diagnostic). `fit_joint_model`, `joint_residuals` and the copula helpers are in the same module.
  - 5,535 common dates, 19 Nov 2004 to 19 Nov 2026. Residual correlations over the full history: VTI-GLD 0.090, VTI-XLK 0.873, GLD-XLK 0.053. The Gaussian copula understates joint left-tail days for VTI and XLK (36 days both below their 1% quantiles against 27.1 expected).
  - Exploratory, unhedged, European exercise, 50,000 paths: P*_book is about 10.0 (SE 0.27) above the sum of the three P*, almost all from VTI against XLK.
  - `scripts/09_book.py` holds the joint-model stage and registers `book.corr.*`; a marker comment shows where T16's hedge stage goes. 50,000 joint paths take about 0.9 GB, so batch 200,000.

## Wave 3: after the models are frozen (Tuesday 8 Dec)

Owners are not recorded from here on. Each row lists what it is still waiting for; "ready" means nothing in the repository blocks it once `t2-t5-t16-prework` merges.

| Task | Files it owns | Waiting for |
|---|---|---|
| T13 Fit and freeze the exercise rule | `scripts/06_exercise_rule.py`, `config.toml` `[exercise]`, `src/exercise.py` (loader only) | done, branch `t13-exercise-rule` |
| T14 Hedge selection per fund (critical path) | `scripts/07_hedge_selection.py`, `src/hedge_choice.py` (new), `tests/test_hedge_choice.py`, `config.toml` `[hedge]` | done, branch `t14-hedge-selection` |
| T15 Past-contract test, out of sample | `scripts/08_backtest.py`, `src/backtest_run.py` (new), `tests/test_backtest_script.py`, `config.toml` `[backtest_run]` | done, branch `t15-backtest`; open question 6 and T12's five entries still to confirm |
| T16 book-hedge policy (the multi-asset no-trade region) | `src/book.py`, `tests/test_book.py` | done, branch `t16-book-hedge` |
| T16 Book of three, hedge stage | `scripts/09_book.py` (below the marker) | done, branch `t16-book-hedge`; the t copula and the anchored book hedge await the team |
| T17 Sensitivities and Monte Carlo error | `scripts/10_sensitivities.py`, `src/sensitivities.py` (new), `tests/test_sensitivities.py`, `config.toml` `[sensitivities]` | done, branch `t17-sensitivities`; the FHS headline follows the team's variant choice |
| Team answers: open questions 5 and 6, T12's five past-contract entries, the FHS variant, the book's joint model | DECISIONS.md, AGENTS.md | ready (team decisions, no code) |
| T18 part 1: draft the sections whose numbers exist (contract, data checks, model and distributions) and the AI-use statement | `report/sections/01_contract.tex` to `03_model.tex`, `report/sections/appendix_ai.tex` | ready; the model-risk paragraph waits for the FHS variant |
| T18 part 2: the remaining text, the deck, clean rebuild, submit | `report/`, `slides/`, everyone | T13 to T17; every pending DECISIONS.md entry confirmed |

- T13: fit both LSMC bases on the `lsmc` paths and keep the one worth more on independent paths; compare with `F.lattice.american_value`. Registers `F.exercise.*` and writes `exercise_boundary.png`.
  - Status: done in branch `t13-exercise-rule` (Claude, AI notebook session 18; four DECISIONS.md entries dated 2026-12-07, all proposed). `scripts/06_exercise_rule.py` runs in about 1 min 45 s and stops if a check fails. `x3_sigma` wins for every fund on 200,000 selection paths (z 8.0, 8.0, 11.9). On the 200,000 `test` paths the frozen rule is worth 1.697 (VTI), 1.710 (GLD) and 4.627 (XLK), against 1.625, 1.662 and 4.495 with exercise only at N. `[simulation] n_paths.lsmc` is now 200,000 (fit-size evidence in `exercise_fit_size.csv`). At constant volatility LSMC gives up 0.27% to 0.35% of the value against the lattice's exact rule.
  - What other tasks can call: `src.exercise.load_frozen_rule(fund)` returns the frozen `LSMCRule` (it refuses a file for another fund or other terms); `rule.end(paths, B, K)` on any forward paths that carry `sigma`. `src.exercise.frozen_rule_path(fund)` gives the file, `outputs/cache/06_exercise_rule_<fund>.npz` (not tracked; 06 rebuilds it from the seeds). The coefficients are in `outputs/tables/exercise_rule_coef.csv`.
  - Number keys, per fund F: the template's `F.exercise.{value_european, value_lsmc, value_lattice}`, and `value_lattice_european`, `sigma_lattice_ann`, `uses_sigma`, `dvalue_select`, `dvalue_sigma_basis`, `early_premium`, `value_lattice_rule`, `dvalue_lattice_rule`, `value_lsmc_in_sample`, `fit_gain_last_doubling`, `pct_{knocked_out, exercised_early, exercised_at_N, expired}`, `mean_tau_early`, `cv_value_lsmc`, `cv_value_lattice_rule`, `cv_gap`, `cv_gap_pct`, `european_{constant, gjr_t_symmetric, gjr_normal}`; also `exercise.n_paths_{fit, select, test}`. Tables: `exercise_{selection, fit_size, values, checks, model_gap, rule_coef, boundary}.csv`.
  - Follow-ups for other tasks:
    - T14: end every contract on the `test` and `train` paths with `load_frozen_rule(f)`, for the unhedged book and every hedge alike. On `rng("test", f)` with `n_paths("test")` paths the unhedged book's mean `payoff_disc` must equal `F.exercise.value_lsmc` to rounding, a cheap check that both scripts see the same paths and rule.
    - T14: the lattice delta is computed at constant volatility, and under GJR-GARCH-t the option is worth 30% (GLD) and 19% (XLK) less than the lattice says at the forecast average volatility (`exercise_model_gap.csv`, DECISIONS.md). The delta read from the table may be biased for GLD and XLK; T6's `ScaledTarget(k, w)` or a fitted volatility input can absorb part of it, and the full simulation scores the result.
    - T17: `F.sens.Pstar_european` uses `EuropeanRule()`. For the starting-volatility runs, decide whether the holder keeps the frozen rule (it reads sigma_t, so it reacts to the new level) or a rule refitted on the shifted `lsmc` paths; the frozen rule is the simpler choice and the refit the check. On FHS paths, refit on FHS `lsmc` paths, as already planned.
    - T15: the frozen rule's `sigma_scale` and coefficients come from the forward model. Past contracts need a rule fitted per refit date on that date's model (`LSMCRule.fit` on paths from the refit parameters), or the forward rule labelled as an approximation.
    - T18: `report/sections/04_exercise.tex` has its three keys. The limits section can quote `F.exercise.cv_gap_pct` as what the model holder gives up against the best one at constant volatility; under GJR-GARCH-t that gap is not measured. Before VTI's and XLK's ex-dates the exact rule waits while the frozen rule mostly does not (DECISIONS.md).
- T14: tune band widths on `train`, report on `test` with paired SEs (Whalley-Wilmott's k well below 1). Log `target.clamp_share(...)` on the paths used, and budget about 131 MB per loaded table. Registers the `hedged`, `unhedged` and `select` keys, `hedge_frontier.png` and `hedge_candidates_F_report.csv`, and sets the final path counts in `config.toml`.
  - Status: done in branch `t14-hedge-selection` (Claude, AI notebook session 19; five DECISIONS.md entries dated 2026-12-07, the design and the chosen hedges proposed). `scripts/07_hedge_selection.py` runs in about 9 minutes (Claude's workspace) and stops if a check fails; 90 checks pass.
    - Chosen hedges, each with the lattice delta read at the GJR-GARCH-t forecast average volatility over the remaining life:
      - VTI: scaled delta, k 1.15, band 0.10. L -0.728 (SE 0.008), P* 2.47 against P 3.20.
      - GLD: Whalley-Wilmott band, k 1. L -0.593 (0.007), P* 2.45 against 3.04.
      - XLK: scaled delta, k 1.1, band 0.08. L +0.082 (0.014), P* 6.51 against 6.43: the premium falls 0.08 short.
    - Daily delta loses 0.88 to 1.14 in L to the chosen hedges, almost all in costs.
    - Path counts: 50,000 training paths per fund in `[hedge] n_train` (T14's own, so script 11's paths do not move); test stays 200,000 (SE of L 0.007 to 0.014 against |L| of 0.08 to 0.73).
    - What other tasks can call:
      - `src.hedge_choice.load_chosen_policy(fund)` returns the chosen hedge as a `src.policies` object; `load_chosen_spec(fund)` returns its `HedgeSpec`. `HedgeSpec(family, vol_input, k, w).policy(garch_params)` builds any candidate.
      - `outputs/tables/hedge_choice.csv` (one row per fund), `hedge_candidates.csv` (finalists on the test paths, full precision), `hedge_train_grid.csv` (every candidate on the training paths), `hedge_checks.csv`, `hedge_clamp.csv`.
      - Number keys, per fund F: `F.hedged.{E_C, E_C_disc, SD_W, E_W, L, Pstar, Pstar_payoff, Pstar_costs, Pstar_risk, E_gains_disc}`, `F.unhedged.{E_C, SD_W, E_W, L, Pstar}`, `F.select.{dL_runner_up, dL_unhedged, dL_daily_delta, E_C_daily_delta, sd_cut_pct, train_dL_vs_lowest, n_tuned, k, w, clamp_pct}`; also `hedge.n_paths_{train, test}` and `hedge.n_candidates`.
    - Follow-ups for other tasks:
      - T15: `F.backtest.model_sd_W` is `F.hedged.SD_W`. On past contracts build the hedge with `load_chosen_spec(f).policy(params_at_refit)`, so `GarchAverageVol` uses the parameters known at each trade date; past paths need `sigma` for it (T12's volatility filter).
      - T16: the base case is `load_chosen_policy(f)` on each fund's joint paths. The book hedge's scale is tuned against these.
      - T17: rerun the chosen policy under each sensitivity without retuning (the hedge is fixed at 19 Nov 2026); report retuning as a check only if time allows. For the FHS run, `GarchAverageVol` keeps GJR-t persistence (noted under T17 already).
      - T18: `05_hedge.tex` and `06_cost_risk.tex` have every key. The design paragraph can quote that the GARCH-average input beats current sigma in every family and fund (`hedge_candidates.csv`). For GLD the test paths favour the runner-up by 0.009 (z 3.3), which the 2-SE rule on the training paths did not see (DECISIONS.md).
- T15: decide the minimum history per fund (GLD's early fits sit at the stationarity bound), every trading day or every fifth, whether the exercise rule and hedge parameters are refit each quarter, and whether the hedge target is rebuilt per refit date (pass `table_settings()`; about 8 s per fund) or the forward table is used as a stated approximation. For FHS residuals at a refit date, pass `params=` to `standardized_residual_set`.
  - Status: done in branch `t15-backtest` (Claude, AI notebook session 21, run by Wonjun Jo). `scripts/08_backtest.py`, `src/backtest_run.py`, `tests/test_backtest_script.py` (11 tests, about 9 s), `config.toml` `[backtest_run]`; five DECISIONS.md entries dated 2026-12-07, all proposed. Every fifth trading day after 756 returns (VTI 1,078 contracts, GLD 906, XLK 1,203, traded to 19 Nov 2025), quarterly refits with data to each refit date only (256 refits): GJR-GARCH-t, the exercise rule (LSMC, `x3_sigma`, 20,000 paths) and the lattice table (DTB3 at the refit date, the schedule as of then) are refitted; the hedge's family and k and w are T14's (in sample, labelled). Each contract also gets the model's predicted distribution of X from 1,000 paths, for the coverage numbers. Full-size run: 38 minutes and 0.42 GB on one core in Claude's workspace, every check passing; `target_settings = "quick"` cuts it to about 18 minutes. Results: mean X -2.48 (VTI), -1.37 (GLD), -3.55 (XLK), each above -P; hedging gains negative in every fund (the realized equity and gold premia); 8%, 6% and 2% of contracts below the model's 5% quantile.
    - What other tasks can call (`src.backtest_run`): `settings()`, `returns_upto(fund, R)`, `rate_at(R)`, `model_calendar(fund, R)`, `fit_params(fund, R)`, `build_table(fund, cal, r, q, which)`, `build_refit(fund, R, ...) -> Refit`, `predict_contract(refit, policy, cal, sigma0, r0, q, n, gen)`, `predictive_stats(W_model, W_real, P)`, `run_fund(fund, trade_dates, spec, S) -> FundRun`, `cash_growth_check(table, fund)`.
    - Number keys, per fund F: the template's `F.backtest.{n_contracts, mean_X, sd_X, model_sd_W, mean_payoff, mean_gains, mean_costs}` (block-bootstrap SEs; `model_sd_W` is `F.hedged.SD_W` with its SE), and `n_blocks`, `mean_C`, `mean_X_unhedged`, `sd_X_unhedged`, `model_mean_X`, `model_sd_W_avg`, `mean_X_minus_model`, `pct_below_q05`, `pct_above_q95`, `mean_pit`, `n_refits`; also `backtest.{step, block_len, refit_months, n_lsmc, n_predict}`. Tables: `backtest_{contracts, refits, summary, report, checks}.csv`; figure `backtest_X.png`.
    - Follow-ups:
      - T18: `08_evidence.tex` can print `backtest_report.csv` with `\outtable`, or keep its table of keys. Say that the hedge design is in sample, quote n_blocks next to every SE, and explain the gains column as the funds' realized premium over cash.
      - T16's stress windows (done separately in `09_book.py`) use the forward exercise rule and table; `src.backtest_run.run_fund` could rerun them with refitted rules and tables, which would also bracket the 2020 holder question.
- T16 book-hedge policy: penalize the vector of hedge errors e = H - Delta by e' P e, with P a scale times the covariance of the funds' one-day moves in dollars, charge c I_i on each fund's trade, and solve at each close by a few sweeps of coordinate descent, vectorized across paths (AGENTS.md, "The book"; 1116 Lecture pp. 31, 32 and 60). It can be written and tested on `book_paths` now; the scale is tuned on training paths once T14 fixes each fund's own hedge.
- T16: start at the marker in `scripts/09_book.py` from `joint["joint_model"]`. Use separate train and test streams (for example `rng("book", extra=1)` for training). Register `book.Pstar`, `book.L`, `book.SD_W`, `book.sum_Pstar` and `book.cov.*`; write `book_stress_report.csv` (2008, Feb to Mar 2020) through the T12 harness. Book hedge: the multi-asset no-trade region in AGENTS.md, "The book".
  - Status: done in branch `t16-book-hedge` (Claude, AI notebook session 22, run by Wonjun Jo; four DECISIONS.md entries dated 2026-12-07, all proposed). Full-size run: 7.6 minutes, 1.17 GB peak in Claude's workspace; every check passes.
    - Joint model: Student-t copula with each fund's t marginal (`[book] hedge_joint_model = "t_copula_t"`), chosen over the Gaussian on the 2021 to 2026 holdout by 33.7 log-likelihood points (Newey-West SE 10.5); nu 6.9 on the full history. The Gaussian copula and the common-date bootstrap are reported beside it. `joint_model` is unchanged so `book_paths()` keeps its tested default.
    - Base case and identity: `book.{Pstar, L, SD_W, E_W, E_C, sum_Pstar, gap}`, `book.cov.*`, `book.corrW.*`, `book.unhedged.*`; P*_book = sum P*_i + gamma sum Cov to 2e-15.
    - Book hedges: `src.book.BookBand` (P = kappa x covariance; loses to the base case, +0.19) and `AnchoredBookBand` (each fund's T14 band plus lam x correlation; chosen by the training rule, lam 0.5, -0.046 (0.005) on test paths). `book.hedge.*`, `book.hedge_cov.dL_vs_base`, `book.hedge_anchored.dL_vs_base`.
    - Stress windows: `book_stress_report.csv`; `book.stress.{2008, 2020}.{mean_X, worst_X, worst_pct}`.
    - What other tasks can call (`src.book`): `t_to_std_t`, `fit_t_copula_nu`, `t_copula_tail_dependence`, `t_copula_coexceedance`, `t_copula_model`, kind `"t_copula_t"`; `penalty_shape`, `solve_close`, `book_inputs`, `BookBand`, `AnchoredBookBand`, `band_half_width`, `hedge_target_inputs`.
    - Tables: `book_copula_choice`, `book_hedge_train`, `book_results` (full precision), `book_report` (printable), `book_checks`, `book_stress`, `book_stress_report`.
    - Follow-ups: T18 can fill `10_book.tex` from `book_report.csv` and `book_stress_report.csv`; the table's `\pv{book.Pstar}` and the cov rows have their keys. The 2020 stress window turns on the holder rule (no exercise at the trough; see DECISIONS.md): bracket it with a first-in-the-money or European holder before the limits section quotes it. The team decides on the t copula, on whether the anchored hedge may be reported as the book hedge, and on setting `joint_model` to match.
- T17: starting volatility up and down 25%, FHS, European exercise, distributions times 0.5 and 1.5, and the Monte Carlo error on P* - P. Proposed addition: a one-day gap larger than any in each fund's history (red-team question; item 5). On plain FHS paths `GarchAverageVol` assumes GJR-t persistence; refit the exercise rule on FHS `lsmc` paths.
  - Status: done in branch `t17-sensitivities` (Claude, AI notebook session 20; four DECISIONS.md entries dated 2026-12-07, all proposed). `scripts/10_sensitivities.py` reruns each fund's chosen hedge, without retuning, under:
    - starting volatility x 1.25 and x 0.75;
    - FHS, with matched persistence and plain, the exercise rule refitted on FHS paths;
    - European exercise;
    - distributions x 0.5 and x 1.5;
    - a one-day gap of 1.5 x the worst historical day at close 10.

    Every run but FHS shares the base run's innovations (paired SEs). The script cross-checks the SE of L by batch means and bootstrap, and stops at full size if a check fails. Full-size run: 4.5 minutes and 2.2 GB peak in Claude's workspace.
    - Number keys, per fund F:
      - `F.sens.{Pstar, dPstar}_{vol_up, vol_down, fhs, fhs_plain, european, gap}`, and for VTI and XLK `_{dist_half, dist_up}`, each with an SE (paired, or independent for FHS);
      - `F.sens.dPstar_fhs_rule` and `F.sens.dPstar_fhs_plain_rule`;
      - `F.sens.{sigma1_ann, worst_day_pct, gap_return_pct, mc_se_L_delta, mc_se_L_batch, mc_se_L_boot, L_z}`;
      - also `sens.{n_paths, n_paths_fhs_fit, vol_scale_up, vol_scale_down, gap_close}`.
    - Tables (each with a `_quick` twin):
      - `outputs/tables/sensitivities.csv`: every run at full precision, with the unhedged book, option value, exercise shares, clamp share and bad draws;
      - `sensitivities_<fund>_report.csv`: printable, no commas in cells;
      - `sensitivities_mc_error.csv`;
      - `sensitivities_checks.csv`.
    - Figure: `outputs/figures/sensitivities.png`, P* per run with 2-SE bars against P, per fund.
    - What other tasks can call: `src.sensitivities` (`paired_diff`, `independent_diff`, `batch_means_se_L`, `bootstrap_se_L`, `worst_day`, `simulate_paths_with_gap`).
    - Follow-ups for T18:
      - `09_limits.tex`'s table has every key it uses. It can also quote `F.sens.Pstar_fhs_plain`, `F.sens.Pstar_gap` with `F.sens.gap_return_pct`, and `F.sens.L_z` for "could Monte Carlo error flip the verdict".
      - `\outtable{sensitivities_<fund>_report}{...}` prints the per-fund table. The figure can go next to the limits table.
      - The FHS row's caption should say which variant it is, once the team chooses (open decision). The rule was refitted for FHS and kept frozen elsewhere.
      - The gap row is a conditional stress, not a model probability; say so where it is quoted.
      - The base P* must equal `F.hedged.Pstar`. The script checks this, so rerun 10 after any rerun of 06 or 07.
    - Not done: retuning the hedge under each change; refitting the exercise rule for the volatility and distribution runs; c and gamma sensitivities for the advice section (AGENTS.md lists them).
- T18 part 1: the `\todo` notes in `02_data.tex` and `03_model.tex` and the AI-use statement need only numbers already registered (data checks, GARCH fits, holdout, distribution schedule) and the notebook. Write the model-risk paragraph once the FHS variant is chosen.
- T18 part 2: the rest of the 26 `\todo` notes in the report and the 19 in the deck; the AI-use statement; "Expected runtime" in DECISIONS.md; `run_all.py --clean`, then `report/build.py --final` on a Mac with MacTeX; upload naming all three members.

### Decisions still open, and what each blocks

- Wonjun Jo confirmed every entry written up to 7 Dec 2026 (DECISIONS.md, "Team decisions on the open items").
- Ishaan Agrawal confirmed the three entries from 8 Dec (steps 1, 2 and 5) on 8 Dec 2026. No entry is pending.

### Smaller items not on a task

- `src.data_io.load_raw_csv` fails its cutoff assertion when a cutoff falls before a file's first row (T3 follow-up from T10). T15 should not hit it with three years of minimum history. Optional.
- `build_target`'s defaults (I_lo 0.25 K, 300 levels) are too narrow above about 5% a day, and below I_lo the table uses the deep in-the-money limit at every volatility. Pass `table_settings()` when building a table.

## Merge order

Merge T1 first, since T11, T12 and every later script call the engine. Then T3, T5 and T2, then T7, T6 and T4. A branch that needs an unmerged module codes against `src/interfaces.py` and rebases once it lands. Wave 2b is one pull request (`t2-t5-t16-prework`); merge it before starting T13.
