# 2026-12-07, Claude (Opus 5.5), session 21: T15 past-contract test, out of sample

- Run by: Wonjun Jo, in the team's Claude project. A Claude agent launched by his lead Claude agent (sessions 19 to 22), working in a copy of `main` (T1 to T14 merged) at `/home/claude/w15`, in parallel with the T16 and T17 agents. Full transcript in the project's chat history.
- Prompt (summary): implement T15 as `TASKS.md` and `AGENTS.md` ("Past-contract test (item 4)") describe it, with the choices the user had agreed for the lead to pass on, all proposed for the team to confirm: DTB3 as the historical short rate, T12's five entries as proposed, at least three years of returns before the first trade date, trade dates every fifth trading day, quarterly refits of GJR-GARCH-t and the exercise rule (LSMC on a smaller fitting set) with data to each refit date only, the hedge built from T14's chosen spec with the refit parameters, the hedge's family and k and w kept from T14 and labelled in sample, and a measured choice between rebuilding the lattice table per refit and the forward table. Compute was shared with two other agents, so only quick runs and small samples were allowed; the lead runs the full-size script.
- Sources read before coding: `AGENTS.md`, `TASKS.md` (T12, T13, T14 follow-ups), `report/README.md`, `report/sections/08_evidence.tex`, the DECISIONS.md entries for T12, T13 and T14, `src/backtest.py`, `tests/test_backtest.py`, `scripts/07_hedge_selection.py`, and the APIs of `src.models`, `src.exercise`, `src.lattice`, `src.distributions`, `src.policies`, `src.hedge_choice`, `src.simulate`, `src.engine`, `src.data`.
- Output (not committed; the lead merges):
  - `src/backtest_run.py`: refits at a quarter end with data loaded with `cutoff=R` and asserted (`returns_upto`, `fit_params`, `rate_at`, `model_calendar`, `build_refit`), the model's predicted distribution of X for each past contract (`predict_contract`, `predictive_stats`), one fund's run (`run_fund`) and an independent DTB3 cash-growth check.
  - `scripts/08_backtest.py`: registers `F.backtest.{n_contracts, mean_X, sd_X, model_sd_W, mean_payoff, mean_gains, mean_costs}` and further keys, writes `backtest_contracts`, `backtest_refits`, `backtest_summary`, `backtest_report`, `backtest_checks` and `backtest_X.png`, and stops at full size if a check fails.
  - `tests/test_backtest_script.py` (11 tests, about 9 s); `config.toml` `[backtest_run]`; `HANDOFF_T15.md` with the proposed DECISIONS.md entries and the TASKS.md and AGENTS.md lines.
- Measurements that drove choices (exploratory, not saved as outputs):
  - Lattice table at one refit (VTI, 29 Jun 2012, DTB3 0.09%): 7.8 s at the `[lattice]` settings, 1.9 s at `[lattice.quick]`. The forward table's delta differs from the refit table's by up to 0.13; the quick table's by at most 0.010.
  - Realized X on three refit groups with the same exercise rule, refit table at full settings as the reference: the forward table moves X by 0.66 on average (VTI, Q3 2012), 0.45 (XLK, Q1 2020) and 0.41 (GLD, Q2 2013), up to 1.23; the quick table by 0.009, 0.024 and 0.027, up to 0.087. Hence the per-refit table at full settings, with the quick table as the stated fallback.
  - Per refit: GJR-GARCH-t fit 0.13 to 0.22 s, LSMC on 20,000 paths 0.73 s; per contract, 1,000 model paths 0.1 s.
- Checks:
  - Quick run (`P3_QUICK=1`, trade dates in 2008 only, 51 contracts per fund, quick hedge choice): every pass/fail check passes; the run takes 33 s and 222 MB.
  - `tests/test_backtest_script.py`: 11 pass. Full suite: 393 passed, 1 skipped, in 58 s.
  - The quick figure was viewed.
- Errors found during the session:
  - The first quick run stopped on GLD: its fits to 2007 and 2008 sit on the constraint alpha + asym >= 0, and SLSQP meets it only to about 3.5e-10, which the simulator refuses. Fix: project a shortfall below 1e-8 onto the constraint and flag it (`asym_projected`); a larger one raises. The same fits sit at the stationarity bound, as T12 found.
  - `settings()` first dropped the per-fund `min_history_days` table along with the quick subtable; fixed before any run used it.
  - Two of Claude's own tests were wrong and were fixed: a monkeypatched fit used `and` on a Series, and a check asked for a positive payoff SE on July 2012 contracts that all expired worthless.
- Decisions for the team (`HANDOFF_T15.md`): the run design and its in-sample part, the per-refit exercise rule on 20,000 paths, the per-refit lattice table, the model's predicted distribution per contract, GLD's fits on the bound and the minimum history.

## Full-size run, by the lead agent

- The lead agent reviewed the code and ran `scripts/08_backtest.py` at full size in its own workspace (Python 3.13, with the committed fits and the 02, 06 and 07 outputs): 38 minutes, 0.42 GB peak, every check passing. 256 refits, 3,187 contracts.
- Results: mean X -2.48 (block SE 0.29, 21.6 blocks) for VTI, -1.37 (0.27, 18.1) for GLD and -3.55 (0.30, 24.1) for XLK, each above -P. Hedging gains -1.08, -0.75 and -1.92: the realized equity and gold premia. Below the model's 5% quantile: 8.0%, 5.7% and 1.8% of contracts.
- The full run found refits at the stationarity bound that the quick run (2008 only) could not: GLD's from Sep 2011 to Mar 2012 and XLK's from Mar 2005 to Jun 2006 (three XLK fits not converged). The lead agent added them to the DECISIONS.md entry on parameter bounds.
- The lead agent filled the full-size numbers into the handoff text, merged it into DECISIONS.md, TASKS.md and AGENTS.md, and corrected the agent's guess that Ishaan Agrawal ran the session.

