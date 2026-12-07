# 2026-12-07, Claude (Opus 5.5), session 12: T11 constant-volatility run and identity tests

- Tool and model: Claude Opus 5.5, an agent started from Ishaan Agrawal's Claude session, which was orchestrating T10, T11 and T12 in parallel, each in its own git worktree. Full transcript in that session's history.
- Prompt (summary): build T11 on branch `t11-baseline-gbm` from `main` at e2cbe22. Run the unhedged book and daily delta through the engine at constant volatility, check the identities in AGENTS.md (mean discounted gains zero, the E[W] identity, L = P* - P, the unhedged identities, lattice against Monte Carlo for European and American values) in a script and in fast tests, pick and log the constant volatility, use T10's distribution schedule when its module is present and a zero schedule otherwise, and report anything wrong in the engine, policies or exercise rules without editing them.
- Output, on branch `t11-baseline-gbm`:
  - `scripts/05_baseline_gbm.py`: per fund, 200,000 `test` paths at one constant daily volatility; unhedged and daily delta under the lattice's exact rule and under European exercise; a summary table, a checks table (81 checks, 3 rows reported without pass or fail) and a volatility table; 58 registered numbers. The script stops if a check fails.
  - `tests/test_identities.py`: 39 tests, about 12 s.
  - `config.toml` `[baseline]`; two DECISIONS.md entries; the T11 status in TASKS.md.
- Sources read: AGENTS.md (contract, identities, plan, conventions), TASKS.md, `src/interfaces.py`, `src/config.py`, `src/runlog.py`, and the modules called (`engine`, `simulate`, `lattice`, `exercise`, `policies`, `models`); the existing tests for each; the T2, T5, T6 and T7 entries in DECISIONS.md.

## Choices

- Volatility: each fund's GJR-GARCH-t long-run volatility, sqrt(omega / (1 - alpha - asym/2 - beta)), the default the orchestrator proposed. VTI 16.8%, GLD 24.1%, XLK 27.6% a year. Reported alongside: sigma1 at 19 Nov 2026 (28.1%, 24.9%, 47.2%) and the GARCH forecast average over the contract from sigma1 (19.8%, 24.6%, 39.1%), in `outputs/tables/baseline_gbm_vol.csv`. The last is the closest constant-volatility match to the GARCH run and is selectable in `config.toml`.
- `build_target` with a single volatility works: `LatticeTarget._lookup` has a branch for a one-point volatility grid, and the table's delta matches `solve_lattice(...).delta` to about 4e-5 at I = 80 to 110.
- Both rules on the same paths. The daily delta under European exercise reads the European lattice's delta.
- Checks table columns: value, SE, reference, z, tolerance, criterion, result (pass, fail or reported) and a note. The paired difference in L between daily delta and no hedge has no pass criterion, since a hedge can cost more than the risk it removes (it does for VTI).

## Checks

- Full run (200,000 paths per fund, zero distribution schedule, Python 3.13): all 81 checks pass in about 30 s with a peak of about 2 GB.
  - Mean discounted gains of daily delta: z between -1.15 and 1.83 over the three funds and two rules.
  - Exact identities: largest gap 7e-14.
  - Lattice against Monte Carlo: largest |z| is 1.94 (GLD, European). Grid error of the lattice below 1.4e-5.
  - No simulator draw was bad or redrawn.
- Tests: margins at the chosen seeds, with 60,000 paths per schedule:
  - mean gains z within 1.3 of zero for daily delta, a fixed band and a constant hedge;
  - lattice against Monte Carlo z within 1.6;
  - power: leaving the distributions out of the account moves mean gains by 15 SE; an account that earns no interest by 31 to 32 SE; a lattice without the distributions misses the Monte Carlo European value by 14 SE.
- Full suite: 253 passed, 1 skipped (`python3 -m pytest -q`, about 50 s). `python3 run_all.py --quick --no-tests` ran every script.
- The T10 import fallback was checked both ways with a stub module: a present `src.distributions` is used, and a missing dependency inside it is re-raised rather than treated as a missing T10.

### Lattice step against simulator step (exploratory)

The lattice's step is lognormal; T5 simulates the gross return 1 + sigma z. Both have the same conditional mean. To size the difference, I stepped both forms on the same normal draws (400,000 paths, zero distributions, European knock-out, K = 85, each fund's barrier) and compared the mean discounted payoffs. Paired differences (gross-return minus lognormal): 0.0011 (SE 0.0001) at 1.06% a day, 0.0021 (0.0004) at 1.52%, 0.0023 (0.0006) at 1.74%, and -0.0017 (0.0022) at 2.97%. The Monte Carlo SEs in the full run are 0.006 to 0.016, so the step form does not affect the checks. `tests/test_identities.py::test_lattice_and_simulator_step_forms_agree` keeps a version of this comparison: VTI's contract at 1.2% a day with the four-ex-date schedule, 100,000 paired paths, gap 0.0010 (SE 0.0004), asserted below 0.005.

## Results worth passing on

- Daily delta at constant volatility costs a lot: discounted E[C] of 1.16 (VTI), 1.48 (GLD) and 1.64 (XLK) per contract, more than VTI's American value of 0.87. Its SD(W) of 1.0 to 1.2 is mostly the spread of those costs (SD of discounted costs 0.98 to 1.10, against 0.21 to 0.41 for gains minus discounted payoff). For VTI, daily delta has a higher L than no hedge (+0.615, paired SE 0.010). This supports T14's search over bands.
- On 20,000 exploratory VTI paths, the costs came mostly from trades during the life (1.07 of 1.18). The unwind at tau averaged 0.37 on early-exercised paths, where the hedge is near -1 unit at exercise.
- The engine, policies and exercise rules behaved as documented. Nothing to report as wrong.

## Errors found and corrected during the session

- The first checks table stored pass or fail as booleans with `pd.NA` for the reported rows, which made the failure filter ambiguous. Replaced with a `result` column holding pass, fail or reported.
- The first number descriptions said "lattice exercise rule" for the European keys. Rewritten per key.
- The unhedged rows showed -0.0 for the gains term of the P* split. Fixed.
- In this workspace (Python 3.13), `run_all.py --quick` rewrote tracked outputs of `01_check_data` and `03_fit_returns` (their tables and figures carry no `_quick` suffix), with last-digit differences. They were restored with `git checkout` and are not in the commits. The full run read the committed `garch_fits.csv` (its hash is in the run record).

## Decisions left for the team

- Confirm the long-run volatility for this run, or switch to `term_avg` for a closer match to the GARCH run (DECISIONS.md, 2026-12-07).
- Open question 5 (which E[C] the report shows) is still open; both are in the table and registered for daily delta.
- Rerun `scripts/05_baseline_gbm.py` after T10 merges, so the committed outputs use its distribution schedule.
