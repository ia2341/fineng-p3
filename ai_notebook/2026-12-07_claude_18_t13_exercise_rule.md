# 2026-12-07, Claude (Opus 5.5), session 18: T13, fit, choose and freeze the holder's exercise rule

- Tool and model: Claude Opus 5.5 in Ishaan Agrawal's Claude session (claude.ai project "Financial Engineering Project #3"), linked to his Mac. The Mac's Linux shell has Python 3.10 without scipy and no route to GitHub, so the work ran in Claude's cloud workspace on a fresh clone of `main` at dd19a94, branch `t13-exercise-rule`, with Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5 and matplotlib 3.11.2 (`requirements.txt` pins the 3.12 versions; sessions 11 to 17 used this same interpreter). Full transcript in that session's history.
- Prompt (summary): "Go ahead and do the work for T13 for this project repo as dictated in the AGENTS.md file. Create the change in a feature branch and create a PR for this change."
- Sources read before coding: `AGENTS.md` in full (the project copy and the newer repository copy); `TASKS.md` (T7, T10, T11, T12, wave 2b, wave 3); the DECISIONS.md entries on the holder's exercise rule, the LSMC implementation, the volatility in the LSMC basis, the number keys, T11's two entries and the lattice reference values; `report/README.md` and `report/sections/04_exercise.tex`; `src/exercise.py`, `src/simulate.py`, `src/interfaces.py`, `src/config.py`, `src/runlog.py`, `src/lattice.py` (`table_settings`, `cache_path`), `src/policies.GarchAverageVol`, `src/models.load_garch_params`, `scripts/_template.py`, `scripts/05_baseline_gbm.py`, `scripts/11_lattice_checks.py`, `run_all.py`, `scripts/99_collect_numbers.py`, `tests/test_exercise.py`; `tropes.md` (Claude project) for the prose.

## Output, on branch `t13-exercise-rule`

- `scripts/06_exercise_rule.py` (new). Per fund: fits `x3` and `x3_sigma` on the `lsmc` GJR-GARCH-t paths and on nested subsets (fit-size check); values every fit on 200,000 selection paths (`rng("train", fund, extra=1301)`) and keeps the basis worth more; saves the frozen rule to `outputs/cache/06_exercise_rule_<fund>.npz` and its coefficients to a table; values the frozen rule, the other basis, European exercise and the lattice's constant-volatility rule on the 200,000 `test` paths with paired differences and ending shares; checks LSMC against the lattice's exact rule at constant volatility; writes a model-gap table of European values under simpler versions of the fitted model; draws the exercise boundary. Seven tables, one figure, 78 registered numbers; stops if a check fails.
- `config.toml`: a new `[exercise]` section, and `[simulation] n_paths.lsmc` from 50,000 to 200,000.
- `src/exercise.py`, additive only: `frozen_rule_path(fund, quick=None)` and `load_frozen_rule(fund, quick=None)`. No existing function changed.
- `tests/test_exercise.py`: two new tests (round trip, guards against another fund's or another barrier's file, file names); 16 in the file, about 7 s.
- Four DECISIONS.md entries dated 2026-12-07, all proposed. Status updates in `AGENTS.md`, `TASKS.md` and `report/README.md`.
- Committed outputs from a full-size run of 06 and 99 on the final code: the `exercise_*` tables, `exercise_boundary.png`, `outputs/numbers/06_exercise_rule.csv`, the run record, and the regenerated `outputs/numbers.csv`, `report/numbers.tex` and the number table in DECISIONS.md.

## Results (full size)

- `x3_sigma` wins for every fund on the selection paths: by 0.054 (VTI, z 8.0), 0.033 (GLD, z 8.0) and 0.149 (XLK, z 11.9).
- Test paths: frozen rule 1.697 (SE 0.013), 1.710 (0.010), 4.627 (0.025); European 1.625, 1.662, 4.495; early-exercise premium 0.072, 0.048, 0.132 (paired SEs 0.005 to 0.012).
- Constant-volatility check at the forecast average volatility: LSMC gives up 0.005, 0.009 and 0.016 against the exact rule (0.33%, 0.35%, 0.27% of the value); all Monte Carlo values within 3 SE plus grid error of the lattice.
- Under GJR-GARCH-t the put is worth 30% (GLD) and 19% (XLK) less than the constant-volatility lattice at the forecast average volatility.

## How each output was checked

- Every check in `outputs/tables/exercise_checks.csv` passes at full size: constant-volatility Monte Carlo values of the exact rule, LSMC and European exercise against the lattice; LSMC not above the exact rule beyond noise; the frozen rule above European exercise on the test paths (z 9 to 11); the rule loaded from the cache gives the same tau and exercise flags as the rule in memory.
- Two full runs, before and after a change to the figure code only, printed identical values.
- A script compared every value and SE of the 06 keys that come from a table (values, selection, fit size, model gap) with that table, found no mismatch, and found the merged `outputs/numbers.csv` equal to the script's own registry; the four ending shares sum to 100% for each fund. `report/build.py --no-latex` lists 86 missing keys, down from 95; none of them is an `F.exercise` key.
- Every claim in the DECISIONS.md entries was checked against the tables before commit (below, one sentence was wrong and was fixed).
- `python3 -m pytest -q`: 353 passed, 1 skipped (43 s). `python3 run_all.py --quick --no-tests`: finished in 75 s.

## Exploratory runs (not saved)

- A first pass with 50,000 fitting and 50,000 valuation paths per fund, to time the stages and see the order of the values.
- The gap between the lattice and the GARCH values, by variant of the model (constant, GJR-t, symmetric, normal, both), with and without the knock-out. This became stage 5 of the script.
- Fit size: `x3_sigma` and `x3` fitted on 25,000 to 200,000 paths and valued on 200,000; then 400,000 paths and a second 200,000-path fit against the frozen rule (numbers in the DECISIONS.md entry on fitting paths).

## Errors found and corrected during the session

- `F.exercise.dvalue_sigma_basis` first read the chosen rule's difference with itself (zero). Found in review before the full run; it now reads the other basis's row.
- The first figure put direct labels at fixed points on each line; they collided where the boundaries meet. The volatility levels moved to each panel's title.
- A draft DECISIONS.md sentence said the exact rule's exercise level drops to about 20 just before VTI's ex-dates. The boundary table shows the exact rule does not exercise above 0.2 K at all in the two to four closes before each ex-date, and that the frozen rule holds only on close 20. The entry now says that.
- A draft explanation of VTI's large early-exercise premium under GJR-GARCH-t was not tested; the entry now says the cause was not isolated.
- `run_all.py --quick` rewrote tracked outputs of 01 and 03 with last-digit differences, as sessions 11 to 15 also saw. Restored with `git checkout`; every `*_quick` file deleted. Not in this branch.

## Found in other modules (not changed)

- The lattice delta T14 will read is built at constant volatility, and the option's value under GJR-GARCH-t differs from the lattice's by up to 30%. The delta's bias under the reported model is untested; T14's simulation scores whatever delta is used.
- An LSMC regression in I and sigma, fitted close by close, does not know the ex-date calendar. A feature such as "closes to the next ex-date" would let the rule wait before ex-dates as the exact rule does; it would need a new basis in `src/exercise.py`.

## Decisions left for the team

- The four DECISIONS.md entries dated 2026-12-07 for T13: the `x3_sigma` basis, 200,000 fitting paths, the constant-volatility gap and the model-gap table.
