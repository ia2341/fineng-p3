# 2026-12-05, Claude (Opus 5.5), session 2: work plan and repository setup

- Run by: Ishaan Agrawal, in the team's Claude project, with the repository folder on his computer connected to the session. Full transcript in that project's chat history.

## Prompt 1: order of the next steps

- Prompt (summary): what are the next steps, and in what order, to complete the project.
- Output: a 13-step plan by day, Sat 5 Dec to Wed 9 Dec. The critical path runs data, return model, exercise rule, hedge selection, book and sensitivities, then report. Repository setup, the account engine, a constant-volatility end-to-end baseline and the past-contract test harness can be built by other members in parallel.
- Checks: the plan follows the handout's deliverables (sections 6 and 7) and `AGENTS.md`. Nothing in it is a result.
- Decisions: the team chose Python; members are Wonjun Jo, Shaurik Deshpande and Ishaan Agrawal. Lecture slides and the course DP code (`course_kit/`) were added to the project and the folder.

## Prompt 2: set up the repository (step 2 of the plan)

- Prompt (summary): set up the repository yourself.
- Output:
  - Moved the four downloaded files (`VTI.csv`, `GLD.csv`, `XLK.csv`, `DTB3.csv`) unchanged from `data/` to `data/raw/` and recorded their SHA-256 in `config.toml` and `data/raw/SOURCES.md`.
  - Wrote `config.toml`, `requirements.txt`, `.gitignore`, `run_all.py`, `src/config.py`, `src/runlog.py`, `src/data_io.py`, `scripts/00_verify_raw.py`, `scripts/99_collect_numbers.py`, `scripts/_template.py`, tests, `DECISIONS.md`, this notebook folder, and an updated `README.md` and `AGENTS.md`.
- Checks:
  - SHA-256 of each raw file computed on Ishaan's computer and again on the copy in Claude's workspace; they match.
  - `python -m pytest -q tests` and `python run_all.py` ran in Claude's cloud workspace (Python 3.13, numpy 2.5.3, pandas 3.0.5), not the pinned 3.12 environment. A team member should rerun both after installing `requirements.txt`.
  - The `Close` on 19 Nov 2026 equals the handout's S_0 for VTI, GLD and XLK.
- Findings for the team:
  - The Yahoo price CSVs contain no distributions. Step 3 needs one dividend file per fund.
  - `DTB3.csv` has 802 blank rows on bond-market holidays and is on a discount basis.
  - `Close` equals `Adj Close` on every GLD row, consistent with no distributions.
- Errors found or decisions overruled: none.
- Decisions proposed: TOML instead of YAML for the settings file (pending team confirmation). See DECISIONS.md, 2026-12-05 entries.

## Prompt 3: what is left, in order

- Prompt (summary): list the remaining work in order.
- Output: the remaining steps 3 to 13 by day, the team inputs each step waits on, and a split into three work streams. No results.
- Checks: confirmed from the repository that the scaffold was committed (c5be31d) and rebuilt on Ishaan's Mac with Python 3.12.4 and the pinned versions (`outputs/runs/00_verify_raw_run.json`).

## Prompt 4: parallel task list

- Prompt (summary): list tasks teammates can take one at a time and push without blocking each other.
- Output:
  - `TASKS.md`: a task board in three waves, with priorities, the files each task owns, its inputs and done criteria, branch and merge rules, reserved script numbers and a merge order.
  - `src/interfaces.py`: shared dataclasses and protocols (`ContractCalendar`, `Paths`, `Ending`, `AccountResult`, `GarchParams`, `HedgeTarget`, `Policy`, `ExerciseRule`). It fixes shapes (time first, as in `course_kit/lsm`), units (volatility per trading day) and signs (`opt_delta` of the long put, so the delta hedge is `H = opt_delta`).
  - `tests/test_interfaces.py`.
  - Updates to `AGENTS.md`.
- Checks: 35 tests pass in Claude's workspace (Python 3.13). The interface choices are proposals for the team to confirm.
- Errors found or decisions overruled: none.
