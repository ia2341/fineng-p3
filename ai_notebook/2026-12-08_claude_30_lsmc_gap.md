# 2026-12-08, Claude (Opus 5.5), session 30: wording of the LSMC rule's gap to the exact rule

- Run by: Ishaan Agrawal, in the team's Claude project. His lead Claude agent gave this task to a Claude sub-agent working in its own git worktree (`/home/claude/wt/lsmcgap`, branch `fix-lsmc-gap-wording`, from `main` at a1f38a3).
- Tool and model: Claude Opus 5.5, a sub-agent orchestrated by Claude for Ishaan Agrawal.
- Prompt (summary): make every statement in the repository about how close the frozen LSMC exercise rule comes to the lattice's exact rule match the numbers. Earlier text said the LSMC rule is "within its error" of the exact rule, from T7's single check (LSMC within 1.06 SE of the lattice's American value, one GLD configuration, 100,000 paths). T13's larger check, at each fund's GJR-GARCH-t forecast average volatility on 200,000 paths, finds a paired gap of 0.005 (VTI, SE 0.002), 0.009 (GLD, 0.003) and 0.016 (XLK, 0.005), or 0.33%, 0.35% and 0.27% of the lattice value: small, but 2.7 to 3.2 SE from zero. Edit only AGENTS.md, `report/sections/04_exercise.tex`, `08_evidence.tex`, DECISIONS.md prose (not the number map, not the T15 past-contract entry) and this entry; no analysis scripts. Build, commit, push and open a pull request; do not merge.
- Sources read: AGENTS.md in full; `04_exercise.tex` and `08_evidence.tex` in full; DECISIONS.md entries for T2 (lattice), T7 (exercise rules) and T13 (the constant-volatility gap); `outputs/numbers.csv` rows for `F.exercise.cv_gap` and `cv_gap_pct`; `report/macros.tex` (`\pv`, `\pn`, `\pse`); tropes.md.

## Places found and what was done

Search: `grep -rn -i -E "within (its|their|the) (error|standard error|SE)|within [0-9.]+ SE|exact rule|lattice's (exact|American)|lower bound"` over AGENTS.md, DECISIONS.md, TASKS.md, report/, slides/ and ai_notebook/, each hit read in context.

Changed:
- AGENTS.md, "Course conventions", bullet "An LSMC value is a lower bound". Before: "T7 put LSMC within 1.06 SE of the lattice's exact rule at constant volatility". That misstated T7's test (it compared LSMC with the lattice's American value) and read as the current evidence. After: T7's result stated as its own check (lattice's American value, one GLD configuration, 100,000 paths), followed by T13's result (exact rule worth 0.27% to 0.35% of the value more than the frozen LSMC rule, small but about 3 paired SE from zero, so the gap is real), with the pointer to the T13 entry. "Report the gap in the limits section" kept.
- AGENTS.md, Status, T13 line. It already gave 0.27% to 0.35%; added "2.7 to 3.2 paired SE from zero" so the line does not read as noise.
- `report/sections/04_exercise.tex`, paragraph after the early-exercise premium. The gap was quoted with `\pv` but the text did not say whether it was distinguishable from zero. Added "(paired standard errors)" after the percentages and one sentence: the gap is small next to the value, yet each fund's is more than two standard errors from zero, so the model holder falls short of the best one by a real amount and Monte Carlo noise does not explain it. No digits typed; "more than two standard errors" stays true while each z stays above 2 (now 2.7, 2.9, 3.2).
- `report/sections/08_evidence.tex`, machinery checks. The gap was given with its SE; added "a small shortfall but more than two standard errors from zero in each fund", consistent with Section 5.

Left as is:
- DECISIONS.md, T7 entry (around lines 1054 to 1055): T7's own record of its check (1.06 SE against the lattice's American value; gap 0.0001, paired SE 0.0035, on its configuration). Correct as a record.
- DECISIONS.md, T2 entry status (around line 940): "LSMC matched the lattice within 1.06 SE at constant volatility (T7)". Attributed to T7 and about the value against the lattice's American value, which T13 also finds within 3 SE plus grid error; it does not claim the rules match. Not changed.
- DECISIONS.md, T13 entry (around lines 1415 to 1422) and line 1063 (a feasible rule's value is a lower bound): correct.
- DECISIONS.md number map rows for `cv_gap`, `cv_gap_pct`, `cv_value_lattice_rule`, `gbm.value_american_mc`: generated, correct.
- TASKS.md lines 165, 202, 230, 298: T7's own check, the lower-bound statement, T11's lattice-rule value check and T18's note. Correct, and outside this task's files.
- `report/sections/09_limits.tex` line 26 ("its value is a lower bound"): correct, and another agent is editing that file.
- `report/README.md` line 42: describes the key, correct.
- ai_notebook entries 08, 09, 18 and 27: session records, not rewritten. Entry 27 already flagged that the gap is 2.7 to 3.2 SE from zero.
- slides/: no hits.

## How it was checked

- z of each gap from `outputs/numbers.csv`: 0.00513 / 0.00192 = 2.67 (VTI), 0.00862 / 0.00293 = 2.94 (GLD), 0.01548 / 0.00491 = 3.15 (XLK).
- `python3 report/build.py` builds `report/report.pdf`; `report/generated/missing_keys.txt` is empty; no overfull box from either section in `report/report.log`.
- Pages 5 (Section 5) and 9 (Section 9.1) read back as images: the new sentences render with their numbers and no `??key??` placeholder.
- Reread against tropes.md and AGENTS.md "Writing style": no em-dash pauses, no "not X but Y" framing, no filler transitions.
