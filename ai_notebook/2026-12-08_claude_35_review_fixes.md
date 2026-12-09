# 2026-12-08, Claude (Opus 5.5), session 35: mock grading and review fixes

- Run by: Wonjun Jo, in the team's Claude project, with the repository folder on his computer connected. Same chat as sessions 6, 8, 19 and 23. Work done in Claude's cloud workspace on a clone of `main` at pull request #36, delivered to branch `review-fixes` on his computer.
- Prompts (summary):
  - "Grade our entire project. Use the rubric attached above and make sure our project code answers all questions in the assignment. If you were our TA, what grade would you give us? Give us actionable feedback."
  - "Based on the feedback you gave me, implement the necessary fixes in both the write up or code that would address these weaknesses."
- The grade: A- (about 91/100). Every handout item is answered. Weak points, each a fix below:
  1. The past-contract test never said whether history supports the verdicts.
  2. The recommendation leaned on Monte Carlo error when model inputs are what move the verdicts.
  3. The headline FHS variant was argued from convenience, with a one-step holdout that cannot separate variance persistence.
  4. No estimation-window or parameter-uncertainty rows.
  5. The hedges not tried were not named.
  6. A check that each member's contribution is stated in the appendix (it was; one sentence added on this session).
- What Claude did:
  - Regenerated the lattice and exercise-rule caches in its workspace from `main` (scripts 02 and 06; numbers equal the committed ones to 1e-13), then restored the committed tables.
  - `scripts/13_backtest_objective.py` (fix 1): realized L = -mean(W) + (gamma/2) Var(W) on 08's contracts, hedged, unhedged and without the realized premia, with block-bootstrap SEs. Realized L hedged: VTI -0.39 (0.36), GLD -1.43 (0.35), XLK -2.51 (0.37); XLK's model prediction at those dates -2.39. Hedged minus unhedged is within about 1.6 SE of zero for every fund.
  - `scripts/14_variance_horizon.py` (fix 3): 21-, 63- and 126-day variance forecasts on the 2021-2026 holdout under GJR-GARCH-t's expected variance path and the plain FHS variant's. Over 126 days VTI's plain-FHS bias is -0.40 (0.09) against +0.06 (0.17) for GJR-t; XLK's lies between (+0.15 (0.11) and -0.15 (0.08)); QLIKE separates neither by two SE.
  - `scripts/15_param_sensitivities.py` (fix 4): P* under the 10-year fits (and XLK from 2003) and under 40 block-bootstrap refits per fund. SD of P* across refits 0.35, 0.35 and 0.80; the verdict turns in 2.5%, 5% and 41% of refits (centred). XLK's from-2003 fit gives 5.24, below its premium.
  - Report text: recommendation and Table 1 (new column "Verdict turns if"), Section 4 (FHS argued from the new test, Table 4), Section 6 (hedges not built, bound on what a better hedge saves), Section 9 (new table scoring past contracts by L), Section 10 (window and estimation-error rows and paragraph), appendix (one sentence). Deck slides 2, 6 and 7.
  - Four DECISIONS.md entries dated 2026-12-08, all proposed; TASKS.md (step 6b), AGENTS.md status, the runtime line in DECISIONS.md, `config.toml` sections `[backtest_objective]`, `[variance_horizon]`, `[param_sensitivity]`; `tests/test_review_fixes.py` (6 tests).
- How it was checked:
  - `tests/test_review_fixes.py`: each statistic of script 13 against hand formulas and a premium shift; script 14's horizon sum against the recursion, QLIKE's minimum, kappa = 1/2 for symmetric shocks. Full suite: 466 passed, 1 skipped.
  - `report/build.py --final` builds with no missing key and no `\todo`; every changed report page and deck slide was rendered and read back. Overfull boxes in the sections Claude edited were fixed; one on a deck slide Claude did not touch (0.44 pt) and one in the appendix's existing text (21 pt) remain.
- Errors found and corrected during the session:
  - The first design for parameter uncertainty moved beta alone by two robust SEs; alpha and beta are strongly correlated, so beta + 2 SE pushed every fund's persistence past 1. Replaced by block-bootstrap refits.
  - The first run of script 15 reported XLK's verdict turning in 74% of refits. The refits' persistence sat below the full-sample fit's (block joins shorten volatility clusters), so their P* was shifted down (-0.59 for XLK). Claude centred the refits on the base for the range and the flip share (41%) and registered the uncentred figures and the shift beside them.
  - Claude first wrote, in the limits paragraph, number keys that no script registers and a comparison with the starting-volatility rows it had not checked; both were removed before the build.
  - Claude referred to this entry as number 24 in the appendix; the notebook had reached 34, so it is 35.
- Decisions overruled: none. The four new DECISIONS.md entries are proposals for a team member to confirm.
- Content check of the PDFs, later the same evening (Wonjun asked Claude to make sure the report and deck carry the correct content): the committed PDFs match a fresh `--final` build from `main` line for line; all 990 registered numbers agree across the per-script registries, `numbers.csv` and the report's macros; every verdict claim was checked against its number. Two errors from this session were found and fixed on branch `fix-xlk-window`: XLK's 10-year fit puts P* at 6.424 (0.017), level with its 6.43 premium, which Table 1 and Section 10 did not say; and the share of VTI refits that turn the verdict, 1 of 40 or 2.5%, printed as "2%" because of a zero-decimal format (now one decimal; script 15 rerun, every value unchanged).
