# 2026-12-05, Claude (Opus 5.5), session 1: AGENTS.md

- Run by: Ishaan Agrawal, in the team's Claude project "Financial Engineering Project #3". Full transcript in that project's chat history.
- Prompt (summary): read the handout (`hedging_brief.pdf`) and the syllabus and write a context file for agents and team members.
- Output: `AGENTS.md` (contract and account notation, objective and identities to test against, required outputs, a working plan with defaults and alternatives, data facts, trading calendar, repository layout, open questions, schedule, expected red-team questions). Committed by Ishaan Agrawal as e91d7fe.
- Checks:
  - Trading calendar for the contract window counted by script from the NYSE 2026-2028 holiday list: N = 251 trading days after 19 Nov 2026, ending 19 Nov 2027, and u_N = 365/365 = 1, matching the handout. Rechecked in session 2 by `tests/test_config.py::test_calendar_gives_N_and_uN`.
  - Split history: VTI 2-for-1 in June 2008 (InvestmentNews) and XLK 2-for-1 in December 2025 (State Street press release on Business Wire), checked against the cited sources.
- Errors found or decisions overruled: none recorded.
- Decisions: none. Everything in the working plan is a proposal until a team member logs it in DECISIONS.md.
