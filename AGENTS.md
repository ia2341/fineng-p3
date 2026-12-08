# AGENTS.md

Context for AI agents and team members working on 15.456 Project 3, "Hedge the Put, Defend the Price" (MIT Sloan, Fall 2026). Read it in full before starting work. Update the Status section before you end a session, and record every decision in DECISIONS.md, not here.

## Status

Last updated: Mon 7 Dec 2026, by Claude (Opus 5.5), session 19 (T14: hedge selection per fund, in branch `t14-hedge-selection`, run by Wonjun Jo).

- Team: Wonjun Jo, Shaurik Deshpande, Ishaan Agrawal. Language: Python 3.12 (DECISIONS.md, 2026-12-05).
- Due: Wed 9 Dec 2026, 9:00 am. One Canvas upload, by any member, naming every team member. Some teams are called to present that afternoon.

### Done

- Merged on `main` (pull requests #1 to #13): scaffold; T1 calendar and account engine; T2 lattice; T3 data checks; T4 return models; T5 simulator; T6 hedge policies; T7 exercise rules; T8 report and deck templates; T9 lecture decks; T10 distribution schedule; T11 constant-volatility run; T12 past-contract harness; wave 2b. Each task's API and follow-ups are under it in `TASKS.md`.
- T13 (pull request #13, merged): `scripts/06_exercise_rule.py`. It fits both LSMC bases on 200,000 paths per fund (up from 50,000), chooses on 200,000 separate paths, freezes the rule to `outputs/cache/06_exercise_rule_<fund>.npz` and registers the report's `F.exercise.*` keys. Later scripts load the rule with `src.exercise.load_frozen_rule(fund)`.
- Merged with wave 2b (pull request #11 from `t2-t5-t16-prework`):
  - T2 follow-up: the lattice table uses T10's schedule and covers 0.35% to 12% a day; script 11 checks coverage (at most 0.31% of live XLK states clamped) and interpolation.
  - T5 follow-up: filtered historical simulation in `src/simulate.py`.
  - T16 part 1: joint paths for the book in `src/book.py`, and the joint-model stage of `scripts/09_book.py`.
  - Scripts 02, 04, 05, 09, 11 and 99 rerun at full size on the merged code, so `outputs/numbers.csv`, `report/numbers.tex` and the number table in DECISIONS.md include T10, T11 and the new steps, and T11's checks now run with T10's distribution schedule.
- What these established:
  - All 54 data checks pass or are notes.
  - Return model (confirmed 7 Dec): GJR-GARCH-t on each fund's full history; filtered historical simulation is the model-risk alternative. Volatility at 19 Nov 2026 is 28% (VTI), 25% (GLD) and 47% (XLK) a year.
  - Distribution schedule (yield rule confirmed 7 Dec): VTI four ex-dates at 0.280% of I_{t-1}, XLK four at 0.130%, GLD none.
  - Exercise rule (T13, proposed): `x3_sigma` for every fund, worth 0.054 (VTI), 0.033 (GLD) and 0.149 (XLK) more than `x3` on the selection paths (z 8 to 12). On the test paths the option is worth 1.697, 1.710 and 4.627 under the frozen rule and 1.625, 1.662 and 4.495 with exercise only at N. At constant volatility LSMC gives up 0.27% to 0.35% of the value against the lattice's exact rule.
  - Under GJR-GARCH-t the put is worth 30% (GLD) and 19% (XLK) less than the constant-volatility lattice at the forecast average volatility (VTI 9% more). Moving variance, GLD's negative asymmetry and the t tails account for it (`outputs/tables/exercise_model_gap.csv`).
  - At constant volatility, daily delta costs more than it removes for VTI; bands that trade less should win (T11).
  - Filtered historical simulation with i.i.d. residuals lengthens volatility shocks for VTI and XLK; the variant is an open decision.
  - VTI and XLK residuals correlate at 0.87; unhedged, the book costs about 10 more than the three contracts priced alone (exploratory).
  - Hedges (T14, proposed; `scripts/07_hedge_selection.py`, branch `t14-hedge-selection`). Each follows the lattice delta read at the GJR-GARCH-t forecast average volatility, inside a no-trade band, tuned on 50,000 training paths and reported on the 200,000 test paths:
    - VTI: scaled delta, k 1.15, band 0.10. P* 2.47 (SE 0.008) against P 3.20.
    - GLD: Whalley-Wilmott band, k 1. P* 2.45 (0.007) against 3.04.
    - XLK: scaled delta, k 1.1, band 0.08. P* 6.51 (0.014) against 6.43, short by 0.08.
    - The hedges remove 55% to 67% of the unhedged SD(W). Daily delta loses 0.88 to 1.14 in L to them, almost all in costs.
<<<<<<< HEAD
  - Past-contract test (T15, proposed; `scripts/08_backtest.py`, branch `t15-backtest`): 1,078 VTI, 906 GLD and 1,203 XLK contracts traded every fifth day from 2002 to 2025, with the return model, exercise rule and lattice table refitted each quarter on data to that date (hedge design from T14, labelled in sample). Mean X -2.48 (SE 0.29), -1.37 (0.27) and -3.55 (0.30), each above -P; the hedge cut the SD of X by 24% (GLD) to 63% against no hedge; hedging gains are negative in every fund, the realized equity and gold premia. 8%, 6% and 2% of contracts fell below the model's 5% quantile.
=======
<<<<<<< HEAD
  - Book of three (T16, proposed; `scripts/09_book.py`, branch `t16-book-hedge`): the t copula beats the Gaussian on the 2021 to 2026 holdout (+33.7 log-likelihood, SE 10.5). With each fund's own T14 hedge, P*_book is 12.41 (SE 0.03) against $12.67; the book costs 0.99 more than the three priced alone, 0.84 of it from VTI-XLK. The anchored book hedge (lam 0.5) lowers it to 12.36 (paired -0.046, SE 0.005); the plan's covariance penalty loses by 0.19. Stress windows: 2008 mean X_book -20.2 hedged against -32.5 unhedged; Feb to Mar 2020 -18.4 against 0.0, because the frozen rule never exercised at the trough and every contract knocked out in the rebound.
=======
  - Sensitivities (T17, proposed; `scripts/10_sensitivities.py`, branch `t17-sensitivities`): the chosen hedges are rerun without retuning under starting volatility +-25%, FHS (matched and plain), European exercise, distributions x 0.5 and x 1.5, and a one-day gap of 1.5 x the worst historical day. Paired SEs everywhere but FHS. The batch-means and bootstrap SEs of L agree with the delta method. Starting volatility moves P* most: +-25% moves it by about 0.45 (VTI), 0.83 (GLD) and 1.3 (XLK), enough to flip GLD's verdict (short by 0.28) and XLK's (enough by 1.28). Plain FHS raises VTI's and XLK's P* by 1.2 to 1.3; matched FHS moves P* by 0.22 or less. The one-day gap stress adds 7 to 11.5. Monte Carlo error cannot flip any verdict (|L| / SE 92, 88 and 5.9).
>>>>>>> origin/main
>>>>>>> origin/main
  - 44 number keys await T15 to T17 (`report/README.md`, `report/generated/missing_keys.txt`).

### Left to do, in order

1. Review and merge the `t14-hedge-selection` pull request (T14).
2. Now, in parallel (nothing blocks any of them):
   - T16's book-hedge policy (code and tests on joint paths; tuning waits for T14);
   - team answers: open questions 5 and 6, T12's five past-contract entries, the FHS variant and the book's joint model;
   - T18 part 1: draft the contract, data and model sections and the AI-use statement, whose numbers already exist.
3. T14: done in branch `t14-hedge-selection`; see `TASKS.md`, T14, for what later tasks call (`src.hedge_choice.load_chosen_policy`).
4. In parallel, after T14:
   - T15 past-contract test, out of sample (needs open question 6 and T12's entries confirmed);
   - T16 hedge stage: base case on joint paths, then the book hedge across all three funds (the book-hedge policy code can start now);
   - T17 sensitivities and Monte Carlo error (needs the FHS variant decision for `F.sens.Pstar_fhs`).
5. T18 part 2, write-up and submission:
   - fill the remaining `\todo` text and finish the AI-use statement;
   - a named team member confirms each DECISIONS.md entry still marked proposed or pending;
   - run `python run_all.py --clean`, then `python report/build.py --final` with no missing keys;
   - upload.

`TASKS.md`, "Wave 3", lists what each task still waits for. See "Schedule to the deadline" for timing and what to cut if time runs short.

### Waiting on the team

- Open questions 5 (which E[C] the tables show; T14 registered both, undiscounted as `E_C`) and 6 (DTB3 as the historical short rate).
- The T14 entries (DECISIONS.md, 2026-12-07): the selection design and the chosen hedges. For GLD the test paths favour the runner-up by 0.009 (z 3.3), which the 2-SE rule on the training paths did not see.
- The FHS variant: plain i.i.d. residuals, or `match_persistence=True` so the variance dynamics match GJR-t (DECISIONS.md, 2026-12-07).
- The book's joint model: Gaussian copula with each fund's t marginal as the base, common-date bootstrap as the sensitivity (DECISIONS.md, 2026-12-07).
- The four T13 entries (DECISIONS.md, 2026-12-07): the `x3_sigma` basis, 200,000 fitting paths, the constant-volatility gap, the model-gap table. Every reported number uses the frozen rule.
- Review of every other entry marked proposed or pending, before T18.

### Reading

- Lecture decks and readings: all read (T9). See "Course topics and their use here" and "Course conventions" below before writing model or report text.

## The assignment in brief

On Thu 19 Nov 2026 the desk sold an institutional client three one-year OTC puts, one each on VTI, GLD and XLK. Each put can be exercised at any close (American style) and dies the first close the fund's reference level reaches its knock-out level. The desk hedges each put on its own by trading only that fund and cash (for the three held as one book it may trade all three funds; team answer, 7 Dec 2026), paying 50 bp on every trade, and chooses the hedge to minimize a mean-variance loss on the final P&L. The risk committee wants, per fund: the hedge design and why, its cost and leftover risk next to the unhedged book, the required premium P* against the premium received P, a test on past data, and when to trust the hedge. For the three positions held in one book it wants P*_book against $12.67 and any further advice.

Grading (handout section 9) looks at logical coherence from data to model to hedge to price, with report numbers matching the code; at thoroughness, meaning the next skeptical question is already answered; and at the quality of decisions, each argued against the alternatives considered.

## Source documents

In order of authority:

1. `hedging_brief.pdf`, the assignment handout. Final word on the contract, the account, the objective, notation and deliverables.
2. `syllabus-15.456-2026v2.pdf`. Course topics, AI policy, team-work rules, allowed languages (R or Python).
3. Lecture slides and course code, added to the Claude project and the repository on 5 Dec 2026: `119 Lecture_DP_Intro`, `114 Lecture_DP_CompleteMarket`, `1116 Lecture_DP_Numerical`, `1123 Lecture_DP_Numerical_RL`, `1130 Lecture_Equilibrium_II`, the readings `Kritzman-Page-Optimal_Rebalancing_2009.pdf` and `KMP_suboptimality_cost_derivation.pdf`, and `course_kit/` (the replication code for the numerical DP lecture: LSMC American put, Asian option, Kritzman rebalancing and no-trade regions, margin DP). Take notation from the handout first and from these second; do not invent course conventions. All five decks and both readings were read on 7 Dec 2026 (T9); the course-topics section below maps each method we use to its deck, frame and page.
4. `tropes.md`. Style rules for all prose.
5. Outside sources. Allowed when cited. Any data used must be justified and cited.

Anything not stated in sources 1 to 3 and not recorded in DECISIONS.md is an assumption. Label it as one, and ask the team before it changes a reported number.

## Hard rules

- Information cutoff. Every estimate, parameter, model choice, exercise rule and hedge parameter behind the forward-looking numbers may use only information available at the close of Thu 19 Nov 2026. Later data now exists on Yahoo, so cut it off in code at load time and assert it.
- No risk premia in E and Var. At every close t < N, E_t[I_{t+1} + δ_{t+1}] = exp(r (u_{t+1} - u_t)) I_t. Everything else about the funds (volatility, tails, distributions, correlation) comes from data and must be defended.
- Hedge instruments: each contract priced alone is hedged with its own fund and cash. The book of three may trade all three funds and cash (team answer, 7 Dec 2026; DECISIONS.md). No options, futures or other funds.
- A decision at close t may use information up to and including close t. The holder's exercise rule obeys the same constraint and is the same rule for the hedged and the unhedged book.
- Every number in the report and the deck is read from a file a script wrote. Nobody types a result by hand.
- Random seeds are fixed and recorded. One command rebuilds every output from the saved raw data.
- Raw downloads are saved untouched with their source and retrieval date. Cleaning happens in code.
- Every decision that shapes a result gets a dated DECISIONS.md entry, dead ends included.
- A historical test in which a decision uses estimates from data after that decision is in-sample and must say so.
- AI policy (syllabus): AI may help reach an answer but may not decide what the answer is. Agents propose; team members decide and record the decision. Log every material AI interaction in the AI lab notebook. No tool submits work.
- No collaboration with other teams.

## Contract and account (from the handout)

| Symbol | Meaning |
|---|---|
| t = 0, 1, ..., N | Trading days. t = 0 is Thu 19 Nov 2026, t = N = 251 is Fri 19 Nov 2027 |
| S_t | Official close, split-adjusted, not adjusted for distributions. Early-close sessions count |
| I_t = 100 S_t / S_0 | Reference level, I_0 = 100. One point is one dollar; results are dollars per contract |
| K = 85 | Strike, all funds |
| B | Knock-out level: option dies at the first close t >= 1 with I_t >= B |
| (K - I_t)^+ | Paid in cash if exercised at close t, any t = 1..N while alive; automatic at N if in the money |
| P | Premium, received at t = 0 |
| H_t | Position after close t, in units of the reference level (one unit is worth I_t dollars, which is S_0/100 shares). Short means H_t < 0. H_{-1} = 0 |
| d_t, δ_t = 100 d_t / S_0 | Cash distribution per share with ex-date t, and the same in reference units |
| c = 0.005 | Trading cost, 50 bp of value traded, including the first and the last trade |
| r = 0.0371 | Constant continuously compounded rate per year, on positive and negative cash |
| u_t | Calendar days from the trade date to day t, divided by 365. u_N = 1 |
| τ | Close at which the option ends: exercise, knock-out, or N, whichever comes first |
| M_t | Cash after the trade at close t |
| V_N, W | Final balance at N, and W = exp(-r u_N) V_N |
| C | Sum of all trading costs paid |
| γ = 0.2 | Risk aversion, per dollar |

| Fund | S_0 (USD) | B | P (USD per contract) |
|---|---|---|---|
| VTI | 352.41 | 112 | 3.20 |
| GLD | 335.18 | 114 | 3.04 |
| XLK | 160.69 | 118 | 6.43 |

Book premium: 3.20 + 3.04 + 6.43 = 12.67, the $12.67 the deck must compare P*_book against.

Account recursion:

```
M_0 = P - H_0*I_0 - c*I_0*|H_0|
for 1 <= t <= tau:
    M_t = exp(r*(u_t - u_{t-1}))*M_{t-1} + H_{t-1}*delta_t - (H_t - H_{t-1})*I_t - c*I_t*|H_t - H_{t-1}|
H_tau = 0                      # the trade at tau closes the position
pay holder (K - I_tau)^+ at tau  # zero after a knock-out
V_N = exp(r*(u_N - u_tau)) * (M_tau - payoff)
W   = exp(-r*u_N) * V_N        # u_N = 1
```

Implementation traps:

- In the handout δ_t is the distribution, not the option delta. Name them differently in code, for example `dist` and `opt_delta`.
- Interest accrues by calendar days: 1/365 on most steps, 3/365 over a weekend, more over holidays.
- The distribution accrues to H_{t-1}, the position held into the ex-date. A short hedge pays it.
- Knock-out checks start at t = 1. A knock-out and an in-the-money exercise can never fall on the same close, since B > K.
- The barrier is on the price-based level I_t, so an ex-date price drop moves I_t away from the barrier.
- Monitoring is daily at closes. Any lattice or PDE used for deltas must monitor daily too. If a continuous-barrier formula is used as an approximation, apply the Broadie-Glasserman-Kou barrier shift and say so.

## Objective, and identities to test against

```
L  = -E[W] + (gamma/2)*Var(W)
X  = W - P
P* = -E[X] + (gamma/2)*Var(X)        # smallest premium with L <= 0
```

E and Var are taken under the no-risk-premia dynamics. These consequences follow from the handout's definitions. Use them as unit tests, and the decomposition on the slides:

- L = P* - P, because Var(X) = Var(W). Minimizing L and minimizing P* select the same hedge, and that hedge does not depend on P. "The premium was enough" means L <= 0.
- Under the drift condition the discounted gains from holding the fund have mean zero, so
  ```
  E[W] = P - E[exp(-r*u_tau)*(K - I_tau)^+] - E[sum_t exp(-r*u_t)*c*I_t*|H_t - H_{t-1}|]
  ```
  The simulated mean of discounted hedging gains must be zero within Monte Carlo error. If it is not, the drift or the distribution handling is wrong.
- P* = E[discounted payoff] + E[discounted costs] + (gamma/2)*Var(W). This split tells the committee what each dollar of premium pays for.
- Unhedged book (H_t = 0): C = 0 and W = P - exp(-r*u_tau)*(K - I_tau)^+, under the same exercise rule.
- Book of three: W_book = W_VTI + W_GLD + W_XLK, so
  ```
  P*_book = P*_VTI + P*_GLD + P*_XLK + gamma * sum_{i<j} Cov(W_i, W_j)
  ```
  Positively correlated residuals make the book cost more than the three contracts priced alone; negative correlation makes it cheaper.
- Units: dollars per contract. Var(W) is in dollars squared and γ in 1/dollar, so L and P* are in dollars.
- E[C]: the handout defines C as the sum of costs paid. Working assumption: report the undiscounted sum as E[C] and use the discounted sum in the E[W] identity. Pending team confirmation.

## Required outputs

Per fund (handout items 1 to 5):

1. The hedge design, and why it beat the alternatives tried.
2. E[C], SD(W), E[W] and L for the hedge, next to the same four for the unhedged book.
3. P* next to P; whether the premium was enough; whether to write the option again at that price.
4. Why to believe the numbers, including a test on contracts written in each fund's past (rules in the working plan), with the data and dates behind every estimate.
5. When the hedge should work as intended, and when not to rely on it.

For the three contracts together (item 6): P*_book against $12.67, whether to write the three together again, and any further advice.

Submission checklist (handout section 7):

- Report (PDF): the complete account; with the code, a reader can check every claim, including which data over which dates went into each estimate, choice and test.
- Code with run instructions, the data used (or how to get it) and random seeds, reproducing every number in the report and deck.
- `DECISIONS.md` at the top of the code folder. It opens with how to run the code and which script produces each number in the report, then has one dated entry per decision (format below).
- Slide deck (PDF): a title slide plus six slides for a committee member with at most 10 minutes. The first slide after the title gives, per fund, the hedge in one sentence, the headline numbers, P* against P and whether to write the option again; the same slide gives P*_book against $12.67 and whether to write the three together again. Proposed order for the other five, not yet agreed: data and model; exercise rule and hedge design; cost and risk next to the unhedged book with the P* split; historical test; limits and advice.
- AI-use statement as a report appendix: what AI tools did, how material outputs were verified, material errors found or decisions overruled (or a statement that there were none), with the relevant AI lab notebook entries attached.
- Every team member named and contributing (Sloan rule "Collaboration Required with Team Deliverable").

## Course topics and their use here

Mapped from the lecture decks on 7 Dec 2026 (T9). Frame titles are quoted as printed and page numbers are the deck's own, so a reader can find each one. Only the five decks and two readings listed under Source documents are in the project; for syllabus topics they do not cover (Monte Carlo methods, Black-Scholes-Merton, stochastic volatility, interest-rate models), cite a standard reference when the report needs one.

| Course method | Deck and frames | Use in this project | Where |
|---|---|---|---|
| Bellman equation, backward induction, principle of optimality | 119 DP Intro: "Principle of optimality" (pp. 18-19), "Bellman equation" (p. 23), "Why does Bellman equation work?" (pp. 24-25) | The hedge is a dynamic program with state (t, I_t, sigma_t, H_{t-1}, alive). The T6 policies are approximate solutions scored by simulation, not a solved Bellman recursion | `src/policies.py` |
| State augmentation | 119: "Formulation: state augmentation" (pp. 27-28) | The knock-out flag and the inherited position H_{t-1} are extra state variables; with trading costs the inherited holding must be part of the state | `src/policies.py`, `src/engine.py` |
| Portfolio choice with proportional costs under exponential utility | 119: "Portfolio choice, transaction costs" (pp. 29-31) | Same structure as our problem: a cost tau |Delta| on each trade and terminal exponential utility with absolute risk aversion Gamma, which the handout's gamma plays | report, model section |
| Replication and delta hedging | 114 Complete Markets: "CRRA utility: replication" (p. 16), "BSM, CRRA: replication" (p. 29), "Dynamically complete markets" and its rank condition (pp. 21-23) | Daily delta is the replication benchmark. Our market is incomplete (daily trading, fat-tailed daily returns, costs), so residual risk remains and is charged at (gamma/2) Var(W) | `DailyDelta`; the P* split |
| Approximate DP by a parameterized policy tuned by simulation (Markowitz-van Dijk, MvD) | 1116 Numerical: "Approximate DP techniques" (p. 22), "Portfolio choice with trading costs" (p. 23), "Approximate DP" (p. 24), "Approximate DP: tuning the penalty" (p. 25); KMP (2009) eqs. 5-7 and 12 | Band policies whose parameter is tuned on training paths and reported on fresh paths. `FixedBand(w)` with w tuned is the one-asset case of the MvD rule | T6 policies, T14 |
| No-trade band | 1116: "Two assets: the no-trade region" (p. 30), "Appendix A1: the no-trade band" (pp. 58-59) | Hold inside the band, trade to its nearest edge outside; half-width tau / (2 penalty) | `_band` in `src/policies.py` |
| Suboptimality cost | `KMP_suboptimality_cost_derivation.pdf`; 1116 p. 23 | CEC = (gamma/2) delta' Sigma delta. A hedge error H - Delta costs about (gamma/2) (H - Delta)^2 Var_t(I_{t+1} - I_t) per step; this is what a band trades against cost | T14 reasoning |
| Least-squares Monte Carlo for early exercise | 1116: "Early-exercise option pricing" through "Illustration: the exercise decision" (pp. 35-47) | The holder's rule: basis 1, x, x^2, x^3 with x = I/K, in-the-money paths only, fitted on separate paths | `src/exercise.py` (T7), T13 |
| Out-of-sample valuation of a fitted rule | 1116: "Results: out-of-sample pricing" (p. 51); 1123: "Soft training and hard-rule evaluation" (p. 39) | Freeze the rule and value it on fresh paths; a feasible rule's value estimates a lower bound on the optimal holder's value | T7, T13, T14 |
| Extra state in the regression | 1116: "Results: two specifications" (p. 50) | Adding the current price to the Asian option's regression raised its value 38%; the same argument supports adding sigma_t to the LSMC basis (`x3_sigma`) | T7, T13 |
| Grid checks | 1116: "Numerical example: parameters" (p. 18) | "Widen the state grids and refine the state and control spacing; compare policies near the states of interest": the test for T2's lattice and its volatility grid | `src/lattice.py` |
| Policy learning by pathwise gradient | 1123 RL: "Policy training: a pathwise (differentiable-simulator) gradient" (p. 19), "Agent architecture: a sliding network" (p. 26), "American put: RL vs. least-squares Monte Carlo" (p. 42) | How the stretch goal (a neural hedge trained on L, Buehler et al. 2019) would be trained. Not in the plan; it needs an autodiff package outside `requirements.txt` | not started |
| State prices and risk premia | 114: "State-price density in the BSM model" (p. 25); 1130 Equilibrium II: "Option prices with tail risk" (pp. 27-29), "Risk and prices of CDO tranches, p.6" (p. 56) | Why listed put prices are no guide to P (handout section 5): out-of-the-money puts pay in high state-price states and carry a risk premium, and a senior claim's price is mostly risk premium. P* instead prices the desk's own cost and residual risk under the handout's no-risk-premia expectation | report: item 3 and advice |
| Myopic and hedging demand | 119: "Stochastic investment opportunities, p.4" (p. 53); 1130: "Optimal portfolio policy" (p. 34) | Not used for the hedge | none |

### Course conventions, and where our plan must take care

- Risk aversion. The decks write gamma for relative (CRRA) risk aversion and Gamma for absolute (CARA) risk aversion (119 pp. 29-31; 1116 p. 7). The handout's gamma = 0.2 per dollar is absolute, so it is the decks' Gamma. The report keeps the handout's symbol and says this once.
- Mean-variance and exponential utility. The course scores policies by exponential utility or by a mean-variance loss (1116 p. 23). For normally distributed W the CARA certainty equivalent is E[W] - (Gamma/2) Var(W), so the handout's L is minus that certainty equivalent to second order. T6 uses this mapping for Whalley-Wilmott.
- Measure. 1116 prices early exercise "under Q" (p. 35). The handout's expectation (drift replaced, volatility and tails from data) is one model's expectation in an incomplete market, not a unique Q. Call it "the no-risk-premia model" in the report, not "risk-neutral".
- An LSMC value is a lower bound. A frozen, fitted rule is feasible, so its value on fresh paths estimates a lower bound on the optimal stopping value (1116 p. 51; 1123 p. 39). A holder who exercises better than our rule costs the desk more. The working plan's defense of the LSMC rule ("maximizes the desk's expected discounted payout") should read "close to the maximum, with the gap measured": T7 put LSMC within 1.06 SE of the lattice's exact rule at constant volatility. Report the gap in the limits section.
- Tune on one path set, report on another (1116 p. 25, "Tune, then evaluate"; Appendix A5, p. 65). The plan already does this with the `train` and `test` seeds.
- LSMC prices fitted and valued on the same paths are in-sample and biased up (1116 p. 44, "in-sample"; p. 51). Report out-of-sample values only.
- A one-step penalty gives far too wide a band. Appendix A1's half-width tau / (2 penalty) with tau = c I_t and only the one-day suboptimality cost (gamma/2) I_t^2 sigma^2 gives c / (gamma I_t sigma^2): 2.5 units of I at I = 100 and 1% a day, against a delta near -0.1. The continuation penalty carries the remaining life's risk, which is why KMP tune it by simulation (1116 p. 25) and why Whalley-Wilmott's band (0.075 at the same point) is much narrower. T14 tunes w or k by simulation; do not use the one-step formula.
- Notation clashes. In the decks B is the money-market account (114) and pi the state-price density (114, 1130); phi is a portfolio weight, while our H is a position in units of I; delta is the subjective discount rate in 1130, while here it is the distribution. The handout's symbols win (Source documents).

## Working plan

Proposals only. Nothing below is decided until a team member logs it in DECISIONS.md. Each item gives a default, the alternatives, and the test that should settle it.

### Data

- Download from Yahoo Finance, per fund, the daily close (split-adjusted, not distribution-adjusted) from the first trading day, and the distributions per share by ex-date. Save untouched, then cut off after 19 Nov 2026 in code.
- Run the checks in "Data facts checked so far" and log the results.

### Calendar

- Build the contract-window calendar from the NYSE holiday list below and assert N = 251 and u_N = 1. The same code computes u_t and the step lengths for the simulation.

### Return model

- Default to try first: GJR-GARCH(1,1) with standardized Student-t innovations, fit by maximum likelihood to daily simple total returns ((I_t + δ_t)/I_{t-1} - 1), each fund on its own history up to 19 Nov 2026. Start every simulation from the filtered conditional variance at 19 Nov 2026, and expect P* to be sensitive to it (measure this).
- Alternatives: constant-volatility GBM (baseline and smoke tests); filtered historical simulation (same GARCH filter, resampled standardized residuals, which for the book are resampled as whole cross-fund vectors from common dates); stochastic volatility or jumps if time allows.
- Decide by out-of-sample fit on a holdout that ends 19 Nov 2026 (log-likelihood, VaR coverage, QQ plots of residuals), and report P* under each surviving model as a measure of model risk.
- Test, rather than assume, fund-specific features: the sign of the volatility asymmetry for GLD, and whether XLK's 1999 to 2002 period belongs in the estimation window. The window length is a logged decision for each fund.

### Distributions

- Default: proportional yield. Project 2027 ex-dates from each fund's last four ex-dates (same week, moved to a trading day) and set δ_t = q × I_{t-1} on those days, with q the fund's average per-event yield over the last year.
- Alternative: fixed cash amounts from the trailing four distributions, in reference units.
- GLD: expected zero (confirm in the data).
- Sensitivity: scale yields up and down by half and report the effect on P*. A higher distribution lowers the expected price path under the drift condition, which raises the put's value.

### Imposing the drift condition

- Student-t innovations on log returns have no moment generating function, so the usual correction (subtract log E[exp(σz)]) is undefined. Simulate the gross total return directly instead:
  ```
  I_t + delta_t = I_{t-1} * exp(r*(u_t - u_{t-1})) * (1 + sigma_t * z_t),   E[z_t] = 0, Var(z_t) = 1
  ```
  with z_t from the standardized t or from demeaned bootstrap residuals. The conditional mean then holds exactly on every path whatever σ_t is. Count any draw with 1 + σ_t z_t <= 0 (should be essentially none at daily horizons) and log how it was handled.
- Weekend and holiday steps: the drift uses calendar time, as the handout requires; volatility per step comes from the model fit on trading-day returns. Log this choice.

### Holder's exercise rule

- Default: the holder exercises to maximize the option's value under the same no-risk-premia model, estimated by Least Squares Monte Carlo (regress continuation value on functions of I_t and σ_t over alive, in-the-money paths, on an independent set of paths), then frozen and applied to every hedge and to the unhedged book.
- Defense: a sophisticated institutional holder, and among rules that use only current information this one maximizes the desk's expected discounted payout under the evaluation model, which keeps E[W] conservative.
- Sensitivities: exercise only at N (European), and a lattice boundary under constant volatility as a check on the LSMC boundary. Expect early exercise to matter most for GLD, which pays no distributions; verify. (T13: true at constant volatility, not under GJR-GARCH-t, where VTI's early-exercise premium is the largest share of its value; DECISIONS.md, 2026-12-07.)

### Hedge targets

- Compute the value and delta of the American knock-out put on a lattice or finite-difference grid with daily exercise and daily barrier checks, at constant volatility, over a grid of volatility levels. In the simulation, read the delta at the path's forecast average volatility over the remaining life.
- The delta need not be exact: every hedge is scored by the full simulation, so an approximate delta only costs some L, and policy search can correct a bias with a scale parameter.
- Alternative target: the regression-based minimum-variance hedge ratio of hedged Monte Carlo (Potters, Bouchaud and Sestovic, 2001), which accounts for volatility moving with price.

### Hedge policies to compare

- Unhedged, H_t = 0 (required benchmark).
- Daily delta: H_t = target delta at every close.
- Fixed no-trade band: trade only when |H_{t-1} - target| exceeds a half-width w, and then only to the nearest band edge.
- Gamma-scaled band after Whalley and Wilmott (1997): half-width proportional to (c I_t Γ_t^2 / γ)^(1/3), with the constant fitted by simulation. Check the formula against the paper before coding.
- Leland (1985) adjusted-volatility delta, rebalanced daily.
- Scaled target inside a band: follow k × target with k fitted, trading accuracy for cost.
- Stretch goal: a neural-network policy trained directly on L (Buehler et al., 2019, "Deep hedging").

### Choosing a hedge

- Score every policy on the same simulated paths (common random numbers).
- Fit free parameters on a training set of paths and report on an independent test set.
- Report E[C], SD(W), E[W], L and P* with standard errors for every candidate. The full candidate table is the evidence for item 1.
- When two policies differ in L by less than two standard errors, prefer the simpler one.

### The book

- Simulate the three funds jointly with `rng("book")`. Two ways:
  - a common-date residual bootstrap (whole cross-fund vectors of standardized residuals);
  - a correlation model on standardized residuals, fit over the common history (GLD starts in Nov 2004).

  T5's simulator draws one fund at a time, so T16 adds the joint draw.
- Base case: each contract keeps its own T14 hedge in its own fund, and W_book = W_VTI + W_GLD + W_XLK on the joint paths.
- Book hedge across all three funds (allowed since 7 Dec 2026). Each fund's position still aims at that fund's put delta, but the decision to trade is taken on the book's risk.
  - This is the course's multi-asset no-trade region: 1116 Lecture, "Three assets: the no-trade region" (p. 31), "Many assets: tune a few directions" (p. 32) and Appendix A2 (p. 60).
  - Penalize the vector of hedge errors e = H - Delta (one entry per fund, in units of each fund's I) by e' P e. Take P as a scale times the covariance of the funds' one-day moves in dollars, and charge c I_i on each fund's trade.
  - The region stretches along error combinations that offset, such as VTI against XLK, so the book should trade less than three separate bands at the same risk.
  - Solve the three-variable problem at each close with a few sweeps of coordinate descent (soft-threshold per fund), vectorized across paths.
  - Tune the scale, or two scales along the top eigen-directions, on training paths to minimize L_book. Report on test paths with a paired SE against the base case.
- Report:
  - P*_book next to $12.67, under the base case and under the book hedge;
  - the gap P*_book minus the sum of the P*_i, split by fund pair;
  - the correlation matrix of the W_i;
  - how the book fared in stressed historical windows such as 2008 and February to March 2020.

### Past-contract test (item 4)

- Each past contract starts at I = 100 on its own trade date, with K = 85, the fund's B, a 251-trading-day life ending no later than 19 Nov 2026, and the fund's premium P.
- Trade dates: every trading day, or every fifth to save time. Overlapping windows mean the effective sample is closer to the number of years than to the number of contracts, so use a block bootstrap for standard errors.
- Out-of-sample version: refit the return model, distribution model, exercise rule and hedge parameters using data up to each trade date only (refitting monthly or quarterly is fine). A version with full-history parameters may be shown only if labelled in-sample.
- Cash earns the historical short rate. W is the final balance divided by what one dollar of cash grew to over the same period. Report X = W - P.
- Compare the realized SD of X with the model's SD(W), and check where realized X falls in the model's predicted distribution.
- Realized prices carry risk premia, so in history a short-fund hedge pays the equity premium. Split realized X into option payoff, hedging gains and costs so the committee can see it.
- State the data and dates behind every estimate used in the test.

### Checks and uncertainty

- The account engine reproduces a hand-worked few-day example that includes an ex-date while short, a knock-out, and an early exercise.
- Mean discounted hedging gains are zero within error, and the E[W] identity holds.
- Lattice and Monte Carlo agree on the option value under constant volatility, for the European and the American version.
- Monte Carlo standard errors for E[W], SD(W), L and P* (batch means or bootstrap over paths). Pick the path count so the error on P* is small next to P* - P.
- Sensitivities: model choice, starting volatility up and down 25%, estimation window, distribution model, exercise rule, and, for the advice section only, c and γ.

### Limits (item 5) and advice (item 6)

- Candidate limits to discuss: overnight gaps and crashes, since the hedge trades only at closes; volatility regimes outside the fitted model; a holder who exercises differently from the assumed rule; changes in distributions; correlations that jump in stress (book); the cost level; tail-model risk, which matters because the payoff sits 15% below spot.
- Candidate advice: whether to price these contracts one at a time or as a book, premium adequacy per fund, triggers for reviewing the hedge, and which inputs would change the verdict.

## Data facts checked so far

- Use Yahoo's "Close" column (split-adjusted, not distribution-adjusted). "Adj Close" also strips distributions, so using it while crediting δ_t would count distributions twice.
- VTI: 2-for-1 split, holders of record 13 Jun 2008, trading split-adjusted from 18 Jun 2008. Source: InvestmentNews, "Three Vanguard ETFs split", https://www.investmentnews.com/three-vanguard-etfs-split-15702
- XLK: 2-for-1 split, holders of record 2 Dec 2025, trading split-adjusted from 5 Dec 2025. Source: State Street press release, Business Wire, 20 Nov 2025, https://www.businesswire.com/news/home/20251120957218/en/State-Street-Investment-Management-Announces-Share-Splits-for-Five-Select-Sector-SPDR-ETFs. Pre-split closes and dividends on Yahoo should both be halved; check both.
- GLD: no split found so far. It holds gold bullion and is expected to pay no distributions. In the download, `Close` equals `Adj Close` on every row, consistent with that.
- Downloaded (see `data/raw/SOURCES.md`): Yahoo daily CSVs retrieved 5 Dec 2026, VTI from 2001-06-15, GLD from 2004-11-18, XLK from 1998-12-22; FRED DTB3 retrieved 28 Nov 2026, from 1954-01-04, with 802 blank rows on bond-market holidays.
- Checked: Yahoo's close on 19 Nov 2026 equals the handout's S_0 for each fund (352.41, 335.18, 160.69), so no later split has rescaled the history (`tests/test_data_io.py`).
- Dividend files (Yahoo "Dividends only") for VTI and XLK are in `data/raw/` and `config.toml`. Every ex-date matches the step in Yahoo's Adj Close / Close ratio within 0.06%, so they are on Close's split basis.
- Checked in T3 (`scripts/01_check_data.py`, `outputs/tables/data_checks.csv`, DECISIONS.md 2026-12-05):
  - No missing trading days against NYSE holiday rules, no duplicates, no zero prices.
  - Outlier returns are listed and kept.
  - Prices drop by about the dividend on ex-dates, in aggregate.
  - Yahoo's close matches FinancialContent and StockAnalysis to the cent on 19 dates, including XLK's raw pre-split closes divided by 2.
  - First trading days: VTI 15 Jun 2001, GLD 18 Nov 2004, XLK 22 Dec 1998.
- Historical short rate for the past-contract test: `src/data.short_rate_cc` converts FRED DTB3 from discount basis to continuous compounding, act/365 (DECISIONS.md 2026-12-05), pending the team's confirmation of DTB3 (open question 6). DGS3MO was the alternative.

## Trading calendar, 19 Nov 2026 to 19 Nov 2027

Holidays in the window, from the NYSE Group 2026-2028 holiday calendar (ICE press release, https://ir.theice.com/press/news-details/2025/NYSE-Group-Announces-2026-2027-and-2028-Holiday-and-Early-Closings-Calendar/default.aspx): Thanksgiving Thu 26 Nov 2026; Christmas Fri 25 Dec 2026; New Year Fri 1 Jan 2027; Martin Luther King Jr. Day Mon 18 Jan; Washington's Birthday Mon 15 Feb; Good Friday Fri 26 Mar; Memorial Day Mon 31 May; Juneteenth (observed) Fri 18 Jun; Independence Day (observed) Mon 5 Jul; Labor Day Mon 6 Sep.

Early closes in the window (still trading days): Fri 27 Nov 2026 and Thu 24 Dec 2026.

With these holidays, a script counted N = 251 trading days after the trade date, ending Fri 19 Nov 2027, and u_N = 365/365 = 1, matching the handout. Step lengths in calendar days: 198 steps of 1 day, 1 of 2, 43 of 3 and 9 of 4.

## Repository layout

Set up on 5 Dec 2026 (DECISIONS.md, "Repository layout and run conventions"). `tropes.md` lives in the Claude project, not the repository.

```
fineng-p3/
  AGENTS.md           this file
  DECISIONS.md        required by the handout; run instructions, generated number-to-script map, decision log
  README.md           short orientation
  TASKS.md            task board for parallel work: owners, files per task, done criteria, merge order
  config.toml         contract terms, data files with hashes, cutoff, calendar, seeds, path counts
  requirements.txt    Python 3.12, versions pinned to course_kit/ENVIRONMENT.md
  run_all.py          tests, then scripts/NN_*.py in order; --quick, --only, --from, --clean, --list
  conftest.py         puts the repo root on sys.path for pytest
  data/raw/           untouched downloads, SOURCES.md
  data/processed/     cleaned series written by code (not tracked)
  src/config.py       settings, PATHS, fund(), rng(purpose, fund), n_paths(purpose), quick_mode()
  src/runlog.py       RunRecord: run records and the number registry
  src/data_io.py      hash-checked loaders that apply the information cutoff
  src/interfaces.py   shared dataclasses and protocols: ContractCalendar, Paths, Ending,
                      AccountResult, GarchParams, HedgeTarget, Policy, ExerciseRule
  src/trading_calendar.py, src/engine.py   T1: calendars, account recursion, summaries
  src/data.py         T3: load_fund, short_rate_cc, NYSE holiday rules, data checks
  src/models.py       T4: GJR-GARCH fitting, filtering, holdout scores, load_garch_params
  src/simulate.py, src/lattice.py   T5 and T2: path simulator; lattice value, delta and gamma
  src/policies.py     T6: hedge policies (unhedged, daily delta, bands, Leland, scaled target)
  src/exercise.py     T7: European, LSMC and lattice exercise rules
  src/distributions.py, src/backtest.py   T10 and T12: distribution schedule; past-contract harness
  src/book.py         T16: joint paths for the three funds (the book hedge comes with T16's hedge stage)
  src/hedge_choice.py T14: HedgeSpec (one candidate hedge) and load_chosen_policy(fund)
  scripts/            numbered steps run in order by run_all.py; 98_contract_terms.py registers the
                      contract terms; 99_collect_numbers.py runs last; _template.py to copy
  tests/              test_config.py, test_data_io.py, test_runlog.py; engine and identity tests to come
  outputs/tables/     CSV behind every number in the report and deck
  outputs/figures/
  outputs/numbers/    one registry CSV per script; merged into outputs/numbers.csv
  outputs/runs/       one run record per script
  outputs/cache/      large intermediate arrays (not tracked)
  report/             main.tex, macros.tex, sections/, build.py, README.md (number keys the
                      templates expect); numbers.tex and generated/ are written by scripts
  slides/             deck.tex (Beamer, title + six slides)
  ai_notebook/        one record per AI session
  course_kit/         lecture replication code, for reference and reuse
```

## Code conventions

- Python 3.12 with the pinned versions in `requirements.txt`.
- Read every contract value, seed and path count from `config.toml` through `src/config.py`. Nothing is hard-coded in a script.
- Random draws come from `rng(purpose, fund)`, one stream per path set (`lsmc`, `train`, `test`, `bootstrap`, `backtest`, `book`) and per fund. Every policy scored on a set uses the same call, so all are compared on common random numbers. Use `fund=None` for joint draws across funds.
- Load raw data only through `load_raw_csv(name, record=run)`. It checks the hash, drops rows after 19 Nov 2026, and logs the date range used. The past-contract test passes an earlier `cutoff=` for each refit.
- Each script is `scripts/NN_<name>.py`, copied from `_template.py`, and runs inside one `RunRecord`. Save tables and figures with `run.save_table` and `run.save_figure`; register every number the report or deck may quote with `run.number(key, value, se=..., unit=..., desc=..., source=...)`. Keys look like `VTI.hedged.Pstar`.
- The report and deck read numbers only through `\pv{key}` and `\pn{key}` (`report/macros.tex`). Register the keys listed in `report/README.md` exactly; `python report/build.py` lists any still missing in `report/generated/missing_keys.txt`.
- `scripts/99_collect_numbers.py` runs last. It merges the registry into `outputs/numbers.csv`, writes `report/numbers.tex` (`\pnum{key}`, `\pse{key}`), and rewrites the number map in DECISIONS.md.
- `--quick` runs (small path counts) write `*_quick` files that never reach the report.
- Shapes, units and signs follow `src/interfaces.py`: time-indexed arrays are `(N+1, n)` with time first, as in `course_kit/lsm`; volatility is per trading day; `dist` is the distribution; `opt_delta` is the long put's delta (<= 0), so the desk's delta hedge is `H = opt_delta`; `gamma` is only the risk aversion and the GARCH asymmetry is `asym`.
- Vectorize across paths and loop over the 251 days.
- One account-engine function implements the handout recursion. Every policy, the unhedged book and the past-contract test call it.

## DECISIONS.md format

The handout asks for this file at the top of the code folder, written so a future team member with only the submission (likely using an AI agent) can check and extend the work.

```
# DECISIONS.md

## How to run
<environment setup, data download or location, the one command that rebuilds everything, expected runtime, seeds>

## Which script produces each number
| Report or deck item | Script | Output file |

## Decisions
### 2026-12-05 - <short title>
- Decision:
- Alternatives considered:
- Test and result: <script, output file, key numbers>
- Status: kept / dropped / replaced by <entry>
- Decided by: <team member>; AI involvement: <tool, notebook entry>
```

Dead ends get entries too.

## AI lab notebook and AI-use appendix

- Keep `ai_notebook/` with one dated file per session: tool and model, who ran it, the prompts (or a summary with a link to the full transcript), what came back, how it was checked, errors found and decisions overruled.
- The syllabus asks to keep drafts, version history and agent session records until grades are posted.
- Entries so far: `2026-12-05_claude_01_agents_md.md` (this file), `2026-12-05_claude_02_repo_setup.md` (work plan and scaffold), `2026-12-05_claude_03_t1_engine.md` (T1), `2026-12-05_claude_04_t5_simulator.md` (T5), `2026-12-05_claude_05_t2_lattice.md` (T2), `2026-12-05_claude_06_t3_t4.md` (T3 and T4), `2026-12-05_claude_07_t6_policies.md` (T6) `2026-12-05_claude_08_t7_exercise.md` (T7) `2026-12-07_claude_09_t8_t9.md` (T8 and T9) `2026-12-07_claude_10_team_answers.md` (team answers, plan), `2026-12-07_claude_11_t10_distributions.md` (T10), `2026-12-07_claude_12_t11_baseline.md` (T11), `2026-12-07_claude_13_t12_backtest_harness.md` (T12), `2026-12-07_claude_14_status_prework.md` (status review, wave 2b orchestration and pipeline rerun), `2026-12-07_claude_15_t2_vol_grid.md` (T2 follow-up), `2026-12-07_claude_16_t5_fhs.md` (T5 follow-up) and `2026-12-07_claude_17_t16_joint_paths.md` (T16 part 1) `2026-12-07_claude_18_t13_exercise_rule.md` (T13) and `2026-12-07_claude_19_t14_hedge_selection.md` (T14). File name format: `YYYY-MM-DD_<tool>_<NN>_<topic>.md`.

## Writing style

Follow `tropes.md` for the report, the deck, DECISIONS.md and the AI appendix. The patterns most likely to creep into a quantitative report: em-dash pauses, "it's not X, it's Y" framing, announcing a count before a list, bold-first bullets, headings that start with What, Where or Why, invented labels for effects, title-case headings, words such as robust, leverage (as a verb), framework and landscape, and closing paragraphs that restate the answer.

Also: give every estimate with its standard error or range, name the data and dates behind it, and write "is" where "serves as" tempts.

## Open questions for the team

Record each answer in DECISIONS.md and update this list.

1. Answered 5 Dec: lecture decks and `course_kit/` added. Still welcome: code or reports from Projects 1 and 2 worth reusing.
2. Answered 5 Dec: Python 3.12.
3. Answered 7 Dec (team): the book of three may trade all three funds and cash; each contract priced alone uses its own fund only (DECISIONS.md, 2026-12-07).
4. Answered 5 Dec (T7, Wonjun Jo): the value-maximizing LSMC rule is the base case, European exercise the sensitivity, and the lattice rule the constant-volatility check (DECISIONS.md).
5. E[C]: undiscounted sum as the handout literally defines it, with the discounted sum shown alongside? T14 registered both (`F.hedged.E_C` undiscounted, `F.hedged.E_C_disc`); still to confirm.
6. Historical short rate for the past-contract test: 3-month T-bill from FRED (DTB3)? The team has downloaded DTB3; confirm it as the choice and the conversion from discount basis. Implemented in T3 as -ln(1 - d * 91/360) * 365/91 (DECISIONS.md); still to confirm.
7. Answered 7 Dec (Ishaan Agrawal, for the team): full history for all three funds, XLK's 1999 to 2002 included, because it beat the last 10 years (and XLK from 2003) on the 2021 to 2026 holdout (DECISIONS.md, 2026-12-05).
8. Answered: members are Wonjun Jo, Shaurik Deshpande and Ishaan Agrawal; the repository is github.com/ia2341/fineng-p3, with the AI notebook in `ai_notebook/`. T1 to T12 owners are in `TASKS.md`. From T13 on the team splits the work among themselves and does not record owners on the board (Ishaan Agrawal, 7 Dec).
9. Answered 7 Dec (team): `config.toml` stays the settings file.
10. Answered 7 Dec: Wonjun Jo downloaded every raw file (prices, dividends, DTB3); `second_source_closes.csv` was typed in by Claude from cited pages (`data/raw/SOURCES.md`).
11. Answered 7 Dec (Ishaan Agrawal, for the team): GJR-GARCH-t on full history is the base model for the forward simulation, with filtered historical simulation as the model-risk alternative (DECISIONS.md, 2026-12-05). The same answer confirmed T10's `cash_spot` yield rule (DECISIONS.md, 2026-12-07).

## Schedule to the deadline

- Sat 5 to Mon 7 Dec, done: T1 to T9, merged in pull requests #1 to #6.
- Mon 7 Dec, evening:
  - T10, T11 and T12 in parallel, plus the T2 volatility-grid extension;
  - Wonjun confirms the return model and estimation windows.
- Tue 8 Dec, morning: T13 (freeze the exercise rule), then T14 (hedge selection, the critical path).
- Tue 8 Dec, afternoon:
  - T15, T16 and T17 in parallel;
  - draft the contract, data and model sections and the AI-use statement, whose numbers already exist.
- Tue 8 Dec, evening:
  - write the remaining `\todo` text from the numbers;
  - a team member confirms each pending DECISIONS.md entry;
  - run `python run_all.py --clean`, then `python report/build.py --final` with no missing keys.
- Wed 9 Dec, before 9:00 am: upload the report PDF, deck PDF, code with DECISIONS.md, data, and the AI appendix, with every member named. Afternoon: possible presentation.
- If time runs short, cut in this order and log each cut in DECISIONS.md:
  1. past contracts every fifth trading day, with quarterly refits;
  2. fewer test paths, as long as the SE on P* stays well below |P* - P|;
  3. drop the deep-hedging stretch goal;
  4. report the cross-fund book hedge as a sensitivity rather than tuning it.

## Questions to expect from the red team

Have an answer, backed by an output file, for each:

- How much does P* move with the starting volatility and with the return model?
- What if the holder exercises differently from the assumed rule?
- What is the Monte Carlo error on P* - P, and could it flip the verdict?
- Were the hedge parameters tuned on the same paths that produced the reported numbers?
- Is the past-contract test out-of-sample, and how many independent observations does it really contain?
- What does the hedge lose on a one-day gap larger than anything in the fund's history?
- Why not hedge every day, and why not hedge less?
- Why does the book cost more, or less, than the three contracts priced alone?
- How were distributions modelled, and does the choice matter?
