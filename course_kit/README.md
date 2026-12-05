# Replication kit: 15.456 Numerical Dynamic Programming (DP I)

This folder holds the code behind the computed numbers, tables and figures of the lecture.
Each script prints the numbers on a slide and writes the data a figure plots; the slide
figures themselves (TikZ) are drawn by staff scripts that only format this kit's output;
`kritzman/plot_rebalancing.py` draws PNG versions of the four rebalancing figures from the
saved results.
Exhibits are named by their frame titles, never by slide number.

Every numerical script runs from its own folder and writes its data only to `./output` (or
`--outdir DIR`); the scripts marked "(prints)" below write nothing. The one exception is the
notebook builder `lsm/build_notebook.py`, a tool for rebuilding the notebook, which writes the
notebook file named by its `--out` option. Nothing needs the internet except the Ken French
data of the rebalancing examples, which are downloaded once, on first use (see "Data" in
Part 2). Scripts that take more than a minute have a `--quick` setting for experimenting;
`--quick` does not reproduce the slide; the default does. With the default output paths a
quick run writes to `./output_quick` or to a file name ending in `_quick`, so it does not
overwrite the full results; an explicit `--outdir` is used as given.

## Where to start
1. `margin_dp/solve_margin_dp.py`: the grid method of Part 1 (margin-constrained trading).
2. `lsm/lsm_worked_example.py`, then the notebook `lsm/american_put_lsmc.ipynb`:
   Longstaff–Schwartz (Part 3).
3. `asian/asian_lsmc.py`: the path-dependent application (Part 4).
4. `kritzman/run_table5.py` and `kritzman/dp2_discounted.py`: approximate DP for
   rebalancing (Part 2).

## Requirements
- Python 3.12 with `numpy` and `scipy` (the shipped numbers were produced with 3.12.10; earlier versions were not tested).
- `kritzman/` also needs `cvxpy` and `osqp`.
- The notebook needs `matplotlib`, `pandas`, `nbformat`, `nbconvert` and `ipykernel`, and a
  Jupyter front end to open it (`notebook` or `jupyterlab`). The `--plot` options and `kritzman/plot_rebalancing.py` need `matplotlib`.
- Install: `pip install numpy scipy cvxpy osqp matplotlib pandas nbformat nbconvert ipykernel notebook`
- No Gurobi and no licence are needed. `ENVIRONMENT.md` lists the exact versions used.

## Entry points and run times
Run times are wall-clock seconds measured on 10–11 November 2026 on one thread of the course
workstation (Intel i9-10900, with other work using 10–47% of it); expect similar times on a
recent laptop. The rebalancing times do not include the first run's download, and
`run_table5.py --check-eps 1e-11` took 74 minutes on 15 Nov 2026, with the penalty tuned on the full rule (n = 99 alone takes about 52 minutes).

| Frame(s) | Command (from the folder) | Writes to `output/` | Full | `--quick` |
|---|---|---|---|---|
| Results: value function; Results: optimal policy | `margin_dp/solve_margin_dp.py` | `valueFunction.npy`, `optimal_n.npy`, `figDP1_policy.csv`, `figDP3_value.csv`, `grid.json` | 646 | 9 |
| Results: optimal policy (the flat 1-month curve) | `margin_dp/flat_policy_check.py` | `flat_policy_check.json` | 197 | 39 |
| Worked example (five frames) | `lsm/lsm_worked_example.py` | (prints) | 2 | — |
| American put at scale; Illustration: the regression step / the exercise decision | `lsm/lsm_american_put.py` | (prints) | 2 | — |
| All LSM frames, with plots and a sandbox | `lsm/american_put_lsmc.ipynb` | (in the notebook) | 15 | — |
| Path-dependent option; Results: two specifications; Results: out-of-sample pricing | `asian/asian_lsmc.py` | (prints) | 4 | — |
| Results: out-of-sample pricing (bias against paths) | `asian/path_sweep.py` | `asian_path_sweep.json` | 96 | 2 |
| Results, p.2 – p.4 | `asian/exercise_region.py` | `asian_region_*.csv`, `asian_boundary.csv`, `asian_cloud.csv`, `asian_region.json` | 4 | — |
| Reproduction: cost vs. asset count; Why MvD wins | `kritzman/run_table5.py` | `results_assetclass.json`, `results_french.json` | 4,434 with `--check-eps 1e-11` (74 min; 15 Nov 2026) | 24 |
| Two assets: the no-trade region | `kritzman/dp2_discounted.py` | `results_dp2.npz` | 183 | 13 |
| Three assets: the no-trade region | `kritzman/notrade3.py` | `notrade3.json` | 1,992 | 70 |
| Factor tilts: long-run cost vs. MvD | `kritzman/factor_tilts.py` | `factor_tilts.json` | 1,130 | 33 |
| Reproduction: cost vs. asset count (PNG) | `kritzman/plot_rebalancing.py` | `cost_vs_asset_count.png` | 2 | 2–5 |
| Why MvD wins: trading vs. sub-optimality (PNG) | `kritzman/plot_rebalancing.py` (same run) | `why_mvd_wins.png` | (same run) | (same run) |
| Two assets: the no-trade region (PNG) | `kritzman/plot_rebalancing.py` (same run) | `two_assets_no_trade_region.png` | (same run) | (same run) |
| Three assets: the no-trade region (PNG) | `kritzman/plot_rebalancing.py` (same run) | `three_assets_no_trade_region.png` | (same run) | (same run) |

`plot_rebalancing.py` runs no simulation: one run (2 to 5 seconds, measured on 14 November
2026) draws all four figures from the files saved by `run_table5.py`, `dp2_discounted.py` and
`notrade3.py`, so run those first. With `--quick` it reads their `--quick` files and writes to
`./output_quick`.

### How the output files are written
Each run also writes a run record `<name>_run.txt` with
its parameters and the files it wrote (for example `solve_margin_dp_run.txt`,
`run_table5_french_run.txt`, `notrade3_quick_run.txt`). A run writes its files first to a
temporary folder of its own inside the output folder (`.staging_<name>_` followed by random
characters). When it has finished, it checks that each earlier file it will replace or remove
can be changed: a file that is read-only, or open in a program that locks it (such as Excel),
stops the run before anything is moved. It then moves the new files into place and removes the
files of an earlier run that it did not rewrite (for example `margin_dp.png` after a run
without `--plot`); the console names them. A run counts as published once every new file is
in place and the run is marked complete; an error after that writes no failure record. If a
run fails before that point, it writes `<name>_failed.txt` with the error (if the output folder
can be written) and puts the earlier files back. If it cannot, an earlier version may stay in
the `previous/` folder of the temporary folder, which is then kept, or a newly added file may
stay in the output folder; the failure record (or the console, if the record cannot be written)
names what remains. A run killed outright can leave its temporary folder behind; if it was
killed while moving files, the output folder can mix two runs and the earlier files are in that
folder's `previous/` subfolder. Before deleting a leftover temporary folder, check its
`previous/` subfolder: it may hold the only copy of an earlier output, so move any files you
want back into the output folder first (or run the script again), then delete the folder. Each
script owns a fixed list of file names in its output folder
and never touches other files. All this is done by `run_outputs.py` at the kit's root, which
the scripts import, so keep the kit's folders together. The names (each also with
`_run.txt` and `_failed.txt` after the run name):

| Script | Run name | Files |
|---|---|---|
| `solve_margin_dp.py` | `solve_margin_dp` (`solve_margin_dp_quick`) | the five files above, `policy_at_months.csv` (only when `--months` is not 1, 12, 36 or 60) and `margin_dp.png` |
| `flat_policy_check.py` | `flat_policy_check` (`_quick`) | `flat_policy_check.json` (`flat_policy_check_quick.json`) |
| `exercise_region.py` | `exercise_region` | the five files above and `asian_region.png` |
| `path_sweep.py` | `path_sweep` (`_quick`) | `asian_path_sweep.json` (`asian_path_sweep_quick.json`) |
| `run_table5.py` | `run_table5_assetclass`, `run_table5_french`, `run_table5_n100_history` | one JSON file each (see Part 2) |
| `dp2_discounted.py` | `dp2_discounted` (`_quick`) | `results_dp2.npz` (`results_dp2_quick.npz`) |
| `notrade3.py` | `notrade3` (`_quick`) | `notrade3.json` (`notrade3_quick.json`) |
| `factor_tilts.py` | `factor_tilts`, `factor_tilts_decile`, `factor_tilts_bm25` (each `_quick`) | the JSON file of the same name |
| `plot_rebalancing.py` | `plot_rebalancing` (`plot_rebalancing_quick`, in `output_quick/`) | `cost_vs_asset_count.png`, `why_mvd_wins.png`, `two_assets_no_trade_region.png`, `three_assets_no_trade_region.png` |

## Part 1 — grid DP with a margin constraint (`margin_dp/`)
Frames *Numerical example: parameters*, *Results: value function*, *Results: optimal
policy*. `python solve_margin_dp.py` solves the 60-month problem on the slide's grids and writes:
- `valueFunction.npy`: the numerical value function Ĵ at t = 0, indexed [X-grid node, W-grid node];
- `optimal_n.npy`: the optimal position per unit of wealth n* = θ*/W, indexed
  [months left − 1, X node, W node]; at W = 1, θ* = n*;
- `figDP1_policy.csv`: θ* at W = 1 against X with 1, 12, 36 and 60 months left, raw and
  smoothed with the 9-point moving average the slide plots;
- `figDP3_value.csv`: the (W, X, Ĵ) mesh the slide plots (W < 2, every third X node);
- `grid.json`: the grid sizes and spacings, and `W_at_slice`, the wealth of the plotted slice;
- `policy_at_months.csv`, only when `--months` is not 1, 12, 36 or 60: θ* at W = 1 against X with
  `--months` months left, raw and smoothed (`figDP1_policy.csv` keeps the slide's horizons up to
  `--months`). Like every output file, it is removed by a later run that does not write it.

`--plot` also saves `margin_dp.png`. There is no randomness. The parameters (Γ, m, a, σ,
dt, T) and the grids (N_W, N_n, the X spacing) are at the top of the script; `--N_W`,
`--N_n` and `--months` change the grids and the horizon from the command line. The policy is
plotted at W = 1, so W = 1 must be a node of the wealth grid on [0, 5]: `N_W − 1` must be a
multiple of 5 (101, 201, 501, …). Other values are rejected before the solve starts, with this
explanation.

*Why is the 1-month curve flat near X = 0?* `python flat_policy_check.py` solves the last
month alone on finer and finer wealth grids. At the slide's wealth spacing of 0.05, θ* = 0
on 15 X nodes (|X| ≤ 0.050); at 0.025 on 7 nodes, at 0.01 on 3, and at 0.005 only at
X = 0 itself, where the expected change in the spread is zero. The flat stretch comes from
interpolating the terminal utility linearly between wealth nodes: W = 1 is a node, the
interpolated utility has a kink there, and a small position, whose payoff straddles the
kink, looks worse than none.

## Part 2 — approximate DP for rebalancing (`kritzman/`)
| Frame | Run | You get |
|---|---|---|
| *Performance comparisons* | — | Kritzman, Myrgren & Page (2009), Table 5, quoted from the paper (archived image `Legacy/exhibits_superseded/Kritzman_Tbl5.pdf`; all 104 cells equal Table 5 of KMP (June 2008 manuscript), p.18). |
| *Reproduction: cost vs. asset count*, *Why MvD wins: trading vs. sub-optimality* | `python run_table5.py` | `results_assetclass.json` (n = 2–5) and `results_french.json` (n = 10, 25, 50, 99): trading, sub-optimality and total cost in bps (each row `[trading, sub-optimality, total]`; MvD rows add the tuned penalty and the count of failed solves, and `MvD_solver` gives the solver's status counts and largest residuals) for MvD, the eight bands, the three calendars, and DP at n = 2. `--part assetclass` or `--part french` runs one half. The slide's DP points at n = 3–5 are the paper's. |
| *Two assets: the no-trade region* | `python dp2_discounted.py` | `results_dp2.npz`: the discounted-DP no-trade band (`dp_band`), the MvD band (`mvd_band`), the target; both bands are printed. |
| *Three assets: the no-trade region* | `python notrade3.py` | `notrade3.json`: the tuned penalties, the two no-trade regions (hull vertices, in percentage points of weight), and the gain of two penalties over one, on the tuning paths and on fresh paths. The regions are convex hulls of the no-trade points on a 121 × 121 mesh spaced 0.27 percentage points; an independent audit (Astra, 14 Nov 2026) computed the exact edges up to about 0.25 percentage points further out, so read the figure for its shape. |
| *Factor tilts: long-run cost vs. MvD* | `python factor_tilts.py` | `factor_tilts.json` and a printed table: MvD's long-run cost, the tilted policy's, the gain and its standard error, the trading / sub-optimality split, and how the directions v_k load on size and book-to-market. `--case decile` or `--case bm25` runs one universe, into `factor_tilts_<case>.json`. |
| *Reproduction: cost vs. asset count*, *Why MvD wins: trading vs. sub-optimality*, *Two assets: the no-trade region*, *Three assets: the no-trade region* (PNG versions) | `python plot_rebalancing.py` | Four PNGs drawn with matplotlib from the saved results of the three scripts above, named after the frames and with the slides' titles, axis labels and units. DP at n = 3–5 is marked as quoted from KMP's Table 5; the kit computes DP at n = 2 only. No simulation is run. `--quick` reads the `--quick` results (`output_quick/results_*.json`, `output/results_dp2_quick.npz`, `output/notrade3_quick.json`) and writes to `output_quick/`; `--indir` and `--outdir` change the folders. A missing input file stops the run with the name of the script that writes it. The slides' TikZ figures are drawn by staff scripts from the same files, so the PNGs show the same data in a slightly different layout. |

### How the costs are counted
As in KMP's Table 5, every rebalancing exhibit charges, each
month, the trading cost of that month's trade plus the mean-variance certainty-equivalent loss
of drifting from the mean-variance optimal target φ* (risk aversion 7.5). KMP's figure of merit
averages exactly these two terms (CEC^MV + TC, eq. 12, p.11 of KMP (June 2008 manuscript)); their log CEC (eq. 2) is the general definition, not the measure behind Table 5. The kit
charges the loss *annualized*, (γ/2)(φ − φ*)′Σ_annual(φ − φ*), for the weights held entering
the month (it is not divided by 12; `costs.cec_mv`); KMP do not state the horizon of theirs. *Reproduction* and *Why MvD wins* sum these
charges over 24-month paths and also charge the weights bought by the month-24 trade
(`run_table5.CHARGE_FINAL`). Every path starts on target, so this is one reading of KMP's eq. (4):
each month's loss is charged on the weights chosen that month, and all 24 trades and all 24
holdings count, for every rule (KMP do not state whether the first decision follows a month of
drift, and their appendix exhibits do not settle it). Without that last charge, a month-24 trade
would buy nothing: the DP, which knows the horizon, would skip it, while MvD, the bands and the
calendars, which do not, would pay for it; the scored problem would in effect be 23 months long
(see `simulate.py`). With the charge, the month-24 trade buys one month of lower loss; the DP still
mostly declines it, which is worth about 0.12 bps against MvD at n = 2, the end-of-horizon
advantage of a finite-horizon DP over stationary rules (in this kit; KMP do not state their DP's
terminal rule). Our n = 2 DP (6.82 bps) does not reproduce
KMP's reported 6.31. The long-run exhibits discount them at 0.98 a month and sum them
over a finite number of months, which truncates the infinite horizon: the MvD penalties of
*Two assets*, *Three assets* and *Factor tilts* are tuned on 120-month paths; the three-asset
gain is scored on 120-month paths and the factor tilts on 200-month paths (0.98^120 ≈ 0.09
and 0.98^200 ≈ 0.02 of the weight are left out). The totals are indices for comparing rules,
not cumulative economic costs over a calendar period. The two-asset DP charges the end-of-month
trade at the same date as that month's loss, as the MvD scorer does.

`factor_tilts.py` prints, for the deciles, a gain of 0.248 bps (SE 0.003) on MvD's
9.40 bps, 2.6%; for the 25 size × B/M portfolios, 0.468 bps (SE 0.004) on 14.80 bps, 3.2%.
The SE is across the 8 evaluation banks for one tuning draw (seed 999); re-tuning on
seeds 998 and 997 moved the gains within 0.248–0.259 and 0.468–0.475 bps in the June 2026
research run. `notrade3.py` prints a gain of 1.27% (SE 0.12%) of MvD's cost on fresh
paths, and 1.03% on the tuning paths, with both rules tuned on the tuning paths only. That SE is the delta-method one for a ratio of two
path means: it includes the variation of MvD's own cost in the denominator.

How `run_table5.py` works: the MvD penalty is tuned with the full rule on
300 (asset classes) or 400 (French) tuning paths, seed 999; MvD is then evaluated with the
same convex QP on the first 3,000 of 5,000 (asset classes) or 2,500 of 3,000 (French)
evaluation paths, seed 12345; bands and calendars use all evaluation paths. The QP is solved
by OSQP, called directly (`simulate.eval_mvd_qp`, set up once and warm-started each month),
with `eps_abs = eps_rel = 1e-9` and at most 100,000 iterations; a solve that does not
end "solved" counts as failed and that month is left untraded (none failed in the slide's
run, in tuning or in evaluation; the tuning counts are `MvD_tuning.failed_solves` in the JSON). Calling OSQP through CVXPY (`simulate.eval_mvd_cvxpy`) gives the same totals to 1.2e-4 bps
or better but is 9–40 times slower at small n, because of CVXPY's per-solve overhead. `python run_table5.py --check-eps 1e-11` also scores every MvD case again, on the same
paths, with an independent interior-point solver, Clarabel (installed with cvxpy), at tolerance
1e-11, and reports in `MvD_check` whether each plotted MvD number agrees to two decimals
(it did for every case on the slide; the largest difference in a total was 2.8e-6 bps, and in a
trading or sub-optimality component 2.3e-5 bps, both at n = 99, and every solve of both solvers ended successfully). A second solver is used because OSQP,
called through cvxpy at 1e-11, stopped at its iteration limit on most solves of the two-asset case
that was tried.

How the MvD penalty is tuned: on the tuning paths only, over a geometric grid (0.02–0.6 for the
asset classes, 0.02–1.5 for the French proxy), scoring each penalty with the full MvD rule
(`simulate.eval_mvd_qp`). The kit's
rule for every tuning grid: if the best penalty is an end of the grid, the script prints a note, extends the grid beyond that end
(24 more points, spanning a factor of 8) and searches again, until the best penalty is inside the
grid (`simulate.bracketed_search`). No Table 5 case needs an extension; the n = 99 penalty is
1.343, point 39 of 40, where MvD costs 9.43 bps on the evaluation paths. The grid, its costs and
the position of the chosen penalty are saved as `MvD_tuning` in the JSON. The result is the best
grid point, not an exact optimum. Until 15 Nov 2026 the grid was scored with a fast *diagonal
approximation* of the rule (`simulate.eval_mvd_diag`, which ignores correlations). That proxy
picked penalties that were too high at every n; scored with the full rule on the same paths, the
full-rule tuning saves 0.01 to 0.21 bps at n = 2–5 (0.03, 0.01, 0.09, 0.21) and 0.16 to 1.14 bps
for the Ken French cases (n = 99: 9.91 → 9.43 bps, penalty 1.945 → 1.343). The long-run
scripts (`dp2_discounted.py`, `notrade3.py`, `factor_tilts.py`) score their grids with the
actual rule and use the same extension; for the three-asset MvD baseline it moves the penalty
from 0.14, the end of the first grid, to 0.153. The three-asset two-penalty search then covers
the grid around the first MvD value as well as the one around the final value, so moving the
grid never drops a candidate; it keeps the pair (0.366, 0.214) from the first grid, which costs
less on the tuning paths than the best pair of the re-centred grid.

Shared engine: `costs.py` (trading and sub-optimality costs), `simulate.py` (seeded return
paths; band, calendar and MvD rules), `dp.py` (finite-horizon DP for two assets),
`data_assetclass.py` (the paper's asset-class inputs), `data_french.py` (Ken French
portfolios), and the penalty-policy helpers `vfa_lsmc.py`, `vfa_factor.py`,
`vfa_routeB_lsmc.py`, `vfa_floorrank.py`. The code uses the slides' notation: weights `phi`,
target `phi_star` (φ*), drifted weights `phi_minus` (φ⁻), per-asset trading costs `tau` (τ),
risk aversion `gamma`, the MvD weight `penalty`. `vfa_floorrank.py` takes `gamma` as a
required argument, so a changed `GAMMA` in `factor_tilts.py` is used both to tune and to score.
The `vfa_` names come from earlier research on value-function approximation (now in `Legacy/`);
what remains in `vfa_lsmc.py` is the simplex geometry (`tangent_basis`) and the fast starting
penalty, and in `vfa_routeB_lsmc.py` the greedy QP (`osqp_greedy`) and the long-run scorer
(`eval_Jinf`).

### Modification map: trying another objective
The sub-optimality charge is the quadratic
mean-variance loss (γ/2)(φ − φ*)′Σ(φ − φ*), but it is not written in one place. The MvD rule
uses the same loss in its per-period objective, as the slide "Approximate DP" states for our
reproduction (KMP's rule, eq. 7, p.7 of KMP (June 2008 manuscript), writes CEC there without
saying which); the scorer uses it too, and there it is KMP's own Table 5 measure.
`costs.cec_mv` is used only by the older SLSQP evaluator `simulate.eval_mvd`, which no slide
uses. The rules and scorers on the slides write the same quadratic out themselves:
- `simulate.py`: `_cec_mv_vec` (line 120, used by the band and calendar scorer), `eval_mvd2`
  (line 195), the Hessian of `eval_mvd_qp` (line 320) and its scorer (line 338), the CVXPY
  objective of `eval_mvd_cvxpy` (line 258) and its scorer (line 276), and `eval_mvd_diag`
  (line 365);
- `dp.py`: `_cec_grid` (line 50) and `simulate_policy` (line 109, and line 123 for the final charge);
- `vfa_factor.py`: `_make_osqp` (line 54, the Hessian γΣ of the greedy QP);
- `vfa_routeB_lsmc.py`: `osqp_greedy` (line 24, the same Hessian) and `eval_Jinf` (line 58, the
  scorer).

To try another objective, change the rule that chooses the trades and the scorer that charges
the costs together, so that what the rule optimizes and what the scorer counts stay the same.
A non-quadratic objective also needs a different solver than the QPs above.

### Data
The large-n points of *Reproduction* and *Why MvD wins* and the two universes of
*Factor tilts* use four daily return files from the Kenneth R. French Data Library. The kit
does not include them. The first run that needs a file downloads it from
`https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/` followed by the file name, saves
it in `kritzman/data/` and uses that copy from then on; `python data_french.py --download`
(from `kritzman/`) fetches all four at once. To keep the files in another folder, set the
environment variable `FRENCH_DATA_DIR` to it.

| File | Size | Used by | SHA-256 of the slides' copy |
|---|---|---|---|
| `49_Industry_Portfolios_daily_CSV.zip` | 4.2 MB | `run_table5.py` (n = 10, 25, 50) | `4ecc6d673fe658b4971f164d827ba9538313a5ce888ca4522684e8512ca08b37` |
| `100_Portfolios_10x10_daily_CSV.zip` | 15.7 MB | `run_table5.py` (n = 99) | `bdf3f8d9243b83955ff7c54ba57649d35e39139ec7150e4586f8590b03562843` |
| `Portfolios_Formed_on_ME_Daily_CSV.zip` | 1.6 MB | `factor_tilts.py` (size deciles) | `f732b1d50597cc5f60975efc54ddcbe1af39028eeef4621dc1ba0714314a7ffb` |
| `25_Portfolios_5x5_Daily_CSV.zip` | 4.0 MB | `factor_tilts.py` (25 size × B/M) | `d4e02b33f4605d32f84f2b035c5a8f7e8f1f550835d330a47aa837cb44f274b0` |

The four files total about 25 MB, so the download should take well under a minute on a
typical connection (an estimate: the download itself was not timed). `notrade3.py` and
`dp2_discounted.py` use the paper's asset-class inputs and download nothing. Every file, on
download and each time it is read, is compared with the SHA-256 above, the copy the slides
were computed from (downloaded 16–17 June 2026; data end on 30 April 2026). A matching
download prints "it is the file the slides used". Ken French revises past returns from time
to time; if a file differs, a warning says so, and your large-n numbers may then differ
slightly from the slides. The pinned end of the estimation window (`END_DATE = 20260430` in
`data_french.py`) keeps the window the same, which limits the difference but does not remove
it. If a download fails (no internet, or the address has changed), the script stops with the
reason and saves nothing; download the file in a browser from the Data Library and put it in
`kritzman/data/`.

The covariance uses the last 252 complete trading days on or before `END_DATE`: 30 April 2025
– 30 April 2026 for every universe on the slides. The slide's largest universe, labelled 99,
is the 10 × 10 size × book-to-market file less one portfolio, ME9 BM10, which has missing
values on 42 of those 252 days (and on 250 of the 502 trading days from 30 April 2024 to
30 April 2026). Keeping it would leave 252 complete days spread over two years.
`python run_table5.py --n100-history` scores that earlier 100-portfolio construction, for
comparison only, into `results_french_n100_history.json`; it is not on the slide. The daily
sample covariance is scaled to monthly (× 21) and shrunk toward its diagonal; the shrinkage
coefficient comes from the closed-form formula of the OAS estimator (Chen, Wiesel, Eldar and
Hero 2010), which was derived for a different target, so it is an OAS-inspired choice with no
claim of optimality. The script prints the coefficient and the condition numbers before and
after.

## Part 3 — Longstaff–Schwartz (`lsm/`)
| Frame | Run | You get |
|---|---|---|
| *Worked example: American put (8 paths)*, *... OLS regression at t=2*, *... exercise decision at t=2*, *... backward step at t=1*, *... estimated exercise policy* | `python lsm_worked_example.py` | The tables and the option value 0.1144. No randomness. The script prints exact least-squares values; the slides print the values as published in Longstaff and Schwartz (2001, p. 117), which differ in the last digit (the exercise decisions are the same). Pages: paths p. 116; regression and decision at t = 2 p. 117; t = 1 and the stopping rule p. 119; value p. 120. |
| *American put at scale (strike 90)*, *Illustration: the regression step*, *Illustration: the exercise decision* | `python lsm_american_put.py` | The in-sample LSM price of the 12-date put (200,000 paths, seed 1, 8.5195), a binomial (CRR, 3,000 steps) price of the American put for reference (8.6030), and the in-sample exercise boundary S* = 69.01 of the illustration (4,000 paths, seed 7, date 9). |
| All of the above, with plots and a sandbox | `american_put_lsmc.ipynb` | Reproduces the three rows above, checks that its engine matches `lsm_american_put.py` to within 1e-9, then lets you change the parameters and the basis and compare in-sample with out-of-sample prices. |

The illustration's data: `from lsm_american_put import lsm_price`, then
`_, snap = lsm_price(N=4000, capture_step=9, seed=7)`; `snap` holds the in-the-money prices
`S`, the discounted future cash flow `DCF`, the fitted continuation `cont`, the intrinsic
value `exer`, the decision `do` and the coefficients `b` on 1, x, x², x³ with x = S/K.
S* = `snap["S"][snap["do"]].max()` is in-sample: it is read off the paths the regression was fitted on.

To rebuild the notebook from source: `python build_notebook.py` writes
`american_put_lsmc_built.ipynb` (it refuses to overwrite the shipped notebook, under any path
that names it); then
`jupyter nbconvert --to notebook --execute american_put_lsmc_built.ipynb --output american_put_lsmc_built_run.ipynb`.

## Part 4 — path-dependent (Bermudan-Asian) put (`asian/`)
| Frame | Run | You get |
|---|---|---|
| *Path-dependent option*, *Results: two specifications*, *Results: out-of-sample pricing* | `python asian_lsmc.py` | For Spec 1 (average only) and Spec 2 (price and average): the in-sample price on 100,000 paths (seed 1), and the out-of-sample price with a 95% interval on 10,000 fresh paths (seed 2). |
| *Results: out-of-sample pricing* (bias against the number of paths) | `python path_sweep.py` | In-sample and out-of-sample prices and their gap for 1,000 to 100,000 fitting paths, averaged over replications with distinct seeds. The gap for Spec 2 is 0.41 (SE 0.08) at 1,000 paths, 0.14 (0.06) at 3,000 and 0.03 (0.02) at 100,000; Spec 1's is 0.19 (0.07), 0.07 (0.04) and 0.03 (0.02). The SEs are across independent fits, conditional on the common evaluation set (seed 2), whose own sampling error they leave out. |
| *Results, p.2* to *Results, p.4* (exercise region at t = 1) | `python exercise_region.py` | The region in (S, A) and in (S, A/S), the boundary and the in-the-money cloud as CSV files; `--plot` draws the three panels. The fit uses the first 60,000 of the 100,000 pricing paths (same seed), so the region is the in-sample rule. `asian_region.json` records the fit's N, seed and week. |

Exercise is allowed from week 10 (t = 10/52), when the 10-week average first covers weeks 1–10.

## Seeds
| Purpose | Seed | Where |
|---|---|---|
| Evaluation paths | 12345 (factor tilts: also 101, 202, …, 707) | `kritzman/*`; notebook out-of-sample check |
| Tuning paths | 999 | `kritzman/*`; notebook policy fit for the out-of-sample check |
| DP return draws | 0 | `kritzman/dp.py`, `kritzman/dp2_discounted.py` |
| American put at scale | 1 | `lsm/lsm_american_put.py` |
| LSM illustration (date 9, 4,000 paths) | 7 | `lsm_price(N=4000, capture_step=9, seed=7)` |
| Asian in-sample / out-of-sample | 1 / 2 | `asian/asian_lsmc.py`; `exercise_region.py` reuses the first 60,000 seed-1 paths |
| Asian path sweep | fit 10–29, evaluation 2 | `asian/path_sweep.py` |

Every simulation takes an explicit seed (`np.random.default_rng(seed)`); nothing uses an
unseeded global generator, and tuning and evaluation seeds differ. `default_rng(s)` with
more draws extends the same sequence: the first draws are shared, so "fit on seed s,
evaluate on seed s with more paths" would reuse random draws, and the evaluation would not
be independent.

## What to change and what to expect
The parameters are in one block at the top of each script, under the slides' symbols. The
expectations below follow from the models; not every variation was run.

- Margin DP (`solve_margin_dp.py`: `Gamma`, `m`, `a`, `sigma`, `T`; grids `N_W`, `N_n`).
  A smaller `m` loosens the margin limit |θ| ≤ W/m, so the policy curves reach further
  (they are capped at ±1/m). Lower risk aversion `Gamma` tends to make positions larger, but
  not at every grid point: on a coarse control grid some positions do not move, and where the
  margin bound binds they cannot grow. A finer wealth grid shrinks the flat stretch of the 1-month curve; it is gone at
  `N_W = 1001` (see `flat_policy_check.py`). Run time grows in proportion to `N_W` and `N_n`;
  use `--quick` or `--months 12` while experimenting.
- Longstaff–Schwartz (the notebook's `SAND` dictionary, `family` and `degree`). More
  paths `N` shrink the gap between in-sample and out-of-sample prices; more exercise dates
  `T` tend to move the Bermudan price up toward the American (CRR) price (not for every
  change of `T`: see the notebook); raw, unnormalised bases blow up the condition number.
- Asian put (`asian_lsmc.py`: `K`, `sigma`, `r`, `navg`). `path_sweep.py` shows the
  in-sample bias falling with the number of paths. Comparing Spec 1 and Spec 2 shows what
  conditioning on the current price is worth.
- Rebalancing (`data_assetclass.py`: `TAU`, `SIGMA_ANN`, `CORR`, `PHI_STAR`;
  `run_table5.py` and the other scripts: `GAMMA`, path counts). Higher trading costs `TAU`
  widen the no-trade bands and raise every strategy's cost; a lower risk aversion `GAMMA`
  makes drifting cheaper, so the tuned penalty falls and the bands widen.
  `data_french.END_DATE` moves the estimation window of the large-n cases. To use newer data,
  delete the files in the data folder (`kritzman/data/`, or the folder named by
  `FRENCH_DATA_DIR` if you set it) so that they are downloaded again, and set `END_DATE`
  to a later date; the numbers will then differ from the slide's.
