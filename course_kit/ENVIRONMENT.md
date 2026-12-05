# Environment the shipped numbers were produced in

Regenerated on 8–9 November 2026, and again on 10–11 November 2026 after the second review
(Claude Code session `writer-dpnum`), on the course workstation, each time verified from a fresh
copy. Package versions recorded with `importlib.metadata` from the interpreter that ran the kit
(checked again on 10 November).

| Item | Value |
|---|---|
| Interpreter | CPython 3.12.10 (64-bit), `C:\Users\lkogan2\AppData\Local\Programs\Python\Python312\python.exe` |
| OS | Windows 10 Enterprise 10.0.19045 |
| Threads | `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` (one-thread BLAS) |
| BLAS | scipy-openblas 0.3.31 (bundled with numpy) |
| Gurobi | not used by this kit (gurobipy 13.0.2 is installed on the machine but nothing imports it; no licence needed) |

The packages the kit uses directly, and those its notebook execution relies on, with what
uses them (a selection; the full dependency closure is the next table):

| Package | Version | Used by |
|---|---|---|
| numpy | 2.4.6 | everything |
| scipy | 1.17.1 | `kritzman/` (`scipy.optimize`, `scipy.sparse`, `scipy.spatial`), `costs.py` |
| cvxpy | 1.9.1 | `kritzman/run_table5.py --check-eps` (the MvD QP through CVXPY, the cross-check) |
| osqp | 1.1.3 | `kritzman/` (the MvD QP of `run_table5.py`, called directly; the greedy QP) |
| clarabel | 0.11.1 | `kritzman/run_table5.py --check-eps` (the independent check; installed with cvxpy) |
| matplotlib | 3.10.9 | the notebook, and the `--plot` options |
| pandas | 3.0.3 | the notebook (tables) |
| nbformat | 5.10.4 | `lsm/build_notebook.py` |
| nbconvert | 7.17.1 | executing the notebook |
| ipykernel | 7.3.0 | executing the notebook |
| nbclient | 0.11.0 | executing the notebook (used by nbconvert) |
| jupyter-client | 8.9.1 | executing the notebook (the kernel connection) |
| traitlets | 5.15.1 | executing the notebook |
| pyzmq | 27.1.0 | executing the notebook (kernel messaging) |
| Pillow | 12.2.0 | matplotlib (writing the PNG figures) |
| contourpy | 1.3.3 | matplotlib (the contour plot of `margin_dp/solve_margin_dp.py --plot`) |

The full dependency closure of the ten declared packages (numpy, scipy, cvxpy, osqp, clarabel,
matplotlib, pandas, nbformat, nbconvert, ipykernel): 70 installed distributions, generated on
14 November 2026 from `importlib.metadata` by following each package's declared requirements
(optional extras and requirements whose environment markers do not apply on this machine are
left out). Some are declared dependencies that a given entry point never imports.

| Package | Version | Required by |
|---|---|---|
| asttokens | 3.0.1 | stack-data |
| attrs | 26.1.0 | jsonschema, referencing |
| beautifulsoup4 | 4.15.0 | nbconvert |
| bleach | 6.4.0 | nbconvert |
| cffi | 2.0.0 | clarabel |
| clarabel | 0.11.1 | declared |
| colorama | 0.4.6 | ipython |
| comm | 0.2.3 | ipykernel |
| contourpy | 1.3.3 | matplotlib |
| cvxpy | 1.9.1 | declared |
| cycler | 0.12.1 | matplotlib |
| debugpy | 1.8.21 | ipykernel |
| decorator | 5.3.1 | ipython |
| defusedxml | 0.7.1 | nbconvert |
| executing | 2.2.1 | stack-data |
| fastjsonschema | 2.21.2 | nbformat |
| fonttools | 4.63.0 | matplotlib |
| highspy | 1.14.0 | cvxpy |
| ipykernel | 7.3.0 | declared |
| ipython | 9.8.0 | ipykernel |
| ipython_pygments_lexers | 1.1.1 | ipython |
| jedi | 0.20.0 | ipython |
| Jinja2 | 3.1.6 | nbconvert, osqp |
| joblib | 1.5.3 | osqp |
| jsonschema | 4.26.0 | nbformat |
| jsonschema-specifications | 2025.9.1 | jsonschema |
| jupyter_client | 8.9.1 | ipykernel, nbclient |
| jupyter_core | 5.9.1 | ipykernel, jupyter_client, nbclient, nbconvert, nbformat |
| jupyterlab_pygments | 0.3.0 | nbconvert |
| kiwisolver | 1.5.0 | matplotlib |
| MarkupSafe | 3.0.3 | Jinja2, nbconvert |
| matplotlib | 3.10.9 | declared |
| matplotlib-inline | 0.2.2 | ipykernel, ipython |
| mistune | 3.3.1 | nbconvert |
| nbclient | 0.11.0 | nbconvert |
| nbconvert | 7.17.1 | declared |
| nbformat | 5.10.4 | declared |
| nest-asyncio2 | 1.7.2 | ipykernel |
| numpy | 2.4.6 | declared |
| osqp | 1.1.3 | declared |
| packaging | 26.2 | ipykernel, matplotlib, nbconvert |
| pandas | 3.0.3 | declared |
| pandocfilters | 1.5.1 | nbconvert |
| parso | 0.8.7 | jedi |
| pillow | 12.2.0 | matplotlib |
| platformdirs | 4.10.0 | jupyter_core |
| prompt_toolkit | 3.0.52 | ipython |
| psutil | 7.2.2 | ipykernel |
| pure_eval | 0.2.3 | stack-data |
| pycparser | 3.0 | cffi |
| Pygments | 2.20.0 | ipython, ipython_pygments_lexers, nbconvert |
| pyparsing | 3.3.2 | matplotlib |
| python-dateutil | 2.9.0.post0 | jupyter_client, matplotlib, pandas |
| pyzmq | 27.1.0 | ipykernel, jupyter_client |
| qdldl | 0.1.9.post1 | cvxpy |
| referencing | 0.37.0 | jsonschema, jsonschema-specifications |
| rpds-py | 2026.5.1 | jsonschema, referencing |
| scipy | 1.17.1 | declared |
| scs | 3.2.11 | cvxpy |
| setuptools | 70.2.0 | osqp |
| six | 1.17.0 | python-dateutil |
| soupsieve | 2.8.4 | beautifulsoup4 |
| sparsediffpy | 0.3.0 | cvxpy |
| stack-data | 0.6.3 | ipython |
| tornado | 6.5.7 | ipykernel, jupyter_client |
| traitlets | 5.15.1 | ipykernel, ipython, jupyter_client, jupyter_core, matplotlib-inline, nbclient, nbconvert, nbformat |
| typing_extensions | 4.15.0 | beautifulsoup4, jupyter_client, referencing |
| tzdata | 2026.2 | pandas |
| wcwidth | 0.8.1 | prompt_toolkit |
| webencodings | 0.5.1 | bleach |

Not installed on this machine: `notebook` and `jupyterlab`, so the notebook was executed with
`python -m nbconvert --execute` and never opened in a browser here. To open it yourself,
install one of them (`pip install notebook`).

## Why the versions matter
- The covariance estimate for the Ken French data uses BLAS matrix products, so a different
  BLAS or thread count can move the large-n results in the 14th digit.
- The MvD rule of `run_table5.py` (tuning and evaluation) calls OSQP directly
  (`simulate.eval_mvd_qp`; until 15 Nov 2026 through cvxpy), a first-order solver whose
  answer is only as accurate as its tolerance. The kit sets `eps_abs = eps_rel = 1e-9` and an
  iteration limit of 100,000 (`simulate.QP_EPS`, `simulate.QP_MAX_ITER`), records the status
  and residuals of every evaluation solve and the failed solves of every tuning grid point, and
  was checked against an independent solve with Clarabel (an interior-point solver installed
  with cvxpy, called through cvxpy) at tolerance 1e-11 (`python run_table5.py --check-eps 1e-11`):
  every plotted MvD number agreed to two decimals (15 Nov 2026: largest difference in a total
  2.8e-6 bps, in a component 2.3e-5 bps, at n = 99; every solve of both solvers succeeded). At OSQP's default tolerance the historical 100-portfolio total was 9.77 bps in the
  9 November run, against 9.52 at 1e-9 (and 9.52 with Clarabel at 1e-11), all with the penalty
  fixed at 1.5 (before the tuning grid was extended past its end), so a run that drops the
  explicit tolerance should not be expected to match the slide.
- Everything else (margin DP, Longstaff–Schwartz, the Asian put, the two- and three-asset
  no-trade regions, the factor tilts) reproduced bit for bit or to the printed precision;
  see `../figure_scripts/MANIFEST.json`.
