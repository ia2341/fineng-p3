"""07: choose each fund's hedge, and report it next to the unhedged book (T14).

Every candidate is a T6 policy (src/policies.py) reading T2's lattice delta and gamma table
(src.lattice.load_target) at one of two volatility inputs: the path's current GJR-GARCH-t
volatility sigma_t, or the GJR-GARCH-t forecast average over the remaining life
(src.policies.GarchAverageVol). Every contract ends by the frozen exercise rule
(src.exercise.load_frozen_rule), the same for the unhedged book and every hedge. Every account
runs through src.engine. For each fund:

1. Tune. On config.toml [hedge] n_train paths from rng("train", fund):
   - unhedged; daily delta; Leland's adjusted-volatility delta;
   - fixed no-trade band, half-width w over [hedge] fixed_band_w;
   - Whalley-Wilmott band, multiplier k over [hedge] whalley_wilmott_k;
   - scaled delta k x delta in a band of half-width w, by coordinate search (k with w held,
     then w with k held, scaled_rounds times, from k = 1 and the fixed band's best w);
   each at both volatility inputs, on common random numbers.
2. Choose, on the training paths. The lowest L, unless a simpler candidate is within
   [hedge] simpler_within_se paired standard errors of it (AGENTS.md, "Choosing a hedge");
   simpler means fewer tuned parameters, then the family order in [hedge] complexity, then the
   current volatility before the GARCH average. The runner-up is the best candidate on the
   training paths from another family.
3. Report. On n_paths("test") paths from rng("test", fund) (the paths 06_exercise_rule reports
   on), the best candidate of each family and volatility input, the chosen hedge and the
   unhedged book: E[C], SD(W), E[W], L and P* with standard errors, the P* split, and paired
   differences in L against the chosen hedge (src.engine.compare).
4. Check. The unhedged book's mean discounted payoff equals 06's F.exercise.value_lsmc (same
   paths, same rule); mean discounted hedging gains are zero within z_max SE for every reported
   candidate; P* = payoff + costs - gains + (gamma/2) Var(W) holds; the unhedged book pays no
   costs; the share of live states whose volatility the table clamps stays within
   [lattice.checks] max_clamp_share; the chosen parameter is not at the end of its grid. At
   full size the script stops if a check fails.

E[C] is the handout's C, the undiscounted sum of trading costs (src.engine.summarize). The
discounted sum, which enters P*, is registered as F.hedged.E_C_disc (open question 5).

Reads:  outputs/cache/02_lattice_grid_<fund>.npz (02), outputs/cache/06_exercise_rule_<fund>.npz
        (06), outputs/tables/garch_fits.csv (03), outputs/numbers/06_exercise_rule.csv (06's value
        on the test paths, for the check), config.toml [hedge] [simulation] [lattice.checks]
Writes: outputs/tables/hedge_train_grid, hedge_candidates, hedge_candidates_<fund>_report,
        hedge_choice, hedge_checks, hedge_clamp (each [_quick].csv),
        outputs/figures/hedge_frontier[_quick].png,
        outputs/runs/07_hedge_selection[_quick]_run.json, outputs/numbers/07_hedge_selection[_quick].csv
Seeds:  train (tuning and choice, [hedge] n_train paths); test (reported numbers)
"""
import hashlib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG, FUNDS, PATHS, fund, n_paths, quick_mode, rng  # noqa: E402
from src.distributions import q_schedule  # noqa: E402
from src.engine import influence_L, run_account, summarize  # noqa: E402
from src.exercise import load_frozen_rule  # noqa: E402
from src.hedge_choice import FAMILIES, LABELS, HedgeSpec  # noqa: E402
from src.lattice import load_target  # noqa: E402
from src.models import load_garch_params  # noqa: E402
from src.policies import GarchAverageVol, Leland  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.simulate import simulate_paths_with_info  # noqa: E402
from src.trading_calendar import contract_calendar  # noqa: E402

NAME = Path(__file__).stem
HC = CFG["hedge"]
QUICK = quick_mode()
SUFFIX = "_quick" if QUICK else ""
Z_MAX = float(HC["z_max"])
N_TRAIN = int(HC["n_train_quick"] if QUICK else HC["n_train"])
VOLS = list(HC["vol_inputs"])
WITHIN = float(HC["simpler_within_se"])
MAX_CLAMP = float(CFG["lattice"]["checks"]["max_clamp_share"])
TABLES = {k: f"hedge_{k}{SUFFIX}" for k in ("train_grid", "candidates", "choice", "checks", "clamp")}
FIGURE = f"hedge_frontier{SUFFIX}"

# figure colours: text inks, a recessive grid, categorical slots 1 to 5 in fixed order
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e8e8e8", "#9c9c9c"
SERIES = {"fixed_band": "#257de0", "whalley_wilmott": "#f47230", "scaled_target": "#00b894",
          "daily_delta": "#f2a600", "leland": "#ee7fac"}
MARKERS = {"fixed_band": "o", "whalley_wilmott": "s", "scaled_target": "^", "daily_delta": "D",
           "leland": "v"}


def src(kind: str) -> str:
    return f"outputs/tables/{TABLES[kind]}.csv"


def report_table(f: str) -> str:
    return f"hedge_candidates_{f}_report{SUFFIX}"


# ------------------------------------------------------------------------------------------
# Small tools
# ------------------------------------------------------------------------------------------

def paired_dL(W_a: np.ndarray, W_b: np.ndarray, gamma: float) -> tuple[float, float]:
    """L_a - L_b on the same paths and its paired SE (as src.engine.compare)."""
    L_a = -W_a.mean() + 0.5 * gamma * np.var(W_a, ddof=1)
    L_b = -W_b.mean() + 0.5 * gamma * np.var(W_b, ddof=1)
    d = influence_L(W_a, gamma) - influence_L(W_b, gamma)
    return float(L_a - L_b), float(np.std(d, ddof=1) / math.sqrt(len(d)))


def check(rows: list, f: str, name: str, value: float, bound: float, passed, criterion: str,
          note: str = "") -> None:
    """passed=None: reported without a pass or fail (quick runs, or no criterion)."""
    rows.append({"fund": f, "check": name, "value": value, "bound": bound,
                 "result": "reported" if passed is None else ("pass" if passed else "fail"),
                 "criterion": criterion, "note": note})


def simulate(run, n, cal, r, q, params, gen, label: str):
    paths, info = simulate_paths_with_info(n, cal, r, q, params, gen)
    run.param(**{f"sim_{label}_n_nonpositive_level": info.n_nonpositive_level,
                 f"sim_{label}_n_bad": info.n_bad})
    return paths


class Scorer:
    """Runs candidates on one path set and keeps each one's summary and per-path W."""

    def __init__(self, paths, ending, target, terms, params, keep=()):
        self.paths, self.ending, self.target = paths, ending, target
        self.terms, self.params = terms, params
        self.keep = set(keep)
        self.out: dict[str, dict] = {}

    def __call__(self, spec: HedgeSpec) -> dict:
        if spec.key in self.out:
            return self.out[spec.key]
        t0 = time.time()
        H = spec.policy(self.params).positions(self.paths, self.ending, self.target)
        res = run_account(self.paths, H, self.ending, self.terms["P"], self.terms["K"], self.terms["c"])
        del H
        s = summarize(res, self.terms["P"], self.terms["gamma"])
        item = {"spec": spec, "summary": s, "W": res.W, "seconds": time.time() - t0}
        if spec.key in self.keep:
            item["res"] = res
        self.out[spec.key] = item
        return item

    def L(self, spec: HedgeSpec) -> float:
        return self(spec)["summary"]["L"]


# ------------------------------------------------------------------------------------------
# Stages
# ------------------------------------------------------------------------------------------

def tune(score: Scorer) -> None:
    """Every candidate of step 1 on the training paths."""
    score(HedgeSpec("unhedged"))
    for v in VOLS:
        score(HedgeSpec("daily_delta", v))
        score(HedgeSpec("leland", v))
        for w in HC["fixed_band_w"]:
            score(HedgeSpec("fixed_band", v, w=float(w)))
        for k in HC["whalley_wilmott_k"]:
            score(HedgeSpec("whalley_wilmott", v, k=float(k)))
        bands = [HedgeSpec("fixed_band", v, w=float(w)) for w in HC["fixed_band_w"]]
        w_cur = min(bands, key=score.L).w
        k_cur = 1.0
        for _ in range(int(HC["scaled_rounds"])):
            k_cur = min((HedgeSpec("scaled_target", v, k=float(k), w=w_cur) for k in HC["scaled_k"]),
                        key=score.L).k
            w_cur = min((HedgeSpec("scaled_target", v, k=k_cur, w=float(w)) for w in HC["scaled_w"]),
                        key=score.L).w


def choose(score: Scorer, gamma: float) -> tuple[HedgeSpec, HedgeSpec, HedgeSpec, pd.DataFrame]:
    """(chosen, lowest-L, runner-up, training table) by step 2's rule."""
    items = list(score.out.values())
    best = min(items, key=lambda it: it["summary"]["L"])
    rows = []
    for it in items:
        d, se = paired_dL(it["W"], best["W"], gamma)
        it["dL_best"], it["se_dL_best"] = d, se
        it["eligible"] = d <= WITHIN * se
    chosen = min((it for it in items if it["eligible"]),
                 key=lambda it: (it["spec"].complexity, it["summary"]["L"]))
    others = [it for it in items if it["spec"].family not in (chosen["spec"].family, "unhedged")]
    runner = min(others, key=lambda it: it["summary"]["L"])
    for it in items:
        d, se = paired_dL(it["W"], chosen["W"], gamma)
        s = it["summary"]
        rows.append({**it["spec"].row(), "candidate": it["spec"].key, "n_paths": s["n_paths"],
                     "E_C": s["E_C"], "E_C_disc": s["E_C_disc"], "SD_W": s["SD_W"], "E_W": s["E_W"],
                     "L": s["L"], "se_L": s["se_L"], "Pstar": s["Pstar"],
                     "E_gains_disc": s["E_gains_disc"], "se_E_gains_disc": s["se_E_gains_disc"],
                     "dL_vs_lowest": it["dL_best"], "se_dL_vs_lowest": it["se_dL_best"],
                     "within_rule": it["eligible"], "dL_vs_chosen": d, "se_dL_vs_chosen": se,
                     "chosen": it is chosen, "lowest_L": it is best, "runner_up": it is runner,
                     "seconds": round(it["seconds"], 2)})
    tab = pd.DataFrame(rows).sort_values(["family", "vol_input", "k", "w"], na_position="first")
    return chosen["spec"], best["spec"], runner["spec"], tab


def finalists(train_tab: pd.DataFrame, chosen: HedgeSpec, runner: HedgeSpec) -> list[HedgeSpec]:
    """The best candidate on the training paths for each family and volatility input, plus the
    chosen hedge and the runner-up (in case the simplicity rule moved them)."""
    best = train_tab.loc[train_tab.groupby(["family", "vol_input"])["L"].idxmin()]
    specs = [HedgeSpec.from_row(r) for _, r in best.iterrows()]
    for s in (chosen, runner):
        if s.key not in {x.key for x in specs}:
            specs.append(s)
    return sorted(specs, key=lambda s: s.complexity)


def at_grid_end(spec: HedgeSpec) -> list[str]:
    """Which tuned parameters of a spec sit at the end of their grid."""
    ends = []
    grids = {("fixed_band", "w"): HC["fixed_band_w"], ("whalley_wilmott", "k"): HC["whalley_wilmott_k"],
             ("scaled_target", "k"): HC["scaled_k"], ("scaled_target", "w"): HC["scaled_w"]}
    for (fam, par), g in grids.items():
        if spec.family == fam:
            x = getattr(spec, par)
            # w = 0 is a natural end (no band), not a grid limit
            if np.isclose(x, max(g)) or (np.isclose(x, min(g)) and min(g) > 0):
                ends.append(f"{par}={x:g}")
    return ends


def clamp_rows(f: str, paths, ending, target, params) -> list[dict]:
    """Share of live (close, path) states whose volatility the table clamps, for each volatility
    a candidate may read: current sigma, the GARCH average, and Leland's on either."""
    N = paths.N
    avg = GarchAverageVol(params)
    lel = Leland()
    counts = {k: [0, 0, 0] for k in ("current", "garch_avg", "leland_current", "leland_garch_avg")}
    lo, hi = target.sigma_range
    total = 0
    for t in range(N):
        idx = np.flatnonzero(ending.tau > t)
        if idx.size == 0:
            break
        s = paths.sigma[t, idx]
        a = avg(t, s, N)
        vols = {"current": s, "garch_avg": a, "leland_current": lel.leland_vol(s),
                "leland_garch_avg": lel.leland_vol(a)}
        for k, x in vols.items():
            counts[k][0] += int(np.sum(x < lo))
            counts[k][1] += int(np.sum(x > hi))
        total += idx.size
    return [{"fund": f, "vol_input": k, "live_states": total, "below_grid": c[0], "above_grid": c[1],
             "share_clamped": (c[0] + c[1]) / total, "grid_min": lo, "grid_max": hi}
            for k, c in counts.items()]


def report_rows(f: str, test_items: dict, chosen: HedgeSpec, runner: HedgeSpec, gamma: float) -> tuple[list, pd.DataFrame]:
    """Full-precision rows for hedge_candidates and the rounded table the report prints."""
    full, pretty = [], []
    W_ch = test_items[chosen.key]["W"]
    for key, it in test_items.items():
        spec, s = it["spec"], it["summary"]
        d, se = paired_dL(it["W"], W_ch, gamma)
        full.append({"fund": f, **spec.row(), "candidate": key, "label": spec.label,
                     "vol_label": spec.vol_label, "n_paths": s["n_paths"],
                     **{k: s[k] for k in ("E_C", "se_E_C", "E_C_disc", "se_E_C_disc", "SD_W", "se_SD_W",
                                          "E_W", "se_E_W", "L", "se_L", "Pstar", "se_Pstar",
                                          "Pstar_payoff", "se_Pstar_payoff", "Pstar_costs", "Pstar_risk",
                                          "E_gains_disc", "se_E_gains_disc")},
                     "dL_vs_chosen": d, "se_dL_vs_chosen": se,
                     "chosen": key == chosen.key, "runner_up": key == runner.key,
                     "seconds": round(it["seconds"], 2)})
        mark = " [chosen]" if key == chosen.key else (" [runner-up]" if key == runner.key else "")
        pretty.append({"Hedge": spec.label + mark, "Delta read at": spec.vol_label,
                       "E[C]": f"{s['E_C']:.3f}", "SD(W)": f"{s['SD_W']:.3f}",
                       "E[W]": f"{s['E_W']:.3f}", "L": f"{s['L']:.3f}",
                       "L minus chosen (SE)": "0" if key == chosen.key else f"{d:+.3f} ({se:.3f})"})
    order = sorted(range(len(full)), key=lambda i: full[i]["L"])
    return [full[i] for i in order], pd.DataFrame([pretty[i] for i in order])


def figure(run, train_all: pd.DataFrame, chosen_by_fund: dict) -> None:
    """E[C] against SD(W) on the training paths, per fund, at the chosen hedge's volatility input."""
    fig, axes = plt.subplots(1, len(FUNDS), figsize=(13, 4.4))
    for ax, f in zip(np.atleast_1d(axes), FUNDS):
        ch = chosen_by_fund[f]
        v = ch.vol_input if ch.family != "unhedged" else "current"
        tab = train_all[(train_all["fund"] == f) & (train_all["vol_input"] == v)]
        for fam in ("fixed_band", "whalley_wilmott", "scaled_target", "daily_delta", "leland"):
            sub = tab[tab["family"] == fam].sort_values("w" if fam == "fixed_band" else "k")
            if sub.empty:
                continue
            kw = dict(color=SERIES[fam], marker=MARKERS[fam], ms=4 if len(sub) > 1 else 7, lw=1.6,
                      label=LABELS[fam])
            if fam in ("fixed_band", "whalley_wilmott"):
                ax.plot(sub["SD_W"], sub["E_C"], **kw)
            else:
                ax.plot(sub["SD_W"], sub["E_C"], ls="none", **kw)
        c = tab[tab["candidate"] == ch.key]
        if len(c):
            ax.plot(c["SD_W"], c["E_C"], marker="o", ms=13, mfc="none", mec=TEXT, mew=1.5, ls="none",
                    label="chosen")
        un = train_all[(train_all["fund"] == f) & (train_all["family"] == "unhedged")]
        if len(un):
            ax.text(0.98, 0.97, f"unhedged: SD(W) {float(un['SD_W'].iloc[0]):.2f}, E[C] 0",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=TEXT_2)
        ax.set_title(f"{f}: delta read at {ch.vol_label}", fontsize=10, color=TEXT)
        ax.set_xlabel("SD(W), USD per contract", fontsize=9, color=TEXT)
        ax.grid(color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("E[C], undiscounted trading costs, USD", fontsize=9, color=TEXT)
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle(f"Cost against leftover risk of each candidate hedge, on the {N_TRAIN:,} training "
                 "paths per fund (bands: one point per width or multiplier)", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    run.save_figure(fig, FIGURE)
    plt.close(fig)


def register(run, f: str, test_items: dict, chosen: HedgeSpec, runner: HedgeSpec, best: HedgeSpec,
             train_tab: pd.DataFrame, clamp: list, gamma: float) -> None:
    S = src("candidates")

    def num(key, value, desc, unit="USD", fmt=".3f", se=None, source=S):
        run.number(f"{f}.{key}", value, se=se, unit=unit, fmt=fmt, desc=f"{f}: {desc}", source=source)

    h = test_items[chosen.key]["summary"]
    u = test_items[HedgeSpec("unhedged").key]["summary"]
    tag = f"chosen hedge ({chosen.key}), test paths"
    num("hedged.E_C", h["E_C"], f"E[C], undiscounted sum of trading costs, {tag}", se=h["se_E_C"])
    num("hedged.E_C_disc", h["E_C_disc"], f"E[discounted trading costs], {tag}", se=h["se_E_C_disc"])
    num("hedged.SD_W", h["SD_W"], f"SD(W), {tag}", se=h["se_SD_W"])
    num("hedged.E_W", h["E_W"], f"E[W], {tag}", se=h["se_E_W"])
    num("hedged.L", h["L"], f"L = P* - P, {tag}", se=h["se_L"])
    num("hedged.Pstar", h["Pstar"], f"required premium P*, {tag}", se=h["se_Pstar"])
    num("hedged.Pstar_payoff", h["Pstar_payoff"], f"P* split: expected discounted payout, {tag}",
        se=h["se_Pstar_payoff"])
    num("hedged.Pstar_costs", h["Pstar_costs"], f"P* split: expected discounted trading costs, {tag}")
    num("hedged.Pstar_risk", h["Pstar_risk"], f"P* split: (gamma/2) Var(W), {tag}")
    num("hedged.E_gains_disc", h["E_gains_disc"],
        f"mean discounted hedging gains (zero under the drift condition), {tag}", se=h["se_E_gains_disc"])
    for k, d in (("E_C", "E[C]"), ("SD_W", "SD(W)"), ("E_W", "E[W]"), ("L", "L = P* - P"),
                 ("Pstar", "P*")):
        num(f"unhedged.{k}", u[k], f"{d}, unhedged book, test paths", se=u.get(f"se_{k}"))
    W_ch = test_items[chosen.key]["W"]
    d, se = paired_dL(test_items[runner.key]["W"], W_ch, gamma)
    num("select.dL_runner_up", d, f"L of the runner-up ({runner.key}) minus L of the chosen hedge, "
        "test paths, paired SE", se=se)
    d, se = paired_dL(test_items[HedgeSpec("unhedged").key]["W"], W_ch, gamma)
    num("select.dL_unhedged", d, "L unhedged minus L of the chosen hedge, test paths, paired SE", se=se)
    dd = HedgeSpec("daily_delta", "current").key
    if dd in test_items:
        d, se = paired_dL(test_items[dd]["W"], W_ch, gamma)
        num("select.dL_daily_delta", d, "L of daily delta (current sigma) minus L of the chosen hedge, "
            "test paths, paired SE", se=se)
        num("select.E_C_daily_delta", test_items[dd]["summary"]["E_C"],
            "E[C] of daily delta (current sigma), test paths", se=test_items[dd]["summary"]["se_E_C"])
    num("select.sd_cut_pct", 100 * (1 - h["SD_W"] / u["SD_W"]),
        "share of the unhedged SD(W) the chosen hedge removes, test paths", unit="percent", fmt=".1f")
    tr = train_tab.set_index("candidate")
    num("select.train_dL_vs_lowest", float(tr.loc[chosen.key, "dL_vs_lowest"]),
        f"training paths: L of the chosen hedge minus the lowest L ({best.key}), paired SE",
        se=float(tr.loc[chosen.key, "se_dL_vs_lowest"]), source=src("train_grid"))
    num("select.n_tuned", {"unhedged": 0, "daily_delta": 0, "leland": 0, "fixed_band": 1,
                           "whalley_wilmott": 1, "scaled_target": 2}[chosen.family],
        "tuned parameters in the chosen hedge", unit="", fmt=".0f", source=src("choice"))
    if chosen.k is not None:
        num("select.k", chosen.k, "chosen hedge's multiplier k", unit="", fmt=".3g", source=src("choice"))
    if chosen.w is not None:
        num("select.w", chosen.w, "chosen hedge's band half-width w (units of I)", unit="", fmt=".3g",
            source=src("choice"))
    cl = {r["vol_input"]: r["share_clamped"] for r in clamp}
    num("select.clamp_pct", 100 * cl["garch_avg" if chosen.vol_input == "garch_avg" else "current"],
        "share of live test states whose volatility the lattice table clamps, at the chosen input",
        unit="percent", fmt=".3f", source=src("clamp"))


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------

def exercise_value(f: str) -> float | None:
    """06's F.exercise.value_lsmc, for the same-paths check (None if 06 has not run)."""
    path = PATHS["numbers"] / f"06_exercise_rule{SUFFIX}.csv"
    if not path.exists():
        return None
    tab = pd.read_csv(path).set_index("key")
    key = f"{f}.exercise.value_lsmc"
    return float(tab.loc[key, "value"]) if key in tab.index else None


def main() -> None:
    with RunRecord(NAME, "Hedge selection per fund, against the unhedged book (T14)") as run:
        t_start = time.time()
        cal = contract_calendar()
        fits = PATHS["tables"] / "garch_fits.csv"
        run.input(fits, sha256=hashlib.sha256(fits.read_bytes()).hexdigest(),
                  note="GJR-GARCH-t parameters fitted to 19 Nov 2026 by 03_fit_returns")
        run.param(**{f"hedge_{k}": v for k, v in HC.items()}, n_train=N_TRAIN, n_test=n_paths("test"),
                  max_clamp_share=MAX_CLAMP)
        train_all, cand_all, choice_rows, checks, clamp_all = [], [], [], [], []
        chosen_by_fund = {}
        for f in FUNDS:
            t0 = time.time()
            terms = fund(f)
            K, B, r, gamma = float(terms["K"]), float(terms["B"]), float(terms["r"]), float(terms["gamma"])
            q = q_schedule(f, cal)
            params = load_garch_params(f)
            rule = load_frozen_rule(f)
            target = load_target(f)
            for kind, path in (("rule", f"06_exercise_rule_{f}"), ("target", f"02_lattice_grid_{f}")):
                p = next(PATHS["cache"].glob(f"{path}{SUFFIX}.npz"), None)
                if p is not None:
                    run.input(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                              note=f"{kind} for {f}")

            # 1-2. tune and choose on the training paths ------------------------------------
            train = simulate(run, N_TRAIN, cal, r, q, params, rng("train", f), f"{f}_train")
            score = Scorer(train, rule.end(train, B, K), target, terms, params)
            tune(score)
            chosen, best, runner, train_tab = choose(score, gamma)
            train_tab.insert(0, "fund", f)
            train_all.append(train_tab)
            fin = finalists(train_tab, chosen, runner)
            del score, train
            t_train = time.time() - t0

            # 3. report on the test paths ----------------------------------------------------
            test = simulate(run, n_paths("test"), cal, r, q, params, rng("test", f), f"{f}_test")
            ending = rule.end(test, B, K)
            unh = HedgeSpec("unhedged")
            tscore = Scorer(test, ending, target, terms, params, keep={unh.key, chosen.key})
            for s in fin:
                tscore(s)
            clamp = clamp_rows(f, test, ending, target, params)
            clamp_all += clamp
            full, pretty = report_rows(f, tscore.out, chosen, runner, gamma)
            cand_all += full
            run.save_table(pretty, report_table(f))
            chosen_by_fund[f] = chosen
            choice_rows.append({"fund": f, **chosen.row(), "candidate": chosen.key, "label": chosen.label,
                                "vol_label": chosen.vol_label, "lowest_L_on_train": best.key,
                                "runner_up": runner.key, "n_train": N_TRAIN, "n_test": n_paths("test")})

            # 4. checks ----------------------------------------------------------------------
            u_res = tscore.out[unh.key]["res"]
            ev = exercise_value(f)
            if ev is not None:
                gap = float(u_res.payoff_disc.mean()) - ev
                check(checks, f, "unhedged_payoff_equals_06_value", gap, 1e-6,
                      None if QUICK else abs(gap) <= 1e-6,
                      "unhedged mean discounted payoff on the test paths minus 06's "
                      "F.exercise.value_lsmc (same paths and rule)", note=f"06 value {ev:.6f}")
            check(checks, f, "unhedged_costs_zero", float(u_res.C.max()), 0.0, float(u_res.C.max()) == 0.0,
                  "the unhedged book pays no trading costs")
            for key, it in tscore.out.items():
                s = it["summary"]
                z = s["E_gains_disc"] / s["se_E_gains_disc"] if s["se_E_gains_disc"] > 0 else 0.0
                check(checks, f, f"gains_zero: {key}", z, Z_MAX, None if QUICK else abs(z) <= Z_MAX,
                      "mean discounted hedging gains / SE (drift condition)",
                      note=f"{s['E_gains_disc']:+.4f} (SE {s['se_E_gains_disc']:.4f})")
                split = s["Pstar_payoff"] + s["Pstar_costs"] - s["E_gains_disc"] + s["Pstar_risk"]
                err = abs(s["Pstar"] - split)
                check(checks, f, f"pstar_split: {key}", err, 1e-9, err <= 1e-9,
                      "|P* - (payoff + costs - gains + (gamma/2) Var(W))|")
            used = {"current"} | {s.vol_input for s in fin if s.family != "unhedged"}
            if any(s.family == "leland" for s in fin):
                used |= {f"leland_{s.vol_input}" for s in fin if s.family == "leland"}
            for row in clamp:
                if row["vol_input"] in used:
                    check(checks, f, f"clamp_share: {row['vol_input']}", row["share_clamped"], MAX_CLAMP,
                          None if QUICK else row["share_clamped"] <= MAX_CLAMP,
                          "share of live test states whose volatility the lattice table clamps")
            ends = at_grid_end(chosen)
            check(checks, f, "chosen_inside_grid", float(len(ends)), 0.0, None if QUICK else not ends,
                  "the chosen hedge's tuned parameters are not at the end of their grid",
                  note="; ".join(ends))
            for s in fin:
                e = at_grid_end(s)
                if e and s.key != chosen.key:
                    check(checks, f, f"finalist_at_grid_end: {s.key}", float(len(e)), 0.0, None,
                          "reported: a finalist's best parameter is at the end of its grid", note="; ".join(e))
            h, u = tscore.out[chosen.key]["summary"], tscore.out[unh.key]["summary"]
            dL, se = paired_dL(tscore.out[unh.key]["W"], tscore.out[chosen.key]["W"], gamma)
            check(checks, f, "chosen_beats_unhedged", dL / se, Z_MAX, None if QUICK else dL / se > Z_MAX,
                  "L unhedged minus L chosen, paired z > z_max on the test paths",
                  note=f"{dL:+.4f} (SE {se:.4f})")

            register(run, f, tscore.out, chosen, runner, best, train_tab, clamp, gamma)
            run.param(**{f"{f}_chosen": chosen.key, f"{f}_runner_up": runner.key,
                         f"{f}_lowest_L_train": best.key, f"{f}_finalists": [s.key for s in fin],
                         f"{f}_n_train_candidates": len(train_tab),
                         f"{f}_seconds_train": round(t_train, 1),
                         f"{f}_seconds": round(time.time() - t0, 1)})
            print(f"{f}: chose {chosen.key} (lowest L on train: {best.key}); test L {h['L']:.4f} "
                  f"({h['se_L']:.4f}), P* {h['Pstar']:.4f} vs P {terms['P']:.2f}; unhedged L "
                  f"{u['L']:.4f}; E[C] {h['E_C']:.3f}, SD(W) {h['SD_W']:.3f}; {len(train_tab)} "
                  f"candidates on train; {time.time() - t0:.0f} s", flush=True)
            del tscore, test, ending, u_res

        train_df = pd.concat(train_all, ignore_index=True)
        run.save_table(train_df, TABLES["train_grid"])
        run.save_table(pd.DataFrame(cand_all), TABLES["candidates"])
        run.save_table(pd.DataFrame(choice_rows), TABLES["choice"])
        run.save_table(pd.DataFrame(clamp_all), TABLES["clamp"])
        figure(run, train_df, chosen_by_fund)
        run.number("hedge.n_paths_train", N_TRAIN, unit="paths", fmt=".0f", source=src("train_grid"),
                   desc="training paths per fund on which each hedge is tuned and chosen")
        run.number("hedge.n_paths_test", n_paths("test"), unit="paths", fmt=".0f", source=src("candidates"),
                   desc="test paths per fund behind every reported hedge number")
        run.number("hedge.n_candidates", int(train_df.groupby("fund").size().max()), unit="candidates",
                   fmt=".0f", source=src("train_grid"),
                   desc="candidate hedges scored on the training paths, per fund")
        ck = pd.DataFrame(checks)
        run.save_table(ck, TABLES["checks"])
        run.param(seconds_total=round(time.time() - t_start, 1))
        with pd.option_context("display.width", 200, "display.max_colwidth", 60):
            print(ck[["fund", "check", "value", "bound", "result"]].to_string(index=False))
        failed = ck[ck["result"] == "fail"]
        if len(failed):
            raise RuntimeError("hedge-selection checks failed:\n" + failed.to_string(index=False))


if __name__ == "__main__":
    main()
