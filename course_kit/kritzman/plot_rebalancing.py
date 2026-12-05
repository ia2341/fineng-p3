"""plot_rebalancing.py -- draws the four rebalancing figures of the lecture from the saved results.

Frames (one PNG each, named after the frame):
    "Reproduction: cost vs. asset count"         -> cost_vs_asset_count.png
        total cost of MvD and of the best tolerance band against the number of assets, and DP:
        computed by the kit at n = 2, quoted from KMP (2009, Table 5) at n = 3, 4, 5.
    "Why MvD wins: trading vs. sub-optimality"    -> why_mvd_wins.png
        trading and sub-optimality costs, stacked, for the n = 25 rules on the slide.
    "Two assets: the no-trade region"             -> two_assets_no_trade_region.png
        the DP no-trade band and the MvD penalty band around the 60% equity target.
    "Three assets: the no-trade region"           -> three_assets_no_trade_region.png
        the no-trade regions of MvD (one penalty) and of the two-penalty rule in the (v_1, v_2)
        plane, in percentage points of weight (convex hulls; see notrade3.py).

No simulation is run: the script only reads what the other scripts saved.
    results_assetclass.json, results_french.json   written by run_table5.py
    results_dp2.npz                                written by dp2_discounted.py
    notrade3.json                                  written by notrade3.py
With --quick it reads the --quick results instead: output_quick/results_assetclass.json and
output_quick/results_french.json (run_table5.py --quick), and output/results_dp2_quick.npz and
output/notrade3_quick.json (dp2_discounted.py --quick and notrade3.py --quick write their quick
files beside the full ones).  --indir DIR reads all four files from DIR instead.  The quick
figures do NOT reproduce the slides.

The slides' figures are TikZ, drawn by staff scripts from the same files; these PNGs use the
slides' titles, axis labels and units, and the same data, but not their exact layout.

Run (from this folder, after the scripts above):
    python plot_rebalancing.py                 # PNGs to ./output
    python plot_rebalancing.py --quick         # PNGs to ./output_quick
    python plot_rebalancing.py --outdir DIR    # PNGs to DIR
Needs matplotlib.  A run record plot_rebalancing_run.txt (plot_rebalancing_quick_run.txt) goes
beside the PNGs (run_outputs.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

OUTPUTS = ("cost_vs_asset_count.png", "why_mvd_wins.png", "two_assets_no_trade_region.png",
           "three_assets_no_trade_region.png")

# DP total cost (bps) at n = 3, 4, 5, QUOTED from Kritzman, Myrgren and Page (2009), Table 5; the
# kit does not compute them (a grid DP is not feasible there).  The frame "Performance
# comparisons" prints them rounded (6.7, 7.3, 8.8).
KMP_DP = {3: 6.66, 4: 7.33, 5: 8.76}
BANDS = ["0.25%", "0.50%", "0.75%", "1%", "2%", "3%", "4%", "5%"]
SPLIT_RULES = ["MvD", "0.50%", "1%", "2%", "3%", "5%", "Quarterly"]   # the rules on the slide
XTICKS = [2, 3, 4, 5, 10, 25, 50, 99]   # "50" is 49 assets, as on the slide

# colours of the slides' TikZ figures (xcolor mixes written out as RGB)
BLUE, DPRED, EXRED, DPBLUE = (0, 0, 1), (0.7, 0, 0), (0.75, 0, 0), (0, 0, 0.7)
MVDGRAY, BAR_TR, BAR_SU, BAR_EDGE = (0.55, 0.55, 0.55), (0.45, 0.45, 1), (0.7, 0.7, 1), (0, 0, 0.55)


def inputs(args):
    """Paths of the four input files, and the script (command) that writes each."""
    q = " --quick" if args.quick else ""
    t5 = Path(args.indir) if args.indir else Path("output_quick" if args.quick else "output")
    other = Path(args.indir) if args.indir else Path("output")
    sfx = "_quick" if args.quick else ""
    return {
        "assetclass": (t5 / "results_assetclass.json", f"python run_table5.py{q}"),
        "french": (t5 / "results_french.json", f"python run_table5.py{q}"),
        "dp2": (other / f"results_dp2{sfx}.npz", f"python dp2_discounted.py{q}"),
        "notrade3": (other / f"notrade3{sfx}.json", f"python notrade3.py{q}"),
    }


def check_inputs(files):
    missing = [(p, cmd) for p, cmd in files.values() if not p.is_file()]
    if missing:
        lines = ["plot_rebalancing.py runs no simulation; it needs the saved results:"]
        for p, cmd in missing:
            lines.append(f"  missing {p}: it is written by `{cmd}` (run from this folder)")
        lines.append("Run those first, or use --indir to point at the folder that holds the files.")
        sys.exit("\n".join(lines))


def total(row):
    return row[2]


def cost_vs_asset_count(plt, ac, fr, quick):
    rows = {int(n): d for n, d in {**ac, **fr}.items()}
    ns = sorted(rows)
    mvd = [total(rows[n]["MvD"]) for n in ns]
    band = [min(total(rows[n][b]) for b in BANDS) for n in ns]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(ns, mvd, color=BLUE, lw=1.8, marker="o", ms=5, label="MvD heuristic")
    ax.plot(ns, band, color="black", ls="--", lw=1.3, marker="s", ms=5, mfc="none",
            label="best tolerance band")
    dp_n = [2] + sorted(KMP_DP); dp_v = [total(rows[2]["DP"])] + [KMP_DP[n] for n in sorted(KMP_DP)]
    ax.plot(dp_n, dp_v, color=DPRED, lw=1.5)
    ax.plot([2], dp_v[:1], color=DPRED, ls="none", marker="^", ms=7, label=r"DP, computed ($n=2$)")
    ax.plot(dp_n[1:], dp_v[1:], color=DPRED, ls="none", marker="^", ms=7, mfc="white",
            label=r"DP, quoted from KMP ($n=3,4,5$)")
    ymax = max(38.0, 1.08 * max(mvd + band + dp_v))
    ax.axvline(7, color="gray", ls="--", lw=0.9)
    ax.text(6.8, 0.68 * ymax, r"DP infeasible $\rightarrow$", color="gray", fontsize=8, ha="right",
            va="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.set_xscale("log"); ax.set_xticks(XTICKS); ax.set_xticklabels([str(x) for x in XTICKS])
    ax.minorticks_off(); ax.set_xlim(1.85, 110); ax.set_ylim(0, ymax)
    ax.set_xlabel("Number of assets"); ax.set_ylabel("Total cost (bps)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Reproduction: cost vs. asset count" + ("  (--quick, not the slide)" if quick else ""))
    fig.text(0.01, 0.01, "Large-n points: Ken French portfolio proxy (\"50\" is 49 assets). Cost: "
             "trading plus the annualized mean-variance loss, 24 months.", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def why_mvd_wins(plt, fr, quick):
    if "25" not in fr:
        sys.exit("plot_rebalancing.py: results_french.json has no n = 25 case; "
                 "it is written by `python run_table5.py` (or --quick)")
    rows = fr["25"]
    tr = np.array([rows[r][0] for r in SPLIT_RULES]); su = np.array([rows[r][1] for r in SPLIT_RULES])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(len(SPLIT_RULES))
    ax.bar(x, tr, width=0.55, color=BAR_TR, edgecolor=BAR_EDGE, lw=0.6, label="trading")
    ax.bar(x, su, width=0.55, bottom=tr, color=BAR_SU, edgecolor=BAR_EDGE, lw=0.6, label="sub-optimality")
    ax.set_xticks(x); ax.set_xticklabels(SPLIT_RULES, rotation=35, ha="right")
    ax.set_ylim(0, max(130.0, 1.08 * float((tr + su).max())))
    ax.set_ylabel("Cost (bps)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("Why MvD wins: trading vs. sub-optimality" + ("  (--quick)" if quick else ""))
    fig.text(0.01, 0.01, "n = 25 (Ken French proxy); costs over 24 months.", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def two_assets(plt, d, quick):
    lo, hi = d["dp_band"] * 100; mlo, mhi = d["mvd_band"] * 100; tgt = float(d["target"]) * 100
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.annotate("", xy=(tgt + 2.95, 0), xytext=(tgt - 2.70, 0),
                arrowprops=dict(arrowstyle="->", color="0.3", lw=1.0))
    ax.text(tgt + 2.95, -0.08, "equity weight (%)", ha="left", va="top", fontsize=9)
    ax.fill_between([lo, hi], -0.32, 0.32, color=DPBLUE, alpha=0.18, lw=0)
    ax.plot([lo, lo], [-0.32, 0.32], color=DPBLUE, lw=1.6); ax.plot([hi, hi], [-0.32, 0.32], color=DPBLUE, lw=1.6)
    ax.text((lo + hi) / 2, 0.36, "DP no-trade band", color=DPBLUE, ha="center", va="bottom", fontsize=9)
    for e in (mlo, mhi):
        ax.plot([e, e], [-0.5, 0.5], color=EXRED, ls="--", lw=1.4)
    ax.text((mlo + mhi) / 2, -0.56, "MvD penalty band", color=EXRED, ha="center", va="top", fontsize=9)
    ax.plot([tgt], [0], "o", color="black", ms=5)
    ax.text(tgt, -0.08, f"target {tgt:.0f}%", ha="center", va="top", fontsize=9)
    for k in (-2, -1, 1, 2):
        ax.plot([tgt + k] * 2, [-0.05, 0.05], color="black", lw=0.8)
        ax.text(tgt + k, -0.08, f"{tgt + k:.0f}", ha="center", va="top", fontsize=7)
    ax.text(tgt, 0.95, "hold (no trade)", ha="center", va="center", fontsize=9)
    ax.set_xlim(tgt - 2.9, tgt + 4.2); ax.set_ylim(-0.95, 1.15); ax.axis("off")
    ax.set_title("Two assets: the no-trade region" + ("  (--quick)" if quick else ""))
    fig.text(0.01, 0.01, f"DP band [{lo:.2f}%, {hi:.2f}%]; MvD band [{mlo:.2f}%, {mhi:.2f}%]; "
             "monthly discount factor 0.98.", fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def three_assets(plt, n3, quick):
    hm, h2 = np.array(n3["hull_mvd"]), np.array(n3["hull_two"])
    lim = max(3.5, 1.1 * float(np.abs(np.vstack([hm, h2])).max()))
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.axhline(0, color="0.5", lw=0.6); ax.axvline(0, color="0.5", lw=0.6)
    ax.plot(hm[:, 0], hm[:, 1], color=MVDGRAY, ls="--", lw=1.5, label="MvD: one penalty")
    ax.plot(h2[:, 0], h2[:, 1], color=EXRED, lw=1.8, label="two penalties")
    ax.plot([0], [0], "o", color="blue", ms=4)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(r"$v_1$: emerging$-$developed (costly)")
    ax.set_ylabel(r"$v_2$: DomEq$-$ForDevEq")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    ax.set_title("Three assets: the no-trade region" + ("  (--quick)" if quick else ""), fontsize=11)
    fig.text(0.01, 0.01, f"Percentage points of weight; axes span +/-{lim:.1f}. Two penalties "
             f"(q1, q2) = ({n3['q1']:.3f}, {n3['q2']:.3f}), MvD {n3['base']:.4f}.", fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Draw the four rebalancing figures from the saved results")
    ap.add_argument("--quick", action="store_true", help="read the --quick results (not the slides)")
    ap.add_argument("--indir", default=None, help="read all four input files from this folder")
    ap.add_argument("--outdir", default=None, help="where the PNGs go (default: output, output_quick with --quick)")
    args = ap.parse_args()
    files = inputs(args)
    check_inputs(files)
    outdir = args.outdir or ("output_quick" if args.quick else "output")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_outputs import OutputRun
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ac = json.loads(files["assetclass"][0].read_text(encoding="utf-8"))
    fr = json.loads(files["french"][0].read_text(encoding="utf-8"))
    n3 = json.loads(files["notrade3"][0].read_text(encoding="utf-8"))
    with np.load(files["dp2"][0]) as z:
        d2 = {k: z[k] for k in ("dp_band", "mvd_band", "target")}
    if bool(n3.get("quick", False)) != args.quick:
        sys.exit(f"plot_rebalancing.py: {files['notrade3'][0]} was written "
                 f"{'with' if n3.get('quick') else 'without'} --quick; run this script "
                 f"{'with' if n3.get('quick') else 'without'} --quick, or rerun notrade3.py")
    name = "plot_rebalancing" + ("_quick" if args.quick else "")
    with OutputRun(outdir, name, OUTPUTS) as run:
        run.params = dict(quick=args.quick, **{k: str(p) for k, (p, _) in files.items()})
        run.notes.append("reads saved results only; no simulation. DP at n = 3, 4, 5 quoted from KMP Table 5")
        for fname, draw in (("cost_vs_asset_count.png", lambda: cost_vs_asset_count(plt, ac, fr, args.quick)),
                            ("why_mvd_wins.png", lambda: why_mvd_wins(plt, fr, args.quick)),
                            ("two_assets_no_trade_region.png", lambda: two_assets(plt, d2, args.quick)),
                            ("three_assets_no_trade_region.png", lambda: three_assets(plt, n3, args.quick))):
            fig = draw()
            fig.savefig(run.path(fname), dpi=150); plt.close(fig)
    print(f"wrote {', '.join(OUTPUTS)} to {outdir}")
