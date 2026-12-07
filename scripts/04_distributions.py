"""04: distribution schedule per fund, and a back-check of the projection rule (T10).

Projects the forward contract's ex-dates and the per-event yield q of each fund from data up
to 19 Nov 2026 (src/distributions.py), writes the schedule that later steps read through
src.distributions.q_schedule, and registers q, the number of events and the annual yield.
GLD pays nothing; the script asserts that the data agrees (no dividend file, Close equal to
Adj Close on every row) and that its schedule is zero.

Back-check. At every past as-of date where the rule could have been used (the fund had at
least four ex-dates by then, and 251 trading days of data follow), the rule projects the
next 251 trading days' ex-dates and yields from data up to that date only. The projection is
then compared with the distributions the fund paid in that window:
  - number of events, realized minus projected;
  - date error of each matched event: realized minus projected close, in trading days;
  - yield error of each matched event: realized minus projected yield, in percent of the
    close before the ex-date; and the same summed over the window.
A projected and a realized ex-date are the same event if they are at most MATCH_TOL_TD
trading days apart (nearest pairs first).
Panels: "annual" takes the last trading day on or before 19 Nov of each year (the forward
contract's place in the year; the windows do not overlap); "monthly" takes the 19th of every
month (or the trading day before), the spread of trade dates in the past-contract test.
Date rules: the configured default (52-week steps with the slot rule), the last four without
the slot rule, and calendar-year steps with the slot rule.
Yield rules, on the default date rule's matched events: the source events' mean cash
distribution over the close at the as-of date ("cash_spot", the configured default), the
mean of their yields ("mean", the AGENTS.md default), the latest event's yield ("last"),
each projected event's own source yield ("same_slot"), and a fixed cash amount (the source
events' mean cash distribution over the realized close before the ex-date, "fixed_cash").
The fixed-cash rule uses the realized close, so it is not a forecast: it measures whether
distributions track the price, and the simulator cannot represent it (DECISIONS.md).
Standard errors are clustered by window and given for the annual panel only, whose windows
do not overlap.

Reads:  VTI, GLD and XLK prices and the VTI and XLK dividend files, to 19 Nov 2026 (src.data);
        src.distributions reloads them with cutoff = each as-of date
Writes: outputs/tables/distributions_schedule.csv, distributions_history.csv,
        distributions_projection_check.csv, distributions_projection_summary.csv,
        outputs/runs/04_distributions_run.json, outputs/numbers/04_distributions.csv
        (with a _quick suffix under run_all.py --quick)
Seeds:  none (deterministic)
"""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import distributions as Dist  # noqa: E402
from src.config import CONTRACT, CUTOFF, FUNDS, quick_mode  # noqa: E402
from src.data import load_dividends, load_fund, load_prices  # noqa: E402
from src.runlog import RunRecord  # noqa: E402
from src.trading_calendar import calendar_from_dates, contract_calendar  # noqa: E402

NAME = Path(__file__).stem
SUFFIX = "_quick" if quick_mode() else ""
N = int(CONTRACT["N"])
TRADE: dt.date = CONTRACT["trade_date"]

# Back-check settings (numerical, not contract values).
MATCH_TOL_TD = 31  # about half the spacing of quarterly ex-dates (63 trading days)
DATE_RULES = {
    "52w_slot": {"shift": "52w", "slot_gap_days": Dist.SLOT_GAP_DAYS},
    "52w_last4": {"shift": "52w", "slot_gap_days": None},
    "1y_slot": {"shift": "1y", "slot_gap_days": Dist.SLOT_GAP_DAYS},
}
DEFAULT_RULE = f"{Dist.SHIFT}_{'slot' if Dist.SLOT_GAP_DAYS else 'last4'}"
YIELD_RULES = ["mean", "last", "cash_spot", "same_slot", "fixed_cash"]
DEFAULT_YIELD = Dist.YIELD_RULE
PANELS = ["annual", "monthly"]


def asof_indices(dates: pd.Series, panel: str) -> list[int]:
    """Row index of each as-of date in the fund's trading dates with N closes after it."""
    d = dates.to_numpy().astype("datetime64[D]")
    first, last = pd.Timestamp(d[0]), pd.Timestamp(d[-1])
    months = [TRADE.month] if panel == "annual" else list(range(1, 13))
    out = []
    for y in range(first.year, last.year + 1):
        for m in months:
            target = np.datetime64(dt.date(y, m, TRADE.day), "D")
            i = int(np.searchsorted(d, target, side="right")) - 1
            if i >= 0 and i + N <= len(d) - 1:
                out.append(i)
    return sorted(set(out))


def match(tp: np.ndarray, tr: np.ndarray, tol: int) -> list[tuple[int | None, int | None]]:
    """Pair projected closes tp with realized closes tr, nearest pairs first, within tol."""
    cand = sorted((abs(int(tr[j]) - int(tp[i])), i, j)
                  for i in range(len(tp)) for j in range(len(tr)) if abs(int(tr[j]) - int(tp[i])) <= tol)
    used_p, used_r, pairs = set(), set(), []
    for _, i, j in cand:
        if i not in used_p and j not in used_r:
            pairs.append((i, j))
            used_p.add(i)
            used_r.add(j)
    pairs += [(i, None) for i in range(len(tp)) if i not in used_p]
    pairs += [(None, j) for j in range(len(tr)) if j not in used_r]
    return pairs


def check_fund(f: str, panel: str) -> pd.DataFrame:
    """One row per matched or unmatched event, for every as-of date and date rule."""
    px = load_fund(f)
    dates = px["date"]
    d64 = dates.to_numpy().astype("datetime64[D]")
    ev_all = Dist.event_history(f)
    rows = []
    for i0 in asof_indices(dates, panel):
        asof = pd.Timestamp(d64[i0]).date()
        hist = Dist.event_history(f, asof=asof)
        if len(hist) < Dist.N_LAST:
            continue  # the rule needs four past ex-dates
        cal = calendar_from_dates(d64[i0:i0 + N + 1])
        real = ev_all[(ev_all["ex_date"] > pd.Timestamp(cal.dates[0]))
                      & (ev_all["ex_date"] <= pd.Timestamp(cal.dates[-1]))].reset_index(drop=True)
        real_t = np.searchsorted(cal.dates, real["ex_date"].to_numpy().astype("datetime64[D]"))
        assert np.all(cal.dates[real_t] == real["ex_date"].to_numpy().astype("datetime64[D]"))
        real_sum = float(real["yield"].sum())
        for rule, opts in DATE_RULES.items():
            src = Dist.select_sources(hist, n_last=Dist.N_LAST, slot_gap_days=opts["slot_gap_days"])
            proj = Dist.project_events(src, cal, shift=opts["shift"])
            spot = Dist.asof_close(f, asof=asof)
            q = {yr: Dist.yield_of(src, yr, spot) for yr in Dist.YIELD_RULES}
            mean_div = float(src["div"].mean())
            if rule == DEFAULT_RULE and panel == "annual":
                # The back-check runs the same code as the public API that T15 will call.
                api = Dist.q_schedule(f, cal, asof=asof)
                assert np.array_equal(np.flatnonzero(api), np.unique(proj["t"].to_numpy(dtype=int)))
                assert np.allclose(api[api > 0], q[DEFAULT_YIELD], rtol=0, atol=1e-15)
            tp = proj["t"].to_numpy(dtype=int)
            window = {
                "fund": f, "panel": panel, "date_rule": rule, "asof": asof,
                "window_end": pd.Timestamp(cal.dates[-1]).date(), "n_proj": len(proj),
                "n_real": len(real), "asof_close": spot,
                **{f"q_{yr}_pct": 100 * q[yr] for yr in Dist.YIELD_RULES},
                "window_real_pct": 100 * real_sum,
                **{f"window_proj_{yr}_pct": 100 * len(proj) * q[yr] for yr in Dist.YIELD_RULES},
                "window_proj_same_slot_pct": 100 * float(proj["source_yield"].sum()),
            }
            pairs = match(tp, real_t, MATCH_TOL_TD)
            if not pairs:
                rows.append(dict(window))  # no event projected or paid: keep the window
            for i, j in pairs:
                r = dict(window)
                if i is not None:
                    p = proj.iloc[i]
                    r.update(proj_ex_date=pd.Timestamp(p["ex_date"]).date(), proj_t=int(p["t"]),
                             source_ex_date=pd.Timestamp(p["source_ex_date"]).date(),
                             source_yield_pct=100 * float(p["source_yield"]))
                if j is not None:
                    e = real.iloc[j]
                    r.update(real_ex_date=e["ex_date"].date(), real_t=int(real_t[j]),
                             real_div=float(e["div"]), real_prev_close=float(e["prev_close"]),
                             real_yield_pct=100 * float(e["yield"]))
                if i is not None and j is not None:
                    y = float(real["yield"].iloc[j])
                    fixed = mean_div / float(real["prev_close"].iloc[j])
                    r.update(date_err_td=int(real_t[j]) - int(proj["t"].iloc[i]),
                             fixed_cash_yield_pct=100 * fixed,
                             **{f"err_{yr}_pct": 100 * (y - q[yr]) for yr in Dist.YIELD_RULES},
                             err_same_slot_pct=100 * (y - float(proj["source_yield"].iloc[i])),
                             err_fixed_cash_pct=100 * (y - fixed))
                rows.append(r)
    return pd.DataFrame(rows)


def cluster_se(x: np.ndarray, groups: np.ndarray) -> float:
    """Standard error of the mean of x, clustered by group (events in one window together)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan")
    dev = pd.Series(x - x.mean()).groupby(np.asarray(groups)).sum().to_numpy()
    g = len(dev)
    return float(np.sqrt(g / (g - 1) * np.sum(dev ** 2)) / len(x)) if g > 1 else float("nan")


def summarize(check: pd.DataFrame) -> pd.DataFrame:
    """Mean and mean absolute errors per fund, panel, date rule and yield rule.

    Standard errors are clustered by window and given only where windows do not overlap:
    the annual panel, and the per-event yield errors of each as-of month of the monthly panel
    taken on its own (panels month_01 to month_12; month_11 repeats the annual panel).
    mae_minus_default compares with the default rule on the same windows (date rules:
    per-window paired) or the same matched events (yield rules).
    """
    out = []

    def row(**k):
        base = dict(fund="", panel="", date_rule="", yield_rule="", metric="", unit="", n=0,
                    mean_err=np.nan, se_mean_err=np.nan, mean_abs_err=np.nan, max_abs_err=np.nan,
                    min_err=np.nan, max_err=np.nan, mae_minus_default=np.nan,
                    se_mae_minus_default=np.nan)
        base.update(k)
        out.append(base)

    def event_row(f, panel, m, yr, with_se):
        """Yield error per matched event under yield rule yr; paired against the default."""
        e = m[f"err_{yr}_pct"].to_numpy()
        de = np.abs(e) - m[f"err_{DEFAULT_YIELD}_pct"].abs().to_numpy()
        row(fund=f, panel=panel, date_rule=DEFAULT_RULE, yield_rule=yr, metric="event_yield",
            unit="percent per event", n=len(e), mean_err=e.mean(), mean_abs_err=np.abs(e).mean(),
            max_abs_err=np.abs(e).max(), min_err=e.min(), max_err=e.max(),
            se_mean_err=cluster_se(e, m["asof"]) if with_se else np.nan,
            mae_minus_default=de.mean(),
            se_mae_minus_default=cluster_se(de, m["asof"]) if with_se else np.nan)

    def window_row(f, panel, win, rule, yr):
        """Yield summed over each window, realized minus projected; paired against the
        default date and yield rules on the same windows."""
        annual = panel == "annual"
        w, w0 = win.loc[rule], win.loc[DEFAULT_RULE]
        ew = (w["window_real_pct"] - w[f"window_proj_{yr}_pct"])
        e0 = (w0["window_real_pct"] - w0[f"window_proj_{DEFAULT_YIELD}_pct"])
        dw = (ew.abs() - e0.abs()).to_numpy()
        ew = ew.to_numpy()
        row(fund=f, panel=panel, date_rule=rule, yield_rule=yr, metric="window_yield",
            unit="percent per window", n=len(ew), mean_err=ew.mean(), mean_abs_err=np.abs(ew).mean(),
            max_abs_err=np.abs(ew).max(),
            se_mean_err=ew.std(ddof=1) / np.sqrt(len(ew)) if annual else np.nan,
            min_err=ew.min(), max_err=ew.max(), mae_minus_default=dw.mean(),
            se_mae_minus_default=dw.std(ddof=1) / np.sqrt(len(dw)) if annual else np.nan)
        ratio = (w["window_real_pct"] / w[f"window_proj_{yr}_pct"]).dropna().to_numpy()
        if rule == DEFAULT_RULE and len(ratio):
            row(fund=f, panel=panel, date_rule=rule, yield_rule=yr, metric="window_ratio",
                unit="realized / projected yield over the window (not an error)", n=len(ratio),
                mean_err=ratio.mean(), min_err=ratio.min(), max_err=ratio.max(),
                se_mean_err=ratio.std(ddof=1) / np.sqrt(len(ratio)) if annual else np.nan)

    for (f, panel), g in check.groupby(["fund", "panel"], sort=False):
        annual = panel == "annual"
        win = g.drop_duplicates(["date_rule", "asof"]).set_index(["date_rule", "asof"])
        cnt = (win["n_real"] - win["n_proj"]).rename("err")
        matched = g[g["date_err_td"].notna()]
        date_win = matched.groupby(["date_rule", "asof"])["date_err_td"].apply(lambda s: s.abs().mean())
        for rule in DATE_RULES:
            c = cnt.loc[rule]
            dc = (c.abs() - cnt.loc[DEFAULT_RULE].abs()).to_numpy()
            row(fund=f, panel=panel, date_rule=rule, metric="count", unit="events per window",
                n=len(c), mean_err=c.mean(), mean_abs_err=c.abs().mean(), max_abs_err=c.abs().max(),
                min_err=c.min(), max_err=c.max(),
                se_mean_err=c.std(ddof=1) / np.sqrt(len(c)) if annual else np.nan,
                mae_minus_default=dc.mean(),
                se_mae_minus_default=dc.std(ddof=1) / np.sqrt(len(dc)) if annual else np.nan)
            m = matched[matched["date_rule"] == rule]
            dw = date_win.loc[rule]
            dd = (dw - date_win.loc[DEFAULT_RULE]).dropna().to_numpy()
            row(fund=f, panel=panel, date_rule=rule, metric="date", unit="trading days",
                n=len(m), mean_err=m["date_err_td"].mean(), mean_abs_err=m["date_err_td"].abs().mean(),
                max_abs_err=m["date_err_td"].abs().max(), min_err=m["date_err_td"].min(),
                max_err=m["date_err_td"].max(),
                se_mean_err=cluster_se(m["date_err_td"], m["asof"]) if annual else np.nan,
                mae_minus_default=dd.mean(),
                se_mae_minus_default=dd.std(ddof=1) / np.sqrt(len(dd)) if annual else np.nan)
            window_row(f, panel, win, rule, DEFAULT_YIELD)
        m = matched[matched["date_rule"] == DEFAULT_RULE]
        for yr in YIELD_RULES:
            event_row(f, panel, m, yr, with_se=annual)
            # fixed_cash needs the realized close on every projected date: events only
            if yr not in ("fixed_cash", DEFAULT_YIELD):
                window_row(f, panel, win, DEFAULT_RULE, yr)
        if panel == "monthly":
            # Each as-of month on its own is a panel of non-overlapping windows, like "annual"
            month = pd.DatetimeIndex(m["asof"]).month
            for mo in range(1, 13):
                for yr in YIELD_RULES:
                    event_row(f, f"month_{mo:02d}", m[month == mo], yr, with_se=True)
    return pd.DataFrame(out)


YIELD_LABEL = {
    "cash_spot": "mean cash distribution over the as-of close",
    "mean": "mean of the events' yields",
    "last": "latest event's yield",
    "same_slot": "each projected event's own source yield",
    "fixed_cash": "fixed cash: mean cash distribution over the realized close",
}


def q_se(ev: pd.DataFrame, spot: float) -> float | None:
    """Standard error of q from the spread of the source events (None if it has none)."""
    if len(ev) < 2 or DEFAULT_YIELD == "last":
        return None
    if DEFAULT_YIELD == "cash_spot":
        return float(ev["div"].std(ddof=1) / np.sqrt(len(ev)) / spot)
    return float(ev["yield"].std(ddof=1) / np.sqrt(len(ev)))


def register_fund(run, f, cal, summary, p_sched, p_hist, p_sum) -> None:
    """Register the schedule numbers and the back-check summaries for one fund."""
    q = Dist.per_event_yield(f)
    ev = Dist.recent_events(f)
    n = int(np.count_nonzero(Dist.q_schedule(f, cal)))
    se_q = q_se(ev, Dist.asof_close(f))
    what = "GLD pays no distributions" if f == "GLD" else (
        f"{YIELD_LABEL[DEFAULT_YIELD]}, {len(ev)} ex-dates {ev['ex_date'].min().date()} to "
        f"{ev['ex_date'].max().date()}, close of {CUTOFF}; SE from their spread")
    run.number(f"{f}.dist.q", 100 * q, se=None if se_q is None else 100 * se_q, unit="percent",
               fmt=".3f", desc=f"{f} per-event distribution yield q, percent of I_(t-1) ({what})",
               source=p_hist)
    run.number(f"{f}.dist.n_events", n, unit="events", fmt=".0f",
               desc=f"{f} projected ex-dates in the forward contract (closes 1..N)", source=p_sched)
    run.number(f"{f}.dist.annual_yield", 100 * n * q,
               se=None if se_q is None else 100 * n * se_q, unit="percent", fmt=".2f",
               desc=f"{f} distribution yield over the contract, n_events * q", source=p_sched)
    if f == "GLD":
        return
    for key, scale, word in [("annual_yield_half", Dist.SCALE_DOWN, "half-down"),
                             ("annual_yield_up", Dist.SCALE_UP, "half-up")]:
        run.number(f"{f}.dist.{key}", 100 * n * q * scale, unit="percent", fmt=".2f",
                   desc=f"{f} yield over the contract in the {word} run (q times {scale:g})",
                   source=p_sched)

    def pick(panel, metric, rule=DEFAULT_RULE, yr=""):
        s = summary[(summary["fund"] == f) & (summary["panel"] == panel)
                    & (summary["metric"] == metric) & (summary["date_rule"] == rule)
                    & (summary["yield_rule"] == yr)]
        assert len(s) == 1, (f, panel, metric, rule, yr)
        return s.iloc[0]

    def reg(key, s, col, unit, fmt, desc, se_col=None):
        se = None if se_col is None or pd.isna(s[se_col]) else float(s[se_col])
        run.number(f"{f}.dist.{key}", float(s[col]), se=se, unit=unit, fmt=fmt,
                   desc=f"{f} back-check, {desc}", source=p_sum)

    rule0 = f"{DEFAULT_RULE} dates"
    y0 = YIELD_LABEL[DEFAULT_YIELD]
    for panel, pre, when in [("annual", "check_", "as-of 19 Nov each year"),
                             ("monthly", "check_monthly_", "as-of the 19th of each month")]:
        c, d = pick(panel, "count"), pick(panel, "date")
        reg(f"{pre}n_windows", c, "n", "windows", ".0f",
            f"{when}: windows (four past ex-dates, 251 closes after)")
        reg(f"{pre}count_mae", c, "mean_abs_err", "events", ".2f",
            f"{when}: mean |realized - projected number of ex-dates| per window, {rule0}")
        reg(f"{pre}count_mae_last4", pick(panel, "count", "52w_last4"), "mean_abs_err", "events",
            ".2f", f"{when}: the same for the last four ex-dates without the slot rule")
        reg(f"{pre}date_mean_td", d, "mean_err", "trading days", ".2f",
            f"{when}: mean realized - projected ex-date of matched events, {rule0}", "se_mean_err")
        reg(f"{pre}date_mae_td", d, "mean_abs_err", "trading days", ".2f",
            f"{when}: mean |realized - projected ex-date| of matched events, {rule0}")
        d1 = pick(panel, "date", "1y_slot")
        reg(f"{pre}date_mae_1y_td", d1, "mean_abs_err", "trading days", ".2f",
            f"{when}: the same with calendar-year steps")
        reg(f"{pre}date_dmae_1y_td", d1, "mae_minus_default", "trading days", ".2f",
            f"{when}: calendar-year steps' mean |date error| minus the 52-week steps', paired by "
            "window", "se_mae_minus_default")
        y, w = pick(panel, "event_yield", yr=DEFAULT_YIELD), pick(panel, "window_yield", yr=DEFAULT_YIELD)
        reg(f"{pre}yield_mean_pct", y, "mean_err", "percent", ".3f",
            f"{when}: mean realized - projected yield per event, {y0}", "se_mean_err")
        reg(f"{pre}yield_mae_pct", y, "mean_abs_err", "percent", ".3f",
            f"{when}: mean |realized - projected yield| per event, {y0}")
        reg(f"{pre}window_mean_pct", w, "mean_err", "percent", ".3f",
            f"{when}: mean realized - projected yield summed over the window, {y0}", "se_mean_err")
        reg(f"{pre}window_mae_pct", w, "mean_abs_err", "percent", ".3f",
            f"{when}: mean |realized - projected yield summed over the window|, {y0}")
        for yr in [x for x in YIELD_RULES if x != DEFAULT_YIELD]:
            s = pick(panel, "event_yield", yr=yr)
            reg(f"{pre}yield_mae_{yr}_pct", s, "mean_abs_err", "percent", ".3f",
                f"{when}: mean |realized - projected yield| per event, {YIELD_LABEL[yr]}")
            reg(f"{pre}yield_dmae_{yr}_pct", s, "mae_minus_default", "percent", ".4f",
                f"{when}: that minus the same for {y0}, same events", "se_mae_minus_default")
        if panel == "monthly":
            months = summary[(summary["fund"] == f) & summary["panel"].str.startswith("month_")
                             & (summary["metric"] == "event_yield")]
            for yr in ["mean", "last"]:
                d = months[months["yield_rule"] == yr]
                assert len(d) == 12
                run.number(f"{f}.dist.check_months_beats_{yr}", float((d["mae_minus_default"] > 0).sum()),
                           unit="of 12 as-of months", fmt=".0f",
                           desc=f"{f} back-check, as-of months (19th of each month, every year) in which "
                                f"{y0} has the smaller mean |yield error| per event than the "
                                f"{YIELD_LABEL[yr]}", source=p_sum)
        if panel == "annual":
            r = pick(panel, "window_ratio", yr=DEFAULT_YIELD)
            reg("check_window_ratio_min", r, "min_err", "ratio", ".2f",
                f"{when}: lowest realized / projected yield over a window, {y0}")
            reg("check_window_ratio_max", r, "max_err", "ratio", ".2f",
                f"{when}: highest realized / projected yield over a window, {y0}")


def main() -> None:
    with RunRecord(NAME, "Distribution schedule per fund and back-check of the projection rule (T10)") as run:
        cal = contract_calendar()
        for f in FUNDS:
            load_prices(f, record=run)
            load_dividends(f, record=run)
        run.param(n_last=Dist.N_LAST, shift=Dist.SHIFT, slot_gap_days=Dist.SLOT_GAP_DAYS,
                  yield_rule=Dist.YIELD_RULE, scale_down=Dist.SCALE_DOWN, scale_up=Dist.SCALE_UP,
                  asof=CUTOFF, N=cal.N, match_tol_td=MATCH_TOL_TD, date_rules=DATE_RULES,
                  default_rule=DEFAULT_RULE, yield_rules=YIELD_RULES, panels=PANELS)
        run.note("src.distributions reloads prices and dividends with cutoff = each as-of date "
                 "of the back-check; those loads are not listed as inputs.")

        # GLD: the data has no distributions, so the schedule must be zero.
        gld_px = load_prices("GLD")
        assert load_dividends("GLD").empty, "GLD has a dividend file"
        assert np.allclose(gld_px["adj_close"], gld_px["close"], rtol=0, atol=1e-9), \
            "GLD's Adj Close differs from Close: Yahoo records a distribution"
        assert not Dist.q_schedule("GLD", cal).any(), "GLD's schedule is not zero"
        run.note("GLD: no dividend file and Adj Close equals Close on all "
                 f"{len(gld_px)} rows, so q_schedule('GLD') is all zeros (asserted).")

        # Forward schedule and the events behind it
        sched = pd.concat([Dist.schedule_table(f, cal) for f in FUNDS if f != "GLD"],
                          ignore_index=True)
        hist = []
        for f in FUNDS:
            ev = Dist.recent_events(f)
            proj = Dist.project_events(ev, cal).set_index("source_ex_date")
            ev = ev.assign(fund=f, asof=CUTOFF, asof_close=Dist.asof_close(f))
            ev["projected_ex_date"] = ev["ex_date"].map(proj["ex_date"])
            ev["projected_t"] = ev["ex_date"].map(proj["t"])
            hist.append(ev)
        hist = pd.concat(hist, ignore_index=True)[["fund", "ex_date", "div", "prev_date", "prev_close",
                                                   "yield", "asof", "asof_close", "projected_ex_date",
                                                   "projected_t"]]
        for c in ["ex_date", "prev_date", "projected_ex_date"]:
            hist[c] = pd.to_datetime(hist[c]).dt.date
        for c in ["ex_date", "source_ex_date"]:
            sched[c] = pd.to_datetime(sched[c]).dt.date
        p_sched = run.save_table(sched, f"distributions_schedule{SUFFIX}")
        p_hist = run.save_table(hist, f"distributions_history{SUFFIX}")
        print(sched.to_string(index=False))

        # Back-check
        check = pd.concat([check_fund(f, p) for f in FUNDS if f != "GLD" for p in PANELS],
                          ignore_index=True)
        summary = summarize(check)
        p_check = run.save_table(check, f"distributions_projection_check{SUFFIX}", float_format="%.6g")
        p_sum = run.save_table(summary, f"distributions_projection_summary{SUFFIX}", float_format="%.6g")

        # Numbers
        for f in FUNDS:
            register_fund(run, f, cal, summary, p_sched, p_hist, p_sum)

        show = summary[summary["panel"] == "annual"]
        print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print(summary[summary["panel"] == "monthly"][["fund", "date_rule", "yield_rule", "metric", "n",
                                                       "mean_err", "mean_abs_err", "max_abs_err",
                                                       "mae_minus_default"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print(f"wrote {p_sched}, {p_hist}, {p_check}, {p_sum}")


if __name__ == "__main__":
    main()
