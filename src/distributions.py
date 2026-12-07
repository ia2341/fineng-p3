"""Distribution schedule: projected ex-dates and the per-event yield q (TASKS.md, T10).

    q_schedule(fund, cal=None, *, scale=1.0, asof=None)   (N+1,) array for src/simulate.py
                                                         and src.lattice.forward_factor
    projected_ex_dates(fund, cal=None, *, asof=None)      the projected ex-dates on cal
    per_event_yield(fund, *, asof=None)                   q, before scaling
    event_history(fund, *, asof=None)                     every past event with its yield
    recent_events(fund, *, asof=None)                     the events behind q and the dates
    asof_close(fund, *, asof=None)                        the close q is measured against

Model (AGENTS.md, "Working plan > Distributions"; DECISIONS.md, 2026-12-07). The cash
distribution on a projected ex-date t is proportional to the reference level at the close
before it, and zero on every other close:

    dist_t = q_t * I_{t-1},   q_t = q on projected ex-dates, 0 elsewhere,   q_0 = 0.

This is the form src/simulate.py (dist_t = q_sched[t] * I[t-1]) and src.lattice.forward_factor
take. Under the drift condition E_{t-1}[I_t + dist_t] = growth_t I_{t-1}, so an ex-date lowers
the expected level by q I_{t-1}. A fixed cash amount in reference units cannot be written in
this form, because q_t would then depend on the path's own I_{t-1}.

Per-event yield. A past event's yield is its cash distribution per share divided by the
fund's close on the trading day before the ex-date (the S_{t-1} behind I_{t-1} above); this
is the quantity q forecasts. q is the source events' mean cash distribution per share divided
by the fund's close at the as-of date (config.toml [distributions] yield_rule = "cash_spot").
For the forward contract that close is S_0, so on a path still at I = 100 the schedule pays
exactly the last year's mean distribution, 100 d / S_0 in reference units. yield_rule = "mean"
(the mean of the source events' yields) and "last" (the latest event's yield) are the
alternatives; the back-check in scripts/04_distributions.py compares all three.

Source events. The fund's last n_last = 4 ex-dates on or before the as-of date. Of two that
lie within slot_gap_days = 28 days of each other modulo 364 days (the same week of the year),
only the more recent is kept. A quarterly payer keeps all four; a fund that paid once a year
(XLK until 2005) keeps one, so it is not credited four distributions a year. As of 19 Nov 2026
the source events of VTI and XLK are their four ex-dates of the last year.

Projected ex-dates. Each source ex-date moves forward by whole 52-week steps (shift = "52w",
so it keeps its weekday) or whole calendar years ("1y"), the fewest that put it after the
trade date cal.dates[0]. A date that is not a close of cal moves to the next close. It is kept
if that close is one of 1..N. Two source events landing on one close add their yields (only
possible with the slot rule turned off).

GLD holds bullion and pays nothing: it has no dividend file, and its Close equals its Adj
Close on every row (scripts/01_check_data.py). Its schedule is all zeros.

Information. Every public function takes asof, by default the information cutoff (19 Nov
2026). Closes and distributions are loaded through src.data with cutoff=asof and filtered on
asof again, so nothing dated after asof reaches a result. For a past contract pass its
calendar (src.trading_calendar.calendar_from_dates) and asof = its trade date. An asof after
cal.dates[0] raises, since it would use information the desk did not have at the trade date.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import CFG, CUTOFF
from src.data import load_dividends, load_fund
from src.interfaces import ContractCalendar
from src.trading_calendar import contract_calendar

SETTINGS: dict = CFG["distributions"]
N_LAST = int(SETTINGS["n_last"])
SHIFT = str(SETTINGS["shift"])
SLOT_GAP_DAYS = int(SETTINGS["slot_gap_days"])
YIELD_RULE = str(SETTINGS["yield_rule"])
SCALE_DOWN = float(SETTINGS["scale_down"])   # T17's half-down run
SCALE_UP = float(SETTINGS["scale_up"])       # T17's half-up run

WEEKS52 = 364  # days in 52 weeks
SHIFTS = ("52w", "1y")
YIELD_RULES = ("mean", "last", "cash_spot")
EVENT_COLUMNS = ["ex_date", "div", "prev_date", "prev_close", "yield"]


# --------------------------------------------------------------------------------------
# Dates and the as-of rule
# --------------------------------------------------------------------------------------

def _day(x) -> np.datetime64:
    return np.datetime64(pd.Timestamp(x).date(), "D")


def asof_date(asof=None) -> dt.date:
    """The as-of date as a datetime.date: the cutoff when None; later than the cutoff raises."""
    d = CUTOFF if asof is None else pd.Timestamp(asof).date()
    if d > CUTOFF:
        raise ValueError(f"asof {d} is after the information cutoff {CUTOFF}")
    return d


def _check_calendar(cal: ContractCalendar, asof: dt.date) -> None:
    if _day(asof) > cal.dates[0]:
        raise ValueError(
            f"asof {asof} is after the calendar's trade date {cal.dates[0]}: the schedule would "
            "use information the desk did not have. For a past contract pass asof = its trade date.")


# --------------------------------------------------------------------------------------
# Past events
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _first_ex_date(fund_name: str) -> pd.Timestamp | None:
    """First ex-date in the fund's dividend file; None for GLD, which has no file.

    Used only to skip loading when asof precedes it: src.data_io.load_raw_csv raises when the
    cutoff is before a file's first row (TASKS.md, T10 follow-up for T3). Either way the
    result is "no event on or before asof", the same as truncated data gives.
    """
    dv = load_dividends(fund_name)
    return None if dv.empty else pd.Timestamp(dv["date"].min())


def _no_events() -> pd.DataFrame:
    return pd.DataFrame({"ex_date": pd.Series(dtype="datetime64[ns]"), "div": pd.Series(dtype=float),
                         "prev_date": pd.Series(dtype="datetime64[ns]"),
                         "prev_close": pd.Series(dtype=float), "yield": pd.Series(dtype=float)})


@lru_cache(maxsize=1024)
def _load(fund_name: str, asof: dt.date) -> tuple[pd.DataFrame, float]:
    """(events on or before asof, the fund's close at asof); (empty, nan) before any event."""
    first = _first_ex_date(fund_name)
    if first is None or pd.Timestamp(asof) < first:
        return _no_events(), float("nan")
    px = load_fund(fund_name, cutoff=asof)
    px = px[px["date"] <= pd.Timestamp(asof)].reset_index(drop=True)
    ev = pd.DataFrame({"ex_date": px["date"], "div": px["div"],
                       "prev_date": px["date"].shift(), "prev_close": px["close"].shift()})
    ev = ev[(ev["div"] > 0) & ev["prev_close"].notna()].reset_index(drop=True)
    ev["yield"] = ev["div"] / ev["prev_close"]
    return ev[EVENT_COLUMNS], float(px["close"].iloc[-1])


def event_history(fund_name: str, *, asof=None) -> pd.DataFrame:
    """Every distribution with ex-date on or before asof, oldest first.

    Columns: ex_date, div (cash per share, on Close's split basis), prev_date and prev_close
    (the fund's close on the trading day before the ex-date), yield = div / prev_close.
    Empty for GLD. Loaded with src.data.load_fund(fund_name, cutoff=asof).
    """
    return _load(fund_name, asof_date(asof))[0].copy()


def asof_close(fund_name: str, *, asof=None) -> float:
    """The fund's close on the last trading day on or before asof (USD per share, Close's
    split basis); nan if the fund had paid no distribution by then (it is then not needed)."""
    return _load(fund_name, asof_date(asof))[1]


def _circular_gap(a: np.ndarray, b: int, period: int = WEEKS52) -> np.ndarray:
    """Distance in days between dates a and b modulo period (0 to period/2)."""
    x = np.mod(np.asarray(a, dtype=np.int64) - b, period)
    return np.minimum(x, period - x)


def select_sources(events: pd.DataFrame, *, n_last: int = N_LAST,
                   slot_gap_days: int | None = SLOT_GAP_DAYS) -> pd.DataFrame:
    """The events a schedule is projected from, oldest first.

    The last n_last rows of `events` (sorted by ex_date). With slot_gap_days set, an event
    within slot_gap_days of a more recent kept one, modulo 364 days, is dropped (the same week
    of the year). None or 0 keeps all n_last.
    """
    last = events.sort_values("ex_date").tail(n_last)
    if not slot_gap_days or last.empty:
        return last.reset_index(drop=True)
    days = last["ex_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    keep: list[int] = []
    for i in range(len(days) - 1, -1, -1):  # most recent first
        if all(_circular_gap(days[i], days[j]) >= slot_gap_days for j in keep):
            keep.append(i)
    return last.iloc[sorted(keep)].reset_index(drop=True)


def recent_events(fund_name: str, *, asof=None) -> pd.DataFrame:
    """The source events behind q and the projected ex-dates (event_history columns).

    The last four ex-dates on or before asof, less any in the same week of the year as a more
    recent one (config.toml [distributions]). Empty for GLD.
    """
    return select_sources(event_history(fund_name, asof=asof))


def yield_of(sources: pd.DataFrame, rule: str = YIELD_RULE, spot: float | None = None) -> float:
    """Per-event yield from the source events, a decimal.

    "mean"       mean of their yields, div / close before the ex-date
    "last"       the latest event's yield
    "cash_spot"  mean cash distribution per share over `spot`, the close at the as-of date
    0.0 if there are no source events.
    """
    if rule not in YIELD_RULES:
        raise ValueError(f"yield rule must be one of {YIELD_RULES}; got {rule!r}")
    if sources.empty:
        return 0.0
    src = sources.sort_values("ex_date")
    if rule == "mean":
        return float(src["yield"].mean())
    if rule == "last":
        return float(src["yield"].iloc[-1])
    if spot is None or not (np.isfinite(spot) and spot > 0):
        raise ValueError(f"rule 'cash_spot' needs a positive close at the as-of date; got {spot}")
    return float(src["div"].mean() / spot)


def per_event_yield(fund_name: str, *, asof=None) -> float:
    """q: the per-event yield as of asof, a decimal (0.0028 is 0.28% of I_{t-1} per event).

    From recent_events(fund_name, asof=asof) by config.toml [distributions] yield_rule (see
    yield_of): by default their mean cash distribution per share over asof_close(fund_name,
    asof=asof). 0.0 for GLD.
    """
    return yield_of(recent_events(fund_name, asof=asof), YIELD_RULE, asof_close(fund_name, asof=asof))


# --------------------------------------------------------------------------------------
# Projection onto a calendar
# --------------------------------------------------------------------------------------

def shift_past(dates, after, shift: str = SHIFT) -> np.ndarray:
    """Each date moved forward by the fewest whole steps (at least one) that put it after `after`.

    shift = "52w": steps of 364 days, so the weekday is kept. "1y": whole calendar years
    (29 Feb goes to 28 Feb). Returns datetime64[D].
    """
    if shift not in SHIFTS:
        raise ValueError(f"shift must be one of {SHIFTS}; got {shift!r}")
    a = _day(after)
    d = np.asarray(dates, dtype="datetime64[D]").reshape(-1)
    if shift == "52w":
        gap = (a - d).astype(np.int64)
        k = np.maximum(1, gap // WEEKS52 + 1)
        return d + (k * WEEKS52).astype("timedelta64[D]")
    out = []
    for x in d:
        ts, k = pd.Timestamp(x), 1
        while _day(ts + pd.DateOffset(years=k)) <= a:
            k += 1
        out.append(_day(ts + pd.DateOffset(years=k)))
    return np.array(out, dtype="datetime64[D]")


def close_index(dates, cal: ContractCalendar) -> np.ndarray:
    """Index t of the first close of cal on or after each date; -1 where t is not in 1..N."""
    d = np.asarray(dates, dtype="datetime64[D]").reshape(-1)
    t = np.searchsorted(cal.dates, d, side="left")
    return np.where((t >= 1) & (t <= cal.N), t, -1)


def project_events(sources: pd.DataFrame, cal: ContractCalendar, *,
                   shift: str = SHIFT) -> pd.DataFrame:
    """Source events projected onto cal, one row per source event that lands in closes 1..N.

    Columns: source_ex_date, source_div, source_yield, shifted_date (after the 52-week or
    yearly steps), ex_date (that date or the next close of cal), t, u. Sorted by t.
    """
    cols = ["source_ex_date", "source_div", "source_yield", "shifted_date", "ex_date", "t", "u"]
    if sources.empty:
        return pd.DataFrame(columns=cols)
    src = sources["ex_date"].to_numpy().astype("datetime64[D]")
    shifted = shift_past(src, cal.dates[0], shift)
    t = close_index(shifted, cal)
    ok = t >= 1
    out = pd.DataFrame({
        "source_ex_date": src[ok], "source_div": sources["div"].to_numpy()[ok],
        "source_yield": sources["yield"].to_numpy()[ok], "shifted_date": shifted[ok],
        "ex_date": cal.dates[t[ok]], "t": t[ok], "u": cal.u[t[ok]],
    })
    return out.sort_values(["t", "source_ex_date"]).reset_index(drop=True)[cols]


def _projection(fund_name: str, cal: ContractCalendar | None, asof) -> tuple[ContractCalendar, pd.DataFrame, float]:
    cal = contract_calendar() if cal is None else cal
    d = asof_date(asof)
    _check_calendar(cal, d)
    src = recent_events(fund_name, asof=d)
    return cal, project_events(src, cal), per_event_yield(fund_name, asof=d)


def projected_ex_dates(fund_name: str, cal: ContractCalendar | None = None, *,
                       asof=None) -> np.ndarray:
    """Projected ex-dates on cal (default: the forward contract), datetime64[D], sorted.

    Each recent_events ex-date moved forward by 52-week steps until after cal.dates[0], then
    to the next close of cal; only closes 1..N are kept. Empty for GLD.
    """
    _, proj, _ = _projection(fund_name, cal, asof)
    return np.unique(proj["ex_date"].to_numpy().astype("datetime64[D]"))


def q_schedule(fund_name: str, cal: ContractCalendar | None = None, *, scale: float = 1.0,
               asof=None) -> np.ndarray:
    """(cal.N + 1,) float array. q[t] is the per-event yield credited at close t, so that
    dist_t = q[t] * I[t-1] (src/simulate.py) and src.lattice.forward_factor(u, r, q_sched) use it
    directly. q[0] = 0. Zero off projected ex-dates. All zeros for GLD.

    cal    defaults to src.trading_calendar.contract_calendar(). For a past contract pass
           calendar_from_dates(dates) with asof = its trade date.
    scale  multiplies q (SCALE_DOWN = 0.5 and SCALE_UP = 1.5 are the sensitivity runs).
    asof   last date whose closes and distributions may be used (default: the cutoff,
           19 Nov 2026); must not be after cal.dates[0].
    """
    scale = float(scale)
    if not (np.isfinite(scale) and scale >= 0):
        raise ValueError(f"scale must be finite and >= 0; got {scale}")
    cal, proj, q = _projection(fund_name, cal, asof)
    out = np.zeros(cal.N + 1)
    np.add.at(out, proj["t"].to_numpy(dtype=np.int64), scale * q)
    if out[0] != 0 or np.any(out >= 1):
        raise ValueError(f"{fund_name}: q_schedule out of range (q[0] = {out[0]}, max {out.max()})")
    return out


def schedule_table(fund_name: str, cal: ContractCalendar | None = None, *,
                   asof=None) -> pd.DataFrame:
    """One row per projected ex-date: fund, ex_date, t, u, q, q_down, q_up, and the source
    event (source_ex_date, source_div, source_yield). q_down and q_up are q times SCALE_DOWN
    and SCALE_UP. Empty for GLD."""
    cal, proj, q = _projection(fund_name, cal, asof)
    out = proj.assign(fund=fund_name, q=q, q_down=SCALE_DOWN * q, q_up=SCALE_UP * q)
    return out[["fund", "ex_date", "t", "u", "q", "q_down", "q_up", "source_ex_date",
                "source_div", "source_yield"]]
