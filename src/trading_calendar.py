"""Trading calendars and cash growth factors.

contract_calendar()         the forward contract: closes from Thu 19 Nov 2026 (t = 0) to
                            Fri 19 Nov 2027 (t = N = 251), NYSE holidays from config.toml
calendar_from_dates(dates)  a past contract: its actual trading days, taken from the price data
cash_growth(cal, r)         growth[t] = exp(r * (u_t - u_{t-1})), growth[0] = 1

u_t is calendar days since the trade date divided by 365 (handout section 3), so interest
accrues over weekends and holidays: 1/365 on most steps, 3/365 over a weekend.
"""
from __future__ import annotations

import datetime as dt
from collections import Counter

import numpy as np

from src.config import CFG, CONTRACT
from src.interfaces import ContractCalendar

DAY_COUNT = float(CONTRACT["day_count"])


def _as_day(x) -> np.datetime64:
    return np.datetime64(x, "D")


def trading_days(start, end, holidays) -> np.ndarray:
    """Weekdays from start to end inclusive that are not holidays, as datetime64[D]."""
    start, end = _as_day(start), _as_day(end)
    hol = np.array([_as_day(h) for h in holidays], dtype="datetime64[D]")
    days = np.arange(start, end + np.timedelta64(1, "D"), dtype="datetime64[D]")
    return days[np.is_busday(days, holidays=hol)]


def calendar_from_dates(dates) -> ContractCalendar:
    """Calendar for closes on the given dates; dates[0] is the trade date (t = 0)."""
    d = np.asarray(dates, dtype="datetime64[D]")
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("need a 1-d array of at least two dates")
    if np.any(np.diff(d) <= np.timedelta64(0, "D")):
        raise ValueError("dates must be strictly increasing")
    u = (d - d[0]).astype(np.int64) / DAY_COUNT
    return ContractCalendar(dates=d, u=u)


def contract_calendar() -> ContractCalendar:
    """The forward contract's calendar, checked against the handout (N = 251, u_N = 1)."""
    trade, final = CONTRACT["trade_date"], CONTRACT["final_date"]
    hol = CFG["calendar"]["holidays"]
    d = trading_days(trade, final, hol)
    if d[0] != _as_day(trade) or d[-1] != _as_day(final):
        raise RuntimeError("trade date or final date is not a trading day under config.toml holidays")
    cal = calendar_from_dates(d)
    if cal.N != CONTRACT["N"]:
        raise RuntimeError(f"calendar gives N = {cal.N}, handout says {CONTRACT['N']}")
    if not np.isclose(cal.u[-1], 1.0, rtol=0, atol=1e-15):
        raise RuntimeError(f"u_N = {cal.u[-1]}, handout says 1")
    for e in CFG["calendar"]["early_closes"]:
        if _as_day(e) not in d:
            raise RuntimeError(f"early close {e} should be a trading day")
    return cal


def step_days(cal: ContractCalendar) -> Counter:
    """How many steps have each length in calendar days, e.g. {1: 198, 3: 43, ...}."""
    days = np.diff(cal.dates).astype(np.int64)
    return Counter(int(x) for x in days)


def cash_growth(cal: ContractCalendar, r: float | None = None) -> np.ndarray:
    """growth[t] = exp(r * (u_t - u_{t-1})) with growth[0] = 1; r defaults to config.toml."""
    rate = CONTRACT["r"] if r is None else r
    return np.exp(rate * cal.dt)


def to_date(x: np.datetime64) -> dt.date:
    return x.astype("datetime64[D]").astype(dt.date)
