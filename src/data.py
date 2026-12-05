"""Cleaned fund series, the historical short rate, and the data checks (T3).

    load_fund(name)       date, close, div, total_ret for VTI, GLD or XLK
    short_rate_cc(dates)  DTB3 as a continuously compounded rate per year, on any dates
    nyse_holidays(y0, y1) full-day NYSE closures, by rule plus the special closures since 1998
    check_* functions     one row per check for outputs/tables/data_checks.csv

Conventions
- close is Yahoo's "Close": split-adjusted, not adjusted for distributions. The contract's
  reference level is built from it (I_t = 100 S_t / S_0). "Adj Close" is read only to check
  the dividend file, never used as a price, because it already strips distributions.
- div is the cash distribution per share on its ex-date, on the same split basis as close,
  and 0 on every other day. GLD pays none.
- total_ret_t = (close_t + div_t) / close_{t-1} - 1, a simple daily total return over one
  trading day (whatever the calendar gap). The first row is NaN.
- Every loader goes through src.data_io.load_raw_csv, so hashes are checked and rows after
  the information cutoff (19 Nov 2026, or an earlier cutoff= for past-contract refits) are
  dropped before anything else happens.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from dateutil.easter import easter

from src.config import CUTOFF, FUNDS
from src.data_io import load_raw_csv
from src.trading_calendar import trading_days

# Raw-file names (config.toml [data.raw.*]) per fund. GLD has no distribution file.
PRICE_FILE = {f: f"{f}_prices" for f in FUNDS}
DIVIDEND_FILE = {"VTI": "VTI_dividends", "XLK": "XLK_dividends"}

# DTB3 is quoted on a discount basis for a 13-week (91-day) bill, 360-day year.
DTB3_DAYS = 91

# Splits in the price history: first trading day on the split-adjusted basis, and the ratio.
# Sources in AGENTS.md ("Data facts checked so far").
SPLITS = {
    "VTI": (dt.date(2008, 6, 18), 2),
    "XLK": (dt.date(2025, 12, 5), 2),
}

# Full-day NYSE closures that no holiday rule produces, from 1998 on.
SPECIAL_CLOSURES = {
    dt.date(2001, 9, 11): "September 11 attacks",
    dt.date(2001, 9, 12): "September 11 attacks",
    dt.date(2001, 9, 13): "September 11 attacks",
    dt.date(2001, 9, 14): "September 11 attacks",
    dt.date(2004, 6, 11): "National day of mourning, President Reagan",
    dt.date(2007, 1, 2): "National day of mourning, President Ford",
    dt.date(2012, 10, 29): "Hurricane Sandy",
    dt.date(2012, 10, 30): "Hurricane Sandy",
    dt.date(2018, 12, 5): "National day of mourning, President G. H. W. Bush",
    dt.date(2025, 1, 9): "National day of mourning, President Carter",
}

# Outlier flags for the data check (flagged rows are listed and kept, not removed).
OUTLIER_ABS_RET = 0.10   # |simple price return| above 10% in a day
OUTLIER_Z = 6.0          # or more than 6 times the SD of the previous 60 returns
OUTLIER_WINDOW = 60
STALE_RUN = 3            # this many identical closes in a row is flagged


# --------------------------------------------------------------------------------------
# NYSE calendar for the past, by rule
# --------------------------------------------------------------------------------------

def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th given weekday of a month (n = -1 for the last). Monday is 0."""
    if n > 0:
        d = dt.date(year, month, 1)
        d += dt.timedelta(days=(weekday - d.weekday()) % 7)
        return d + dt.timedelta(weeks=n - 1)
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: dt.date, saturday_to_friday: bool = True) -> dt.date | None:
    """Saturday holidays move to Friday, Sunday holidays to Monday (NYSE practice)."""
    if d.weekday() == 5:
        return d - dt.timedelta(days=1) if saturday_to_friday else None
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def nyse_holidays(first_year: int, last_year: int) -> dict[dt.date, str]:
    """Weekday full-day NYSE closures from first_year to last_year, with their names.

    Rules: New Year's Day (Sunday -> Monday; a Saturday New Year is not moved to the Friday
    before), Martin Luther King Jr. Day (from 1998), Washington's Birthday, Good Friday,
    Memorial Day, Juneteenth (from 2022), Independence Day, Labor Day, Thanksgiving,
    Christmas; plus SPECIAL_CLOSURES. The contract-window list in config.toml is a test of
    these rules (tests/test_data.py).
    """
    out: dict[dt.date, str] = {}
    for y in range(first_year, last_year + 1):
        rules: list[tuple[dt.date | None, str]] = [
            (_observed(dt.date(y, 1, 1), saturday_to_friday=False), "New Year's Day"),
            (_nth_weekday(y, 2, 0, 3), "Washington's Birthday"),
            (easter(y) - dt.timedelta(days=2), "Good Friday"),
            (_nth_weekday(y, 5, 0, -1), "Memorial Day"),
            (_observed(dt.date(y, 7, 4)), "Independence Day"),
            (_nth_weekday(y, 9, 0, 1), "Labor Day"),
            (_nth_weekday(y, 11, 3, 4), "Thanksgiving"),
            (_observed(dt.date(y, 12, 25)), "Christmas"),
        ]
        if y >= 1998:
            rules.append((_nth_weekday(y, 1, 0, 3), "Martin Luther King Jr. Day"))
        if y >= 2022:
            rules.append((_observed(dt.date(y, 6, 19)), "Juneteenth"))
        for d, name in rules:
            if d is not None and d.year == y and d.weekday() < 5:
                out[d] = name
    for d, name in SPECIAL_CLOSURES.items():
        if first_year <= d.year <= last_year:
            out[d] = name
    return dict(sorted(out.items()))


def nyse_trading_days(start, end) -> np.ndarray:
    """NYSE trading days from start to end inclusive (datetime64[D]), by the rules above."""
    s, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    return trading_days(s, e, list(nyse_holidays(s.year, e.year)))


# --------------------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------------------

class DataError(ValueError):
    pass


def _check_name(name: str) -> None:
    if name not in FUNDS:
        raise KeyError(f"unknown fund {name!r}; expected one of {FUNDS}")


def load_prices(name: str, *, cutoff: dt.date | None = None, record=None) -> pd.DataFrame:
    """Raw Yahoo prices for a fund: date, open, close, adj_close (cut at the cutoff)."""
    _check_name(name)
    df = load_raw_csv(PRICE_FILE[name], cutoff=cutoff, record=record)
    return df.rename(columns={"Open": "open", "Close": "close", "Adj Close": "adj_close"})[
        ["date", "open", "close", "adj_close"]]


def load_dividends(name: str, *, cutoff: dt.date | None = None, record=None) -> pd.DataFrame:
    """Cash distributions per share by ex-date: date, div. Empty for GLD."""
    _check_name(name)
    if name not in DIVIDEND_FILE:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"),
                             "div": pd.Series(dtype=float)})
    df = load_raw_csv(DIVIDEND_FILE[name], cutoff=cutoff, record=record)
    return df.rename(columns={"Dividends": "div"})[["date", "div"]]


def load_fund(name: str, *, cutoff: dt.date | None = None, record=None) -> pd.DataFrame:
    """Daily series for one fund: date, close, div, total_ret.

    div is the cash distribution per share on its ex-date (0 elsewhere), on the same
    split basis as close; total_ret = (close + div) / close.shift() - 1, NaN on the first row.
    Raises DataError if the prices have a duplicate date or a non-positive close, or if a
    distribution falls on a date that is not in the price file.
    """
    px = load_prices(name, cutoff=cutoff, record=record)
    dv = load_dividends(name, cutoff=cutoff, record=record)
    if px["date"].duplicated().any():
        raise DataError(f"{name}: duplicate dates in the price file")
    if not (px["close"] > 0).all():
        raise DataError(f"{name}: non-positive or missing close")
    if dv["date"].duplicated().any():
        raise DataError(f"{name}: two distributions on one ex-date")
    off = set(dv["date"]) - set(px["date"])
    if off:
        raise DataError(f"{name}: distribution dates not in the price file: "
                        f"{sorted(d.date() for d in off)}")
    out = px[["date", "close"]].merge(dv, on="date", how="left")
    out["div"] = out["div"].fillna(0.0)
    out["total_ret"] = (out["close"] + out["div"]) / out["close"].shift() - 1.0
    return out.reset_index(drop=True)


def discount_to_cc(discount_pct, days: int = DTB3_DAYS):
    """Bank-discount yield in percent -> continuously compounded rate per year (act/365).

    A bill with discount yield d costs 1 - d * days/360 per dollar of face value, so the
    continuously compounded rate over its life is -ln(price) * 365 / days.
    """
    d = np.asarray(discount_pct, dtype=float) / 100.0
    price = 1.0 - d * days / 360.0
    return -np.log(price) * 365.0 / days


def short_rate_cc(dates=None, *, cutoff: dt.date | None = None, record=None) -> pd.Series:
    """DTB3 as a continuously compounded rate per year (decimal), indexed by date.

    Blank DTB3 days (bond market closed) take the last published rate. With dates=None the
    index is DTB3's own dates; with dates given, the result has one value per date, each the
    last rate published on or before that date (stock-market days such as Columbus Day and
    Veterans Day have no DTB3 row of their own). The rate on date t is the one known at
    close t; a past contract's cash growth from t-1 to t should use the rate at t-1.
    """
    raw = load_raw_csv("DTB3", cutoff=cutoff, record=record)
    s = pd.to_numeric(raw["DTB3"], errors="coerce")
    rate = pd.Series(discount_to_cc(s.to_numpy()), index=pd.DatetimeIndex(raw["date"]),
                     name="r_cc").ffill()
    if dates is None:
        return rate.dropna()
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    out = rate.dropna().reindex(rate.dropna().index.union(idx)).ffill().reindex(idx)
    if out.isna().any():
        first = out[out.isna()].index[0].date()
        raise DataError(f"no DTB3 rate published on or before {first}")
    return out


# --------------------------------------------------------------------------------------
# Checks: each returns rows for data_checks.csv
# --------------------------------------------------------------------------------------

@dataclass
class Check:
    check: str
    fund: str
    result: str   # "pass", "fail" or "note" (informational; nothing to fix)
    value: float | str
    detail: str

    def row(self) -> dict:
        return self.__dict__.copy()


def _pf(ok: bool) -> str:
    return "pass" if ok else "fail"


def check_rows(px: pd.DataFrame, name: str) -> list[Check]:
    dup = int(px["date"].duplicated().sum())
    nan = int(px[["open", "close", "adj_close"]].isna().any(axis=1).sum())
    nonpos = int((px["close"] <= 0).sum())
    order = bool(px["date"].is_monotonic_increasing)
    same = (px["close"].diff() == 0).astype(int)
    runs = same.groupby((same == 0).cumsum()).cumsum()  # identical closes in a row, minus one
    long_runs = int((runs >= STALE_RUN - 1).sum())
    return [
        Check("duplicate dates", name, _pf(dup == 0), dup, "rows sharing a date"),
        Check("missing values", name, _pf(nan == 0), nan, "rows with a blank open, close or adj close"),
        Check("non-positive close", name, _pf(nonpos == 0), nonpos, "closes <= 0"),
        Check("dates in order", name, _pf(order), int(order), "dates strictly increasing after sorting"),
        Check("repeated closes", name, "note", int(same.sum()),
              f"days whose close equals the previous close; {long_runs} fall in runs of "
              f"{STALE_RUN} or more identical closes"),
    ]


def check_calendar(px: pd.DataFrame, name: str) -> tuple[list[Check], pd.DataFrame]:
    """Weekdays missing from the data that are not NYSE holidays, and data on holidays."""
    have = set(px["date"].dt.date)
    start, end = min(have), max(have)
    expected = set(nyse_trading_days(start, end).astype(dt.date))
    hol = nyse_holidays(start.year, end.year)
    missing = sorted(expected - have)
    extra = sorted(have - expected)
    detail = pd.DataFrame(
        [{"fund": name, "date": d, "issue": "missing trading day"} for d in missing]
        + [{"fund": name, "date": d, "issue": f"data on a closure ({hol.get(d, 'weekend')})"}
           for d in extra])
    return [
        Check("missing trading days", name, _pf(not missing), len(missing),
              f"NYSE trading days {start} to {end} absent from the file"),
        Check("rows on market closures", name, _pf(not extra), len(extra),
              "rows dated on a weekend or NYSE holiday"),
        Check("first trading day", name, "note", str(start), "start of the fund's history in the file"),
    ], detail


def check_cross_fund_dates(prices: dict[str, pd.DataFrame]) -> list[Check]:
    starts = {f: px["date"].min() for f, px in prices.items()}
    common_start = max(starts.values())
    sets = {f: set(px.loc[px["date"] >= common_start, "date"]) for f, px in prices.items()}
    union = set().union(*sets.values())
    gaps = {f: len(union - s) for f, s in sets.items()}
    ok = all(v == 0 for v in gaps.values())
    return [Check("same dates across funds", "all", _pf(ok), sum(gaps.values()),
                  f"from {common_start.date()} (latest first date); dates missing per fund: {gaps}")]


def outlier_table(px: pd.DataFrame, name: str) -> pd.DataFrame:
    r = px["close"].pct_change()
    sd = r.shift(1).rolling(OUTLIER_WINDOW, min_periods=20).std()
    z = r / sd
    flag = (r.abs() > OUTLIER_ABS_RET) | (z.abs() > OUTLIER_Z)
    return pd.DataFrame({"fund": name, "date": px["date"].dt.date, "close": px["close"],
                         "price_ret": r, "z_vs_prior_60d": z})[flag.fillna(False)]


def check_outliers(px: pd.DataFrame, name: str) -> tuple[list[Check], pd.DataFrame]:
    tab = outlier_table(px, name)
    top = tab.reindex(tab["price_ret"].abs().sort_values(ascending=False).index).head(3)
    biggest = ", ".join(f"{d} {x:+.1%}" for d, x in zip(top["date"], top["price_ret"]))
    return [Check("outlier returns", name, "note", len(tab),
                  f"|return| > {OUTLIER_ABS_RET:.0%} or > {OUTLIER_Z:g} SD of the prior "
                  f"{OUTLIER_WINDOW} days; kept, listed in data_outliers.csv; largest: {biggest}")], tab


def check_split(px: pd.DataFrame, name: str) -> list[Check]:
    if name not in SPLITS:
        r = px["close"].pct_change()
        halved = int(((1 + r) < 0.6).sum() + ((1 + r) > 1.6).sum())
        return [Check("no split jumps", name, _pf(halved == 0), halved,
                      "days with close ratio below 0.6 or above 1.6 (no split known for this fund)")]
    day, ratio = SPLITS[name]
    d = pd.Timestamp(day)
    i = int(px.index[px["date"] == d][0])
    win = px.iloc[i - 5:i + 6]
    gross = (win["close"] / win["close"].shift()).dropna()
    worst = float((gross - 1).abs().max())
    ok = worst < (1 - 1 / ratio) / 2  # a missed 2-for-1 split would show a 50% move
    return [Check("split-adjusted closes", name, _pf(ok), round(worst, 4),
                  f"largest |daily return| within 5 trading days of the {ratio}-for-1 split "
                  f"effective {day}; an unadjusted series would move about "
                  f"{1 - 1 / ratio:.0%} on that day")]


def check_split_dividends(dv: pd.DataFrame, name: str) -> list[Check]:
    """Dividends per share just before and after the split should be of the same size."""
    if name not in SPLITS or dv.empty:
        return []
    day, ratio = SPLITS[name]
    before = dv[dv["date"] < pd.Timestamp(day)].tail(4)["div"]
    after = dv[dv["date"] >= pd.Timestamp(day)].head(4)["div"]
    if before.empty or after.empty:
        return []
    rel = float(after.mean() / before.mean())
    ok = 1 / math.sqrt(ratio) < rel < math.sqrt(ratio)  # a basis error would give about ratio or 1/ratio
    return [Check("split-adjusted dividends", name, _pf(ok), round(rel, 3),
                  f"mean of the {len(after)} dividends from {day} over the mean of the "
                  f"{len(before)} before; about {ratio} or {1 / ratio:.1f} would mean one side is "
                  "on the wrong split basis")]


def implied_dividends(px: pd.DataFrame) -> pd.Series:
    """Dividend per share implied by Yahoo's Adj Close / Close ratio stepping on ex-dates.

    Yahoo scales every close before an ex-date by (1 - d / close_{t-1}), so
    d_t = close_{t-1} * (1 - ratio_{t-1} / ratio_t) with ratio = adj_close / close.
    """
    ratio = px["adj_close"] / px["close"]
    return px["close"].shift() * (1.0 - ratio.shift() / ratio)


def dividend_table(px: pd.DataFrame, dv: pd.DataFrame, name: str, min_div: float = 1e-3) -> pd.DataFrame:
    """Every ex-date in the file, plus every Adj Close step implying more than min_div a share.

    implied is read on every listed date, so a tiny dividend in the file (XLK paid $0.0005 in
    December 1999) is still compared; steps below min_div that are not in the file are
    rounding in Adj Close (6 decimals) and are not listed.
    """
    imp = pd.DataFrame({"date": px["date"], "implied": implied_dividends(px),
                        "prev_close": px["close"].shift(), "open": px["open"]})
    dates = set(dv["date"]) | set(imp.loc[imp["implied"].abs() > min_div, "date"])
    tab = imp[imp["date"].isin(dates)].merge(dv, on="date", how="outer")
    tab.insert(0, "fund", name)
    tab["rel_diff"] = tab["implied"] / tab["div"] - 1.0
    tab["yield"] = tab["div"] / tab["prev_close"]
    tab["overnight_ret"] = tab["open"] / tab["prev_close"] - 1.0
    tab["date"] = tab["date"].dt.date
    cols = ["fund", "date", "div", "implied", "rel_diff", "prev_close", "yield", "open", "overnight_ret"]
    return tab[cols].sort_values("date").reset_index(drop=True)


def check_dividends(px: pd.DataFrame, dv: pd.DataFrame, name: str, tol: float = 0.01) -> tuple[list[Check], pd.DataFrame]:
    """Dividend file against Adj Close, event by event, and basic sanity."""
    if dv.empty:
        same = bool(np.allclose(px["adj_close"], px["close"], rtol=0, atol=1e-9))
        return [Check("no distributions", name, _pf(same), int(same),
                      "Adj Close equals Close on every row, so Yahoo records no distribution "
                      "(GLD holds bullion and pays none)")], pd.DataFrame()
    tab = dividend_table(px, dv, name)
    matched = tab["div"].notna() & tab["implied"].notna()
    only_file = int((tab["div"].notna() & tab["implied"].isna()).sum())
    only_adj = int(tab["div"].isna().sum())
    worst = float(tab.loc[matched, "rel_diff"].abs().max())
    on_day = set(dv["date"]) <= set(px["date"])
    ok = only_file == 0 and only_adj == 0 and worst < tol
    return [
        Check("dividend dates are trading days", name, _pf(on_day), len(dv),
              "every ex-date in the dividend file is a row of the price file"),
        Check("dividends positive", name, _pf(bool((dv["div"] > 0).all())), float(dv["div"].min()),
              "smallest dividend per share in the file"),
        Check("dividends match Adj Close", name, _pf(ok), round(worst, 6),
              f"{int(matched.sum())} ex-dates matched; largest relative gap between the file and "
              f"the dividend implied by Adj Close/Close; {only_file} in the file only, "
              f"{only_adj} implied by Adj Close only (steps above {1e-3} per share); tolerance {tol:.0%}"),
    ], tab


def exdate_drop_stats(px: pd.DataFrame, dv: pd.DataFrame, since=None) -> dict:
    """Mean overnight return on ex-dates against other days, and the mean dividend yield."""
    o = px["open"] / px["close"].shift() - 1.0
    is_ex = px["date"].isin(set(dv["date"]))
    valid = o.notna() & (px["open"] != px["close"])  # a few early rows carry open = close
    if since is not None:
        valid &= px["date"] >= pd.Timestamp(since)
    ex, other = o[is_ex & valid], o[~is_ex & valid]
    y = (px["date"].map(dict(zip(dv["date"], dv["div"]))) / px["close"].shift())[is_ex & valid]
    drop = float(other.mean() - ex.mean())
    se = math.sqrt(ex.var() / len(ex) + other.var() / len(other))
    return {"n_ex": len(ex), "share_down": float((ex < 0).mean()), "drop": drop,
            "yield": float(y.mean()), "se": se, "t_drop": drop / se,
            "t_gap": (drop - float(y.mean())) / se}


def check_exdate_drop(px: pd.DataFrame, dv: pd.DataFrame, name: str, recent_years: int = 10) -> list[Check]:
    """Aggregate test that the price falls by the dividend at the open of the ex-date.

    A single ex-date says little: a quarterly dividend (0.1% to 0.6% of the price) is small
    next to the overnight move (SD 0.5% to 1%). Across ex-dates, the mean overnight return
    (open over previous close) minus its mean on other days should be about minus the mean
    yield. Pass if the drop is within two standard errors of the yield (Welch t-statistic of
    drop minus yield, the value column). If the ex-dates were wrong the drop would be near
    zero and the test fails once the yield is more than two standard errors, which holds for
    the full history of both funds. Run on the full history and on the last recent_years.
    """
    if dv.empty:
        return []
    since = (pd.Timestamp(CUTOFF) - pd.DateOffset(years=recent_years)).date()
    out = []
    for label, start in [("full history", None), (f"since {since}", since)]:
        st = exdate_drop_stats(px, dv, since=start)
        out.append(Check(f"price drops on ex-dates, {label}", name, _pf(abs(st["t_gap"]) < 2),
                         round(st["t_gap"], 2),
                         f"{st['n_ex']} ex-dates; {st['share_down']:.0%} open below the previous "
                         f"close; mean overnight drop vs other days {st['drop']:.3%} "
                         f"(SE {st['se']:.3%}, t = {st['t_drop']:.1f}); mean yield {st['yield']:.3%}; "
                         f"a missing drop would give t = {-st['yield'] / st['se']:.1f}; "
                         "value is the t-statistic of drop minus yield"))
    return out


def check_second_source(prices: dict[str, pd.DataFrame], ss: pd.DataFrame) -> tuple[list[Check], pd.DataFrame]:
    rows = []
    for _, r in ss.iterrows():
        px = prices[r["fund"]].set_index("date")["close"]
        y = float(px.get(r["date"], np.nan))
        other = float(r["close"]) / float(r["split_factor"])
        rows.append({"fund": r["fund"], "date": r["date"].date(), "yahoo_close": y,
                     "second_source_close": float(r["close"]), "split_factor": int(r["split_factor"]),
                     "second_on_yahoo_basis": other, "diff": y - other, "source": r["source"],
                     "url": r["url"]})
    tab = pd.DataFrame(rows)
    checks = []
    for f, g in tab.groupby("fund", sort=False):
        tol = 0.005 / g["split_factor"] + 1e-4  # the second source prints cents
        ok = bool((g["diff"].abs() <= tol).all())
        checks.append(Check("close matches second source", f, _pf(ok), round(float(g["diff"].abs().max()), 4),
                            f"{len(g)} dates from {g['date'].min()} to {g['date'].max()} "
                            f"({', '.join(sorted(set(g['source'])))}); largest |Yahoo - second source| in USD"))
    return checks, tab


def check_dtb3(raw: pd.DataFrame, prices: dict[str, pd.DataFrame]) -> list[Check]:
    s = pd.to_numeric(raw["DTB3"], errors="coerce")
    blanks = int(s.isna().sum())
    lo, hi = float(s.min()), float(s.max())
    last = raw.loc[s.notna()].iloc[-1]
    r_last = float(discount_to_cc(float(last["DTB3"])))
    # every fund trading day after DTB3 starts must get a rate
    all_days = pd.DatetimeIndex(sorted(set().union(*(set(p["date"]) for p in prices.values()))))
    covered = short_rate_cc(all_days)
    return [
        Check("DTB3 blank days", "DTB3", "note", blanks,
              "rows with no rate (bond market closed); filled with the last published rate"),
        Check("DTB3 range", "DTB3", _pf(-1 < lo and hi < 20), f"{lo:.2f} to {hi:.2f}",
              f"discount yield in percent, all non-blank rows through the cutoff; {int((s < 0).sum())} "
              "rows are slightly negative (Sep-Oct 2015, Mar 2020), as published, and are kept"),
        Check("DTB3 last rate before cutoff", "DTB3", "note", round(r_last, 6),
              f"{last['date'].date()}: discount {float(last['DTB3']):.2f}% -> "
              f"{r_last:.4%} continuously compounded (91-day bill, act/365); contract r = 3.71%"),
        Check("rate on every fund trading day", "DTB3", _pf(bool(covered.notna().all())), len(covered),
              "fund trading days (all three files) that receive a DTB3 rate after filling forward"),
    ]


def check_cutoff(prices: dict[str, pd.DataFrame]) -> list[Check]:
    out = []
    for f, px in prices.items():
        last = px["date"].max().date()
        out.append(Check("information cutoff", f, _pf(last == CUTOFF), str(last),
                         f"last row used; must be the trade date {CUTOFF}"))
    return out
