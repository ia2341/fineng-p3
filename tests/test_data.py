"""T3: cleaned series, short rate, and the data checks (src/data.py)."""
import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from src import data as D
from src.config import CFG, CONTRACT, CUTOFF, FUNDS
from src.data_io import load_raw_csv


@pytest.fixture(scope="module")
def prices():
    return {f: D.load_prices(f) for f in FUNDS}


@pytest.fixture(scope="module")
def divs():
    return {f: D.load_dividends(f) for f in FUNDS}


# ------------------------------------------------------------------ NYSE calendar by rule

def test_holiday_rules_reproduce_contract_window_list():
    start, end = CONTRACT["trade_date"], CONTRACT["final_date"]
    rule = {d for d in D.nyse_holidays(start.year, end.year) if start < d <= end}
    assert rule == set(CFG["calendar"]["holidays"])


@pytest.mark.parametrize("day, closed", [
    (dt.date(2021, 12, 31), False),  # New Year 2022 fell on a Saturday: no Friday holiday
    (dt.date(2021, 12, 24), True),   # Christmas 2021 on Saturday: observed Friday
    (dt.date(2022, 6, 20), True),    # first Juneteenth, observed Monday
    (dt.date(2021, 6, 18), False),   # no Juneteenth before 2022
    (dt.date(2012, 10, 29), True),   # Hurricane Sandy
    (dt.date(2025, 1, 9), True),     # President Carter
    (dt.date(2016, 3, 25), True),    # Good Friday
    (dt.date(2001, 9, 17), False),   # markets reopened after September 11
])
def test_holiday_rules_known_days(day, closed):
    assert (day in D.nyse_holidays(day.year, day.year)) == closed


# ------------------------------------------------------------------ loaders

@pytest.mark.parametrize("name", FUNDS)
def test_load_fund_shape_and_formula(name):
    df = D.load_fund(name)
    assert list(df.columns) == ["date", "close", "div", "total_ret"]
    assert df["date"].is_monotonic_increasing and not df["date"].duplicated().any()
    assert df["date"].iloc[-1] == pd.Timestamp(CUTOFF)
    assert math.isnan(df["total_ret"].iloc[0])
    expect = (df["close"] + df["div"]) / df["close"].shift() - 1
    np.testing.assert_allclose(df["total_ret"].iloc[1:], expect.iloc[1:], rtol=0, atol=1e-15)
    assert (df["div"] >= 0).all()


def test_total_return_on_a_known_ex_date():
    # VTI went ex 0.951 on 22 Dec 2025; the close that day was 337.60 (also on FinancialContent)
    df = D.load_fund("VTI").set_index("date")
    i = df.index.get_loc(pd.Timestamp("2025-12-22"))
    prev = df["close"].iloc[i - 1]
    assert df["div"].iloc[i] == pytest.approx(0.951)
    assert df["total_ret"].iloc[i] == pytest.approx((337.600006 + 0.951) / prev - 1, abs=1e-9)


def test_gld_pays_nothing():
    df = D.load_fund("GLD")
    assert (df["div"] == 0).all()
    np.testing.assert_allclose(df["total_ret"].iloc[1:], df["close"].pct_change().iloc[1:])


def test_earlier_cutoff_drops_later_prices_and_dividends():
    df = D.load_fund("XLK", cutoff=dt.date(2015, 6, 30))
    assert df["date"].max() <= pd.Timestamp("2015-06-30")
    dv = D.load_dividends("XLK", cutoff=dt.date(2015, 6, 30))
    assert dv["date"].max() <= pd.Timestamp("2015-06-30")
    assert df["div"].sum() == pytest.approx(dv["div"].sum())


def test_dividend_off_a_trading_day_is_refused(monkeypatch):
    bad = pd.DataFrame({"date": pd.to_datetime(["2020-01-04"]), "div": [0.5]})  # a Saturday
    monkeypatch.setattr(D, "load_dividends", lambda name, **kw: bad)
    with pytest.raises(D.DataError, match="not in the price file"):
        D.load_fund("VTI")


# ------------------------------------------------------------------ short rate

def test_discount_to_cc_by_hand():
    d = 4.16
    price = 1 - 0.0416 * 91 / 360
    assert D.discount_to_cc(d) == pytest.approx(-math.log(price) * 365 / 91, rel=1e-14)
    assert D.discount_to_cc(0.0) == 0.0
    # a positive discount yield understates the continuously compounded rate
    assert D.discount_to_cc(d) > d / 100


def test_short_rate_fills_bond_market_holidays():
    # Veterans Day 2025: stocks traded, DTB3 is blank
    raw = load_raw_csv("DTB3").set_index("date")["DTB3"]
    assert pd.isna(pd.to_numeric(raw.loc["2025-11-11"], errors="coerce"))
    r = D.short_rate_cc(pd.to_datetime(["2025-11-10", "2025-11-11", "2025-11-12"]))
    assert r.notna().all()
    assert r.iloc[1] == r.iloc[0]  # last published rate carried forward
    assert r.index[1] == pd.Timestamp("2025-11-11")


def test_short_rate_on_every_fund_trading_day(prices):
    days = pd.DatetimeIndex(sorted(set().union(*(set(p["date"]) for p in prices.values()))))
    r = D.short_rate_cc(days)
    assert len(r) == len(days) and r.notna().all()
    assert r.between(-0.01, 0.20).all()


def test_short_rate_refuses_dates_before_the_series():
    with pytest.raises(D.DataError):
        D.short_rate_cc(pd.to_datetime(["1950-01-03"]))


def test_short_rate_respects_cutoff():
    r = D.short_rate_cc()
    assert r.index.max() <= pd.Timestamp(CUTOFF)


# ------------------------------------------------------------------ checks detect what they should

def test_implied_dividend_recovers_a_known_amount():
    close = pd.Series([100.0, 101.0, 99.0, 100.0])
    d = 0.8  # ex-date at row 2
    factor = pd.Series([1 - d / 101.0, 1 - d / 101.0, 1.0, 1.0])
    px = pd.DataFrame({"close": close, "adj_close": close * factor})
    imp = D.implied_dividends(px)
    assert imp.iloc[2] == pytest.approx(d, rel=1e-12)
    assert abs(imp.iloc[1]) < 1e-12 and abs(imp.iloc[3]) < 1e-12


def test_all_checks_pass_on_the_data(prices, divs):
    checks = []
    for f in FUNDS:
        px, dv = prices[f], divs[f]
        checks += D.check_rows(px, f) + D.check_calendar(px, f)[0] + D.check_outliers(px, f)[0]
        checks += D.check_split(px, f) + D.check_split_dividends(dv, f)
        checks += D.check_dividends(px, dv, f)[0] + D.check_exdate_drop(px, dv, f)
    checks += D.check_cross_fund_dates(prices)
    checks += D.check_second_source(prices, load_raw_csv("second_source_closes"))[0]
    checks += D.check_dtb3(load_raw_csv("DTB3"), prices) + D.check_cutoff(prices)
    failed = [(c.check, c.fund, c.value) for c in checks if c.result == "fail"]
    assert not failed


def test_calendar_check_catches_a_missing_day(prices):
    px = prices["VTI"].drop(index=100).reset_index(drop=True)
    c, detail = D.check_calendar(px, "VTI")
    assert c[0].result == "fail" and c[0].value == 1
    assert detail["issue"].iloc[0] == "missing trading day"


def test_split_check_catches_unadjusted_prices(prices):
    px = prices["XLK"].copy()
    before = px["date"] < pd.Timestamp(D.SPLITS["XLK"][0])
    px.loc[before, "close"] *= 2
    assert D.check_split(px, "XLK")[0].result == "fail"


def test_split_dividend_check_catches_unadjusted_dividends(divs):
    dv = divs["XLK"].copy()
    dv.loc[dv["date"] < pd.Timestamp(D.SPLITS["XLK"][0]), "div"] *= 2
    assert D.check_split_dividends(dv, "XLK")[0].result == "fail"


def test_dividend_check_catches_a_wrong_amount(prices, divs):
    dv = divs["VTI"].copy()
    dv.loc[50, "div"] *= 1.05
    assert D.check_dividends(prices["VTI"], dv, "VTI")[0][2].result == "fail"


def test_exdate_check_catches_wrong_dates(prices, divs):
    # move every VTI ex-date two trading days later: the drop is no longer on those days
    px, dv = prices["VTI"], divs["VTI"].copy()
    pos = px.index[px["date"].isin(dv["date"])] + 2
    dv["date"] = px["date"].iloc[pos].to_numpy()
    full = D.check_exdate_drop(px, dv, "VTI")[0]
    assert full.result == "fail"


def test_second_source_check_catches_a_wrong_close(prices):
    ss = load_raw_csv("second_source_closes")
    ss.loc[0, "close"] = ss.loc[0, "close"] + 0.05
    checks, _ = D.check_second_source(prices, ss)
    assert {c.fund: c.result for c in checks}[ss.loc[0, "fund"]] == "fail"


def test_outlier_z_uses_past_returns_only(prices):
    px = prices["GLD"]
    full = D.outlier_table(px, "GLD")
    cut = D.outlier_table(px[px["date"] <= pd.Timestamp("2013-04-15")], "GLD")
    assert pd.Timestamp("2013-04-15").date() in set(cut["date"])
    a = full.set_index("date").loc[cut["date"], "z_vs_prior_60d"].to_numpy()
    np.testing.assert_allclose(a, cut["z_vs_prior_60d"].to_numpy())
