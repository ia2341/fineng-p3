"""src/distributions.py: the distribution schedule (TASKS.md, T10).

The data facts used below (ex-dates, dividends, closes) come from the hash-checked raw files
in data/raw, so they cannot change without a logged new download."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src import distributions as Dist
from src.config import CONTRACT, CUTOFF, FUNDS, fund, rng
from src.data import load_fund
from src.distributions import (event_history, per_event_yield, project_events,
                               projected_ex_dates, q_schedule, recent_events, select_sources,
                               shift_past)
from src.lattice import forward_factor
from src.simulate import simulate_paths
from src.trading_calendar import calendar_from_dates, contract_calendar

CAL = contract_calendar()
N = CAL.N
R = CONTRACT["r"]

# Last four ex-dates on or before 19 Nov 2026 (TASKS.md, T10) and the dates they project to.
SOURCES = {
    "VTI": ["2025-12-22", "2026-03-27", "2026-06-26", "2026-09-28"],
    "XLK": ["2025-12-22", "2026-03-23", "2026-06-22", "2026-09-21"],
}
PROJECTED = {
    # 2027-03-26 is Good Friday, so VTI's March date moves to the next close
    "VTI": ["2026-12-21", "2027-03-29", "2027-06-25", "2027-09-27"],
    "XLK": ["2026-12-21", "2027-03-22", "2027-06-21", "2027-09-20"],
}


def _days(xs) -> np.ndarray:
    return np.array(xs, dtype="datetime64[D]")


def past_cal(fund_name: str, asof: dt.date, n: int = N):
    """A past contract's calendar: the fund's trading days from asof, n closes after it."""
    d = load_fund(fund_name)["date"].to_numpy().astype("datetime64[D]")
    i = int(np.searchsorted(d, np.datetime64(asof, "D")))
    assert d[i] == np.datetime64(asof, "D"), "asof must be a trading day"
    return calendar_from_dates(d[i:i + n + 1])


@pytest.fixture
def fresh_cache():
    Dist._load.cache_clear()
    yield
    Dist._load.cache_clear()


@pytest.mark.parametrize("f", FUNDS)
def test_shape_and_first_close(f):
    q = q_schedule(f)
    assert q.shape == (N + 1,) and q.dtype == np.float64
    assert q[0] == 0.0
    assert np.all((q >= 0) & (q < 0.01))
    g = forward_factor(CAL.u, R, q)  # the lattice takes the schedule as it is
    assert np.allclose(g[1:], np.exp(R * CAL.dt[1:]) - q[1:], rtol=0, atol=1e-15)


@pytest.mark.parametrize("f", ["VTI", "XLK"])
def test_forward_events(f):
    src = recent_events(f)
    assert np.array_equal(src["ex_date"].to_numpy().astype("datetime64[D]"), _days(SOURCES[f]))
    dates = projected_ex_dates(f)
    assert dates.dtype == np.dtype("datetime64[D]")
    assert np.array_equal(dates, _days(PROJECTED[f]))
    months = pd.DatetimeIndex(dates).month.tolist()
    assert months == [12, 3, 6, 9]
    # 52-week steps keep the weekday except where a holiday moves the date
    shifted = shift_past(_days(SOURCES[f]), CAL.dates[0])
    assert np.array_equal(pd.DatetimeIndex(shifted).dayofweek, pd.DatetimeIndex(_days(SOURCES[f])).dayofweek)


@pytest.mark.parametrize("f", ["VTI", "XLK"])
def test_nonzero_only_on_projected_ex_dates(f):
    q = q_schedule(f)
    dates = projected_ex_dates(f)
    t = np.searchsorted(CAL.dates, dates)
    assert np.array_equal(CAL.dates[t], dates)  # each is a close of the contract
    assert np.all((t >= 1) & (t <= N))
    assert np.array_equal(np.flatnonzero(q), t)
    assert np.all(q[t] == per_event_yield(f))


def test_event_yield_is_against_the_close_before_the_ex_date():
    ev = event_history("XLK").set_index("ex_date")
    # Fri 19 Jun 2026 was a holiday (Juneteenth), so the close before Mon 22 Jun is Thu 18 Jun
    row = ev.loc[pd.Timestamp("2026-06-22")]
    assert row["prev_date"] == pd.Timestamp("2026-06-18")
    assert row["div"] == pytest.approx(0.228) and row["prev_close"] == pytest.approx(191.440002)
    assert row["yield"] == pytest.approx(0.228 / 191.440002, rel=1e-12)
    vti = event_history("VTI").set_index("ex_date").loc[pd.Timestamp("2025-12-22")]
    assert vti["prev_date"] == pd.Timestamp("2025-12-19")
    assert vti["yield"] == pytest.approx(0.951 / 336.220001, rel=1e-12)


def test_q_values_from_the_data():
    """q under each yield rule, from the dividends and closes in the raw files."""
    divs = {"VTI": [0.951, 0.998, 1.044, 0.956], "XLK": [0.219, 0.168, 0.228, 0.221]}
    s0 = {"VTI": 352.410004, "XLK": 160.690002}  # Yahoo closes on 19 Nov 2026, the handout's S_0
    for f in ["VTI", "XLK"]:
        src = recent_events(f)
        assert Dist.asof_close(f) == pytest.approx(s0[f], rel=1e-12)
        assert Dist.yield_of(src, "cash_spot", s0[f]) == pytest.approx(np.mean(divs[f]) / s0[f], rel=1e-12)
        assert Dist.yield_of(src, "mean") == pytest.approx(src["yield"].mean(), rel=1e-12)
        assert Dist.yield_of(src, "last") == pytest.approx(src["yield"].iloc[-1], rel=1e-12)
        assert per_event_yield(f) == Dist.yield_of(src, Dist.YIELD_RULE, s0[f])
        # cash_spot at I = 100 pays the last year's mean distribution in reference units,
        # 100 d / S_0 with the handout's S_0
        assert 100 * Dist.yield_of(src, "cash_spot", s0[f]) == pytest.approx(
            100 * np.mean(divs[f]) / fund(f)["S0"], rel=1e-7)


def test_gld_pays_nothing():
    assert event_history("GLD").empty and recent_events("GLD").empty
    assert per_event_yield("GLD") == 0.0
    d = projected_ex_dates("GLD")
    assert d.size == 0 and d.dtype == np.dtype("datetime64[D]")
    assert not q_schedule("GLD").any()
    assert not q_schedule("GLD", past_cal("GLD", dt.date(2015, 11, 19)), asof=dt.date(2015, 11, 19)).any()


def test_scale_is_linear():
    q = q_schedule("VTI")
    assert (Dist.SCALE_DOWN, Dist.SCALE_UP) == (0.5, 1.5)
    for s in [0.0, Dist.SCALE_DOWN, 1.0, Dist.SCALE_UP, 2.0]:
        assert np.allclose(q_schedule("VTI", scale=s), s * q, rtol=1e-15, atol=0)
    for bad in [-0.5, np.nan, np.inf]:
        with pytest.raises(ValueError):
            q_schedule("VTI", scale=bad)


def test_past_window_matches_what_was_paid():
    """With calendar_from_dates and asof = the trade date, the projection lands within two
    trading days of each ex-date the fund then paid (19 Nov 2021 to 18 Nov 2022)."""
    asof = dt.date(2021, 11, 19)
    for f in ["VTI", "XLK"]:
        cal = past_cal(f, asof)
        q = q_schedule(f, cal, asof=asof)
        assert q.shape == (cal.N + 1,) and q[0] == 0
        t_proj = np.flatnonzero(q)
        ev = event_history(f)
        paid = ev[(ev["ex_date"] > pd.Timestamp(cal.dates[0])) & (ev["ex_date"] <= pd.Timestamp(cal.dates[-1]))]
        t_paid = np.searchsorted(cal.dates, paid["ex_date"].to_numpy().astype("datetime64[D]"))
        assert len(t_proj) == len(t_paid) == 4
        assert np.max(np.abs(t_proj - t_paid)) <= 2
        assert np.allclose(q[t_proj], per_event_yield(f, asof=asof))


def test_asof_after_the_trade_date_or_the_cutoff_raises():
    cal = past_cal("VTI", dt.date(2019, 11, 19))
    with pytest.raises(ValueError, match="trade date"):
        q_schedule("VTI", cal)  # default asof (the cutoff) is after this contract's trade date
    with pytest.raises(ValueError, match="cutoff"):
        per_event_yield("VTI", asof=CUTOFF + dt.timedelta(days=1))


def test_earlier_asof_equals_truncated_data():
    full = event_history("XLK")
    close = load_fund("XLK").set_index("date")["close"]
    for asof in [dt.date(2012, 11, 19), dt.date(2020, 3, 18)]:
        trunc = full[full["ex_date"] <= pd.Timestamp(asof)].reset_index(drop=True)
        pd.testing.assert_frame_equal(event_history("XLK", asof=asof), trunc)
        src = select_sources(trunc)
        spot = float(close[:pd.Timestamp(asof)].iloc[-1])
        assert per_event_yield("XLK", asof=asof) == pytest.approx(
            Dist.yield_of(src, Dist.YIELD_RULE, spot), rel=1e-14)
        cal = past_cal("XLK", asof)
        expect = np.unique(project_events(src, cal)["ex_date"].to_numpy().astype("datetime64[D]"))
        assert np.array_equal(projected_ex_dates("XLK", cal, asof=asof), expect)


def test_no_data_after_asof_reaches_the_result(monkeypatch, fresh_cache):
    """A loader that ignores the cutoff and returns altered closes and extra distributions
    after asof changes nothing: the module filters on asof itself."""
    asof = dt.date(2019, 11, 19)
    cal = past_cal("VTI", asof)
    base_q = q_schedule("VTI", cal, asof=asof)
    base_ev = event_history("VTI", asof=asof)
    real = Dist.load_fund

    def tampered(name, *, cutoff=None, record=None):
        df = real(name)  # full history to 19 Nov 2026, cutoff ignored
        later = df["date"] > pd.Timestamp(asof)
        df.loc[later, "close"] *= 3.0
        df.loc[later, "div"] += 5.0
        return df

    Dist._load.cache_clear()
    monkeypatch.setattr(Dist, "load_fund", tampered)
    assert np.array_equal(q_schedule("VTI", cal, asof=asof), base_q)
    pd.testing.assert_frame_equal(event_history("VTI", asof=asof), base_ev)
    # and the tampering is visible when asof moves past it
    assert len(event_history("VTI", asof=dt.date(2019, 12, 20))) > len(base_ev) + 10


def test_slot_rule_on_an_annual_payer():
    """As of 18 Nov 2005 XLK had paid once a year (Dec 1999, 2002, 2003, 2004). The slot rule
    projects one December event; the last four as they are would credit three distributions
    on one close and a fourth a week earlier."""
    asof = dt.date(2005, 11, 18)
    hist = event_history("XLK", asof=asof)
    assert len(hist) == 4 and set(hist["ex_date"].dt.month) == {12}
    src = recent_events("XLK", asof=asof)
    assert src["ex_date"].tolist() == [pd.Timestamp("2004-12-17")]
    cal = past_cal("XLK", asof)
    q = q_schedule("XLK", cal, asof=asof)
    assert np.count_nonzero(q) == 1 and pd.Timestamp(cal.dates[np.flatnonzero(q)[0]]).month == 12
    raw = project_events(select_sources(hist, slot_gap_days=None), cal)
    assert len(raw) == 4 and raw["t"].nunique() == 2
    # quarterly payers keep all four
    assert len(recent_events("VTI", asof=dt.date(2010, 11, 19))) == 4


def test_shift_rules():
    after = np.datetime64("2026-11-19")
    assert shift_past(_days(["2025-12-22", "2024-12-23"]), after, "52w").tolist() == \
        _days(["2026-12-21", "2026-12-21"]).tolist()
    assert shift_past(_days(["2025-12-22", "2024-02-29"]), after, "1y").tolist() == \
        _days(["2026-12-22", "2027-02-28"]).tolist()
    # a date exactly 52 weeks before `after` lands 52 weeks after it, never on it
    assert shift_past(_days(["2025-11-20"]), after, "52w")[0] == np.datetime64("2027-11-18")
    with pytest.raises(ValueError):
        shift_past(_days(["2025-12-22"]), after, "monthly")


def test_simulated_drift_holds_at_the_ex_dates():
    """With simulate_paths and this schedule, (I_t + dist_t) / (growth_t I_{t-1}) averages 1
    at every ex-date close, and dist_t = q_t I_{t-1} there and 0 elsewhere."""
    n = 4000
    q = q_schedule("VTI")
    p = simulate_paths(n, CAL, R, q, 0.012, rng("test", "VTI"))
    t = np.flatnonzero(q)
    ratio = (p.I[t] + p.dist[t]) / (p.growth[t, None] * p.I[t - 1])
    z = (ratio.mean(axis=1) - 1.0) / (ratio.std(axis=1, ddof=1) / np.sqrt(n))
    assert np.all(np.abs(z) < 5), z
    assert np.allclose(p.dist[t], q[t, None] * p.I[t - 1], rtol=1e-14, atol=0)
    off = np.setdiff1d(np.arange(N + 1), t)
    assert not p.dist[off].any()
