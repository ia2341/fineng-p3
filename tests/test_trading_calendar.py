"""The contract calendar matches the handout, and past calendars come out right."""
import numpy as np
import pytest

from src.config import CFG
from src.trading_calendar import (calendar_from_dates, cash_growth, contract_calendar,
                                  step_days, trading_days)


def test_contract_calendar_matches_handout():
    cal = contract_calendar()
    assert cal.N == 251
    assert cal.dates[0] == np.datetime64("2026-11-19")
    assert cal.dates[-1] == np.datetime64("2027-11-19")
    assert cal.u[0] == 0.0 and cal.u[-1] == 1.0


def test_step_lengths():
    # AGENTS.md, "Trading calendar": 198 steps of 1 day, 1 of 2, 43 of 3 and 9 of 4
    assert step_days(contract_calendar()) == {1: 198, 2: 1, 3: 43, 4: 9}


def test_no_weekends_or_holidays_and_early_closes_kept():
    cal = contract_calendar()
    assert np.all(np.is_busday(cal.dates))
    hol = np.array(CFG["calendar"]["holidays"], dtype="datetime64[D]")
    assert not np.isin(hol, cal.dates).any()
    early = np.array(CFG["calendar"]["early_closes"], dtype="datetime64[D]")
    assert np.isin(early, cal.dates).all()


def test_first_steps_of_contract():
    cal = contract_calendar()
    # Thu 19 Nov -> Fri 20 -> Mon 23 -> Tue 24 -> Wed 25 -> Fri 27 (Thanksgiving Thu 26)
    assert list(np.diff(cal.dates[:6]).astype(int)) == [1, 3, 1, 1, 2]
    assert np.allclose(cal.dt[:6] * 365, [0, 1, 3, 1, 1, 2])


def test_cash_growth_compounds_to_exp_r():
    cal = contract_calendar()
    g = cash_growth(cal)
    assert g[0] == 1.0
    assert np.prod(g) == pytest.approx(np.exp(0.0371), rel=1e-14)
    assert g[2] == pytest.approx(np.exp(0.0371 * 3 / 365), rel=1e-15)


def test_calendar_from_past_dates():
    d = np.array(["2008-09-12", "2008-09-15", "2008-09-16", "2008-09-17"], dtype="datetime64[D]")
    cal = calendar_from_dates(d)
    assert cal.N == 3
    assert np.allclose(cal.u * 365, [0, 3, 4, 5])
    assert np.allclose(cal.dt * 365, [0, 3, 1, 1])


@pytest.mark.parametrize("bad", [
    ["2020-01-03", "2020-01-02"],
    ["2020-01-02", "2020-01-02"],
    ["2020-01-02"],
])
def test_calendar_rejects_bad_dates(bad):
    with pytest.raises(ValueError):
        calendar_from_dates(np.array(bad, dtype="datetime64[D]"))


def test_trading_days_inclusive():
    d = trading_days("2026-12-24", "2026-12-28", ["2026-12-25"])
    assert list(d.astype(str)) == ["2026-12-24", "2026-12-28"]
