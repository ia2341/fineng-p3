"""config.toml against the handout (hedging_brief.pdf, sections 2 to 4)."""
import datetime as dt

import numpy as np
import pytest

from src.config import CFG, CONTRACT, CUTOFF, FUNDS, fund, rng

HANDOUT = {
    "VTI": {"S0": 352.41, "B": 112.0, "P": 3.20},
    "GLD": {"S0": 335.18, "B": 114.0, "P": 3.04},
    "XLK": {"S0": 160.69, "B": 118.0, "P": 6.43},
}


def test_contract_constants():
    assert CONTRACT["K"] == 85.0
    assert CONTRACT["r"] == 0.0371
    assert CONTRACT["c"] == 0.005
    assert CONTRACT["gamma"] == 0.2
    assert CONTRACT["N"] == 251
    assert CONTRACT["I0"] == 100.0
    assert CONTRACT["trade_date"] == dt.date(2026, 11, 19)
    assert CONTRACT["final_date"] == dt.date(2027, 11, 19)
    assert CUTOFF == CONTRACT["trade_date"]


@pytest.mark.parametrize("name", list(HANDOUT))
def test_fund_terms(name):
    f = fund(name)
    for k, v in HANDOUT[name].items():
        assert f[k] == v, (name, k)
    assert f["B"] > f["K"], "a knock-out and an in-the-money exercise must never share a close"


def test_book_premium_is_sum_of_premiums():
    assert FUNDS == ("VTI", "GLD", "XLK")
    assert CFG["book"]["premium"] == pytest.approx(sum(HANDOUT[f]["P"] for f in FUNDS), abs=1e-12)
    assert CFG["book"]["premium"] == 12.67


def test_calendar_gives_N_and_uN():
    hol = CFG["calendar"]["holidays"]
    start = CONTRACT["trade_date"] + dt.timedelta(days=1)
    end_excl = CONTRACT["final_date"] + dt.timedelta(days=1)
    n = np.busday_count(start, end_excl, holidays=hol)
    assert n == CONTRACT["N"] == 251
    days = (CONTRACT["final_date"] - CONTRACT["trade_date"]).days
    assert days / CONTRACT["day_count"] == 1.0  # u_N = 1
    for d in hol + CFG["calendar"]["early_closes"]:
        assert start <= d <= CONTRACT["final_date"] and d.weekday() < 5
    assert not set(hol) & set(CFG["calendar"]["early_closes"])


def test_seeds_distinct_and_rng_reproducible():
    seeds = list(CFG["seeds"].values())
    assert len(seeds) == len(set(seeds))
    a = rng("test", "VTI").standard_normal(5)
    b = rng("test", "VTI").standard_normal(5)
    c = rng("test", "GLD").standard_normal(5)
    d = rng("train", "VTI").standard_normal(5)
    e = rng("test").standard_normal(5)
    assert np.array_equal(a, b)
    for other in (c, d, e):
        assert not np.allclose(a, other)
