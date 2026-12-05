"""Raw files are untouched and the information cutoff holds at load time."""
import datetime as dt

import pandas as pd
import pytest

from src.config import CUTOFF, fund
from src.data_io import RawDataError, load_raw_csv, raw_names, verify_raw


@pytest.mark.parametrize("name", raw_names())
def test_raw_hash_matches_config(name):
    verify_raw(name)


@pytest.mark.parametrize("name", raw_names())
def test_cutoff_applied(name):
    df = load_raw_csv(name)
    assert df["date"].max() <= pd.Timestamp(CUTOFF)
    assert df["date"].is_monotonic_increasing


def test_cutoff_cannot_move_later():
    with pytest.raises(RawDataError):
        load_raw_csv("VTI_prices", cutoff=CUTOFF + dt.timedelta(days=1))


def test_earlier_cutoff_for_past_contracts():
    df = load_raw_csv("VTI_prices", cutoff=dt.date(2015, 6, 30))
    assert df["date"].max() <= pd.Timestamp("2015-06-30")


@pytest.mark.parametrize("name", ["VTI", "GLD", "XLK"])
def test_close_on_trade_date_matches_handout_S0(name):
    df = load_raw_csv(f"{name}_prices")
    last = df.iloc[-1]
    assert last["date"] == pd.Timestamp(CUTOFF), "last row used must be the trade date"
    assert round(float(last["Close"]), 2) == fund(name)["S0"]
