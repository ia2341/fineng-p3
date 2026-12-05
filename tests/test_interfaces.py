"""The shared structures in src/interfaces.py accept valid input and reject the usual mistakes."""
import numpy as np
import pytest

from src.interfaces import ContractCalendar, Ending, Paths


def _paths(N=4, n=3, **kw):
    I = np.full((N + 1, n), 100.0)
    I[1:] *= 1.01
    args = dict(I=I, dist=np.zeros_like(I), growth=np.r_[1.0, np.full(N, 1.0001)])
    args.update(kw)
    return Paths(**args)


def test_valid_paths_and_cash_index():
    p = _paths()
    assert (p.N, p.n) == (4, 3)
    G = p.cash_index()
    assert G.shape == (5, 1)
    assert G[0, 0] == 1.0 and np.isclose(G[-1, 0], 1.0001 ** 4)


def test_per_path_growth_allowed():
    g = np.ones((5, 3))
    g[1:] = 1.0002
    assert _paths(growth=g).cash_index().shape == (5, 3)


@pytest.mark.parametrize("bad", [
    dict(I=np.full((3, 5), 99.0)),                                  # I[0] != 100
    dict(dist=np.ones((5, 3))),                                     # dist[0] != 0
    dict(growth=np.r_[1.1, np.ones(4)]),                            # growth[0] != 1
    dict(growth=np.ones(4)),                                        # wrong length
    dict(sigma=np.ones((4, 3))),                                    # wrong shape
    dict(I=np.full((5, 3), 100.0) * np.r_[1, 1, -1, 1, 1][:, None]),  # negative level
])
def test_invalid_paths_rejected(bad):
    with pytest.raises(ValueError):
        _paths(**bad)


def test_calendar_dt_and_N():
    dates = np.array(["2026-11-19", "2026-11-20", "2026-11-23"], dtype="datetime64[D]")
    u = (dates - dates[0]).astype(int) / 365
    cal = ContractCalendar(dates, u)
    assert cal.N == 2
    assert np.allclose(cal.dt * 365, [0, 1, 3])
    with pytest.raises(ValueError):
        _paths(N=4, cal=cal)


def test_ending_rules():
    e = Ending(tau=np.array([1, 3]), knocked_out=np.array([True, False]),
               exercised=np.array([False, True]))
    assert list(e.alive(2)) == [False, True]
    with pytest.raises(ValueError):
        Ending(np.array([2]), np.array([True]), np.array([True]))
    with pytest.raises(ValueError):
        Ending(np.array([0]), np.array([False]), np.array([False]))
