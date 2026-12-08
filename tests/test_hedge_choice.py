"""T14: hedge specifications (src/hedge_choice.py) and the selection rule of
scripts/07_hedge_selection.py."""
import importlib.util
import math

import numpy as np
import pandas as pd
import pytest

from src import policies as P
from src.config import CFG, ROOT
from src.engine import summarize
from src.hedge_choice import FAMILIES, HedgeSpec, load_chosen_policy, load_chosen_spec
from src.interfaces import AccountResult, GarchParams

PARAMS = GarchParams(omega=2e-6, alpha=0.02, asym=0.15, beta=0.88, nu=7.0, sigma1=0.018,
                     fit_start="", fit_end="", mu_fit=0.0)
GAMMA = float(CFG["contract"]["gamma"])


def load_script():
    spec = importlib.util.spec_from_file_location("hedge_selection", ROOT / "scripts" / "07_hedge_selection.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ALL = [HedgeSpec("unhedged"),
       HedgeSpec("daily_delta", "current"), HedgeSpec("daily_delta", "garch_avg"),
       HedgeSpec("leland", "garch_avg"),
       HedgeSpec("fixed_band", "current", w=0.05),
       HedgeSpec("whalley_wilmott", "garch_avg", k=0.3),
       HedgeSpec("scaled_target", "current", k=0.9, w=0.04)]


# ------------------------------------------------------------------ specifications

@pytest.mark.parametrize("bad", [
    dict(family="fixed_band"),                          # needs w
    dict(family="whalley_wilmott", w=0.1),              # needs k, takes no w
    dict(family="scaled_target", k=1.0),                # needs w too
    dict(family="daily_delta", k=1.0),                  # takes no parameter
    dict(family="unhedged", vol_input="garch_avg"),     # reads no volatility
    dict(family="nonsense"),
    dict(family="daily_delta", vol_input="implied"),
])
def test_spec_rejects_bad_parameters(bad):
    with pytest.raises(ValueError):
        HedgeSpec(**bad)


@pytest.mark.parametrize("spec", ALL, ids=lambda s: s.key)
def test_spec_builds_the_right_policy(spec):
    pol = spec.policy(PARAMS)
    cls = {"unhedged": P.Unhedged, "daily_delta": P.DailyDelta, "leland": P.Leland,
           "fixed_band": P.FixedBand, "whalley_wilmott": P.WhalleyWilmottBand,
           "scaled_target": P.ScaledTarget}[spec.family]
    assert type(pol) is cls
    if spec.family != "unhedged":
        if spec.vol_input == "garch_avg":
            assert isinstance(pol.vol, P.GarchAverageVol) and pol.vol.params == PARAMS
        else:
            assert pol.vol is P.current_vol
    if spec.k is not None:
        assert pol.k == spec.k
    if spec.w is not None:
        assert pol.w == spec.w


def test_garch_average_needs_parameters():
    with pytest.raises(ValueError):
        HedgeSpec("daily_delta", "garch_avg").policy(None)


@pytest.mark.parametrize("spec", ALL, ids=lambda s: s.key)
def test_row_round_trip_and_printable_names(spec):
    back = HedgeSpec.from_row(pd.Series(spec.row()))
    assert back == spec and back.key == spec.key
    # the report reads these as CSV cells
    assert "," not in spec.label and "," not in spec.vol_label


def test_complexity_order():
    order = sorted(ALL, key=lambda s: s.complexity)
    fams = [s.family for s in order]
    assert fams == sorted(fams, key=FAMILIES.index)
    assert HedgeSpec("daily_delta", "current").complexity < HedgeSpec("daily_delta", "garch_avg").complexity
    assert HedgeSpec("leland", "garch_avg").complexity < HedgeSpec("fixed_band", "current", w=0.1).complexity
    assert (HedgeSpec("whalley_wilmott", "garch_avg", k=1.0).complexity
            < HedgeSpec("scaled_target", "current", k=1.0, w=0.0).complexity)


def test_load_chosen_policy(tmp_path, monkeypatch):
    from src import config
    rows = [{"fund": "VTI", **HedgeSpec("fixed_band", "garch_avg", w=0.08).row()},
            {"fund": "GLD", **HedgeSpec("whalley_wilmott", "current", k=0.4).row()}]
    pd.DataFrame(rows).to_csv(tmp_path / "hedge_choice.csv", index=False)
    # the GARCH-average input reads the fund's fit from the same folder
    (tmp_path / "garch_fits.csv").write_bytes((config.PATHS["tables"] / "garch_fits.csv").read_bytes())
    monkeypatch.setitem(config.PATHS, "tables", tmp_path)
    assert load_chosen_spec("GLD", quick=False) == HedgeSpec("whalley_wilmott", "current", k=0.4)
    pol = load_chosen_policy("VTI", quick=False)
    assert isinstance(pol, P.FixedBand) and pol.w == 0.08 and isinstance(pol.vol, P.GarchAverageVol)
    with pytest.raises(KeyError):
        load_chosen_spec("XLK", quick=False)


# ------------------------------------------------------------------ the selection rule

def fake_item(spec, W):
    zeros = np.zeros_like(W)
    res = AccountResult(W=W, C=zeros, C_disc=zeros, payoff=zeros, payoff_disc=zeros, gains_disc=zeros)
    return {"spec": spec, "summary": summarize(res, 3.0, GAMMA), "W": W, "seconds": 0.0}


class FakeScorer:
    def __init__(self, items):
        self.out = {it["spec"].key: it for it in items}


def scorer_with_gap(gap: float, n: int = 20_000):
    """A fixed band and a scaled target on common paths: the scaled target's W is higher by gap
    on average, with its own small noise, so its L is lower by about gap with a small paired SE
    (about 0.0005 here)."""
    g = np.random.default_rng(1)
    base = g.normal(0.0, 2.0, n)
    noise = g.normal(0.0, 0.05, n)
    own = g.normal(0.0, 0.05, n)
    band = HedgeSpec("fixed_band", "current", w=0.05)
    scaled = HedgeSpec("scaled_target", "current", k=0.9, w=0.05)
    items = [fake_item(HedgeSpec("unhedged"), g.normal(0.0, 6.0, n)),
             fake_item(HedgeSpec("daily_delta", "current"), base - 1.0 + noise),
             fake_item(band, base + noise),
             fake_item(scaled, base + own + gap)]
    return FakeScorer(items), band, scaled


def test_simpler_hedge_kept_within_two_paired_se():
    mod = load_script()
    score, band, scaled = scorer_with_gap(gap=0.0002)       # far inside 2 paired SEs
    chosen, best, runner, tab = mod.choose(score, GAMMA)
    assert best == scaled and chosen == band and runner == scaled
    row = tab.set_index("candidate").loc[band.key]
    assert row["within_rule"] and row["dL_vs_lowest"] > 0


def test_lower_L_wins_when_the_gap_is_clear():
    mod = load_script()
    score, band, scaled = scorer_with_gap(gap=0.05)
    chosen, best, runner, tab = mod.choose(score, GAMMA)
    assert chosen == best == scaled
    assert runner == band                                     # best of another family
    assert not tab.set_index("candidate").loc[band.key, "within_rule"]


def test_finalists_cover_each_family_and_input():
    mod = load_script()
    score, band, scaled = scorer_with_gap(gap=0.05)
    chosen, best, runner, tab = mod.choose(score, GAMMA)
    fin = mod.finalists(tab, chosen, runner)
    assert {s.key for s in fin} == set(score.out)
    assert [s.complexity for s in fin] == sorted(s.complexity for s in fin)


def test_grid_end_detection():
    mod = load_script()
    hc = CFG["hedge"]
    assert mod.at_grid_end(HedgeSpec("fixed_band", "current", w=float(max(hc["fixed_band_w"]))))
    assert not mod.at_grid_end(HedgeSpec("fixed_band", "current", w=float(hc["fixed_band_w"][3])))
    assert not mod.at_grid_end(HedgeSpec("scaled_target", "current", k=1.0, w=0.0))   # w = 0: no band
    assert mod.at_grid_end(HedgeSpec("whalley_wilmott", "current", k=float(min(hc["whalley_wilmott_k"]))))
    assert not mod.at_grid_end(HedgeSpec("daily_delta", "current"))


def test_paired_dL_matches_engine_compare():
    from src.engine import compare
    mod = load_script()
    g = np.random.default_rng(3)
    a, b = g.normal(1, 2, 5000), g.normal(1.1, 2.2, 5000)
    z = np.zeros(5000)
    ra = AccountResult(W=a, C=z, C_disc=z, payoff=z, payoff_disc=z, gains_disc=z)
    rb = AccountResult(W=b, C=z, C_disc=z, payoff=z, payoff_disc=z, gains_disc=z)
    d, se = mod.paired_dL(a, b, GAMMA)
    c = compare(ra, rb, GAMMA)
    assert d == pytest.approx(c["dL"], rel=1e-12) and se == pytest.approx(c["se_dL"], rel=1e-12)
    assert math.isfinite(se) and se > 0
