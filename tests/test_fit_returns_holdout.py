"""scripts/03_fit_returns.py: signs of the holdout comparison keys and the printable table."""
import importlib.util
from pathlib import Path

import pandas as pd

from src.config import FUNDS

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fit_returns_03", ROOT / "scripts" / "03_fit_returns.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def fake_hold() -> pd.DataFrame:
    """A holdout table in the script's layout: per model, total_ll falls with the model's index,
    so gjr_t beats every model listed before it; fhs_gjr_t beats gjr_t; shorter windows lose."""
    rows = []
    for f in FUNDS:
        for k, w in enumerate(S.windows_for(f)):
            for j, m in enumerate(S.MODELS):
                ll = 1000.0 + 10 * j - 3 * k
                base = 1000.0 + 10 * S.MODELS.index(S.BASE) - 3 * k
                rows.append({"fund": f, "window": w, "model": m, "total_ll": ll,
                             "diff_vs_gjr_t": ll - base, "t_vs_gjr_t": (ll - base) / 5,
                             "t_vs_full_window": (-3.0 * k / 2 if (m == S.BASE and k > 0)
                                                  else (0.0 if m == S.BASE else float("nan")))})
    return pd.DataFrame(rows)


def test_comparison_signs_follow_the_base_case():
    hold = fake_hold()
    out = {m: (g, t) for m, g, t in S.holdout_comparisons(hold, "XLK", "full")}
    assert list(out) == list(S.ALTERNATIVES) + ["10y", "from2003"]
    for m in ("const_normal", "const_t", "garch_t", "gjr_normal"):
        g, t = out[m]
        assert g > 0 and t > 0          # gjr_t scored higher: positive gain and t
    g, t = out["fhs_gjr_t"]
    assert g < 0 and t < 0              # fhs scored higher than gjr_t
    for w, k in (("10y", 1), ("from2003", 2)):
        g, t = out[w]
        assert g == 3.0 * k and t == 1.5 * k   # full history scored higher; t = -t_vs_full_window
    assert "from2003" not in {m for m, _, _ in S.holdout_comparisons(hold, "VTI", "full")}


def test_gain_matches_diff_column():
    hold = fake_hold()
    for f in FUNDS:
        h = hold[(hold["fund"] == f) & (hold["window"] == "full")].set_index("model")
        for m, g, t in S.holdout_comparisons(hold, f, "full"):
            if m in S.ALTERNATIVES:
                assert g == -h.loc[m, "diff_vs_gjr_t"] and t == -h.loc[m, "t_vs_gjr_t"]


def test_report_table_layout():
    tab = S.holdout_report(fake_hold())
    assert list(tab.columns) == ["Alternative"] + list(FUNDS)
    assert list(tab["Alternative"]) == list(S.ALTERNATIVES.values()) + ["Last 10 years", "XLK from 2003"]
    assert not tab.apply(lambda c: c.astype(str).str.contains(",")).any().any()
    xlk03 = tab.set_index("Alternative").loc["XLK from 2003"]
    assert xlk03["VTI"] == "" and xlk03["GLD"] == "" and xlk03["XLK"] == "6.0 (3.0)"
    assert tab.set_index("Alternative").loc["Symmetric GARCH-t", "VTI"] == "20.0 (4.0)"
