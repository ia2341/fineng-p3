"""Hedge specifications, and the hedge chosen per fund by scripts/07_hedge_selection.py (T14).

    HedgeSpec(family, vol_input, k, w)   one candidate: a T6 policy family, the volatility at
                                         which it reads the lattice delta, and its parameters
    spec.policy(garch_params)            the src.policies object for that candidate
    load_chosen_spec(fund)               the spec 07 chose, from outputs/tables/hedge_choice.csv
    load_chosen_policy(fund)             the chosen policy, ready for positions(paths, ending, target)

Families (src/policies.py, T6): "unhedged", "daily_delta", "leland", "fixed_band" (w),
"whalley_wilmott" (k), "scaled_target" (k, w). Volatility inputs: "current" (the path's sigma_t)
and "garch_avg" (src.policies.GarchAverageVol, the GJR-GARCH-t forecast average over the
remaining life). Later scripts (T15, T16, T17) build the chosen hedge from here, so every task
hedges with the same policy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from src import policies as P
from src.interfaces import GarchParams

FAMILIES = ("unhedged", "daily_delta", "leland", "fixed_band", "whalley_wilmott", "scaled_target")
VOL_INPUTS = ("current", "garch_avg")
N_TUNED = {"unhedged": 0, "daily_delta": 0, "leland": 0, "fixed_band": 1, "whalley_wilmott": 1,
           "scaled_target": 2}
LABELS = {"unhedged": "Unhedged", "daily_delta": "Daily delta", "leland": "Leland delta",
          "fixed_band": "Fixed band", "whalley_wilmott": "Whalley-Wilmott band",
          "scaled_target": "Scaled delta in a band"}


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


@dataclass(frozen=True)
class HedgeSpec:
    family: str
    vol_input: str = "current"
    k: float | None = None
    w: float | None = None

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}; expected one of {FAMILIES}")
        if self.vol_input not in VOL_INPUTS:
            raise ValueError(f"unknown vol_input {self.vol_input!r}; expected one of {VOL_INPUTS}")
        need_k = self.family in ("whalley_wilmott", "scaled_target")
        need_w = self.family in ("fixed_band", "scaled_target")
        if need_k == _nan(self.k) or need_w == _nan(self.w):
            raise ValueError(f"{self.family} takes k: {need_k}, w: {need_w}; got k={self.k}, w={self.w}")
        if self.family == "unhedged" and self.vol_input != "current":
            raise ValueError("unhedged reads no volatility; use vol_input='current'")

    @property
    def key(self) -> str:
        parts = [self.family]
        if not _nan(self.k):
            parts.append(f"k={self.k:g}")
        if not _nan(self.w):
            parts.append(f"w={self.w:g}")
        if self.family != "unhedged":
            parts.append(f"vol={self.vol_input}")
        return " ".join(parts)

    @property
    def label(self) -> str:
        """Printable name for report tables (no commas: the report reads them as CSV cells)."""
        bits = []
        if not _nan(self.k):
            bits.append(f"k = {self.k:g}")
        if not _nan(self.w):
            bits.append(f"w = {self.w:g}")
        return LABELS[self.family] + (f" ({'; '.join(bits)})" if bits else "")

    @property
    def vol_label(self) -> str:
        if self.family == "unhedged":
            return "none"
        return "current sigma" if self.vol_input == "current" else "GARCH average to expiry"

    @property
    def complexity(self) -> tuple[int, int, int]:
        """Sort key, simplest first: tuned parameters, family order, volatility input."""
        return (N_TUNED[self.family], FAMILIES.index(self.family), VOL_INPUTS.index(self.vol_input))

    def policy(self, garch_params: GarchParams | None = None):
        if self.vol_input == "garch_avg":
            if garch_params is None:
                raise ValueError("vol_input 'garch_avg' needs the fund's GarchParams")
            vol = P.GarchAverageVol(garch_params)
        else:
            vol = P.current_vol
        if self.family == "unhedged":
            return P.Unhedged()
        if self.family == "daily_delta":
            return P.DailyDelta(vol=vol)
        if self.family == "leland":
            return P.Leland(vol=vol)
        if self.family == "fixed_band":
            return P.FixedBand(float(self.w), vol=vol)
        if self.family == "whalley_wilmott":
            return P.WhalleyWilmottBand(float(self.k), vol=vol)
        return P.ScaledTarget(float(self.k), float(self.w), vol=vol)

    def row(self) -> dict:
        return {"family": self.family, "vol_input": self.vol_input,
                "k": float("nan") if _nan(self.k) else float(self.k),
                "w": float("nan") if _nan(self.w) else float(self.w)}

    @classmethod
    def from_row(cls, r) -> "HedgeSpec":
        k = None if _nan(float(r["k"])) else float(r["k"])
        w = None if _nan(float(r["w"])) else float(r["w"])
        return cls(family=str(r["family"]), vol_input=str(r["vol_input"]), k=k, w=w)


def choice_path(quick: bool | None = None):
    from src.config import PATHS, quick_mode
    q = quick_mode() if quick is None else quick
    return PATHS["tables"] / f"hedge_choice{'_quick' if q else ''}.csv"


def load_chosen_spec(fund_name: str, quick: bool | None = None) -> HedgeSpec:
    """The hedge scripts/07_hedge_selection.py chose for a fund."""
    path = choice_path(quick)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/07_hedge_selection.py first")
    tab = pd.read_csv(path)
    row = tab[tab["fund"] == fund_name]
    if len(row) != 1:
        raise KeyError(f"{path} has {len(row)} rows for {fund_name!r}")
    return HedgeSpec.from_row(row.iloc[0])


def load_chosen_policy(fund_name: str, quick: bool | None = None):
    """The chosen hedge as a src.policies object (GarchAverageVol reads the fund's fit)."""
    from src.models import load_garch_params
    spec = load_chosen_spec(fund_name, quick)
    return spec.policy(load_garch_params(fund_name) if spec.vol_input == "garch_avg" else None)
