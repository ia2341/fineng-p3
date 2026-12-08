"""The holder's exercise rules (T7).

    EuropeanRule()                 exercise only at N, if in the money
    FirstInTheMoneyRule()          exercise at the first close t >= 1 with I_t < K while alive
    LSMCRule.fit(paths, B, K, ...) Longstaff-Schwartz least-squares Monte Carlo, fitted on one
                                   path set and then frozen; rule.end(paths, B, K) applies it
    LatticeRule(solution)          exercise where T2's constant-volatility lattice value equals
                                   the payoff (the exact rule when volatility is constant)
    knockout_time(I, B)            first close t >= 1 with I_t >= B (N + 1 if none)
    option_value(paths, ending, K) mean discounted payoff and its standard error
    load_frozen_rule(fund)         the rule scripts/06_exercise_rule.py fitted and froze (T13)

Every rule implements src.interfaces.ExerciseRule: end(paths, B, K) -> Ending. The contract
(AGENTS.md, handout section 2): the option dies at the first close t >= 1 with I_t >= B; while
alive and in the money it may be exercised at any close t = 1..N; at N it is exercised
automatically if in the money. B > K, so a knock-out and an exercise never share a close.

Information: the decision at close t uses only I_t, sigma_t (the model's volatility for the
next step, known at close t) and whether the option is still alive, all known at close t
(tests/test_exercise.py changes every price after t and checks no decision at t moves).

LSMC (Longstaff and Schwartz, 2001; the numerical DP lecture, frames "Main idea" to "Results:
out-of-sample pricing", and course_kit/lsm/lsm_american_put.py):
- Backward from N - 1 to 1. At close t the sample is the paths alive (never knocked out at
  closes 1..t) and in the money (I_t < K). The response is each path's realized payoff under
  the rule already fitted for later closes, discounted to t with the paths' own cash index
  (calendar-day interest), zero if it is knocked out before paying.
- Least squares on a basis in x = I_t / K (normalized, as in the lecture, to keep the cubic well
  conditioned) and, for basis "x3_sigma", s = sigma_t / sigma_scale:
      "x2"        1, x, x^2                      (Longstaff and Schwartz's 8-path example)
      "x3"        1, x, x^2, x^3                 (the lecture's basis)
      "x3_sigma"  1, x, x^2, x^3, s, s^2, x s
  Volatility columns are dropped at a close where sigma is the same on every path in the sample
  (constant-volatility paths), so the fit never becomes singular.
- Exercise at t where the payoff K - I_t is greater than the fitted continuation value.
  A close with fewer than min_paths sample paths (default 10 per basis function) gets no
  regression, and the holder holds there.
- The coefficients are then frozen. The value of the rule is measured on independent paths
  (option_value), since valuing on the fitting paths is biased (lecture, "Results:
  out-of-sample pricing"). Any feasible rule's value is a lower bound on the optimal value.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.interfaces import Ending, Paths

BASES = {"x2": 3, "x3": 4, "x3_sigma": 7}
SIGMA_COLS = {"x3_sigma": [4, 5, 6]}


# --------------------------------------------------------------------------------------
# shared pieces
# --------------------------------------------------------------------------------------

def knockout_time(I: np.ndarray, B: float) -> np.ndarray:
    """First close t >= 1 with I_t >= B, per path; N + 1 where the barrier is never reached."""
    N = I.shape[0] - 1
    hit = I[1:] >= B
    first = np.argmax(hit, axis=0) + 1
    return np.where(hit.any(axis=0), first, N + 1)


def _forward(paths: Paths, B: float, K: float, decide) -> Ending:
    """Walk the closes forward. decide(t, idx) -> bool array over the paths idx (alive and in
    the money at t, t < N) saying which exercise; it may use only data at close t."""
    I = paths.I
    N, n = paths.N, paths.n
    ko = knockout_time(I, B)
    tau = np.full(n, N, dtype=int)
    knocked = np.zeros(n, dtype=bool)
    exercised = np.zeros(n, dtype=bool)
    alive = np.ones(n, dtype=bool)
    for t in range(1, N + 1):
        hit = alive & (ko == t)
        tau[hit] = t
        knocked[hit] = True
        alive &= ~hit
        itm = alive & (I[t] < K)
        if t == N:
            stop = itm
        else:
            stop = np.zeros(n, dtype=bool)
            idx = np.flatnonzero(itm)
            if idx.size:
                stop[idx] = decide(t, idx)
        tau[stop] = t
        exercised[stop] = True
        alive &= ~stop
    return Ending(tau=tau, knocked_out=knocked, exercised=exercised)


def _cash_index(paths: Paths) -> np.ndarray:
    G = paths.cash_index()
    return np.broadcast_to(G, paths.I.shape)


def option_value(paths: Paths, ending: Ending, K: float) -> tuple[float, float, np.ndarray]:
    """Mean of the payoff discounted to t = 0 with the paths' cash index, its standard error,
    and the per-path discounted payoffs (for paired comparisons on the same paths)."""
    cols = np.arange(paths.n)
    G = _cash_index(paths)
    pay = np.where(ending.exercised, np.maximum(K - paths.I[ending.tau, cols], 0.0), 0.0)
    disc = pay / G[ending.tau, cols]
    return float(disc.mean()), float(disc.std(ddof=1) / np.sqrt(len(disc))), disc


# --------------------------------------------------------------------------------------
# rules
# --------------------------------------------------------------------------------------

class EuropeanRule:
    """Exercise only at N, automatically if in the money; knock-out from t = 1."""
    name = "european"

    def end(self, paths: Paths, B: float, K: float) -> Ending:
        return _forward(paths, B, K, lambda t, idx: np.zeros(idx.size, dtype=bool))


class FirstInTheMoneyRule:
    """Exercise at the first close t >= 1 with I_t < K while alive; knock-out from t = 1.

    A holder who takes any positive payoff at once. The comparison is strict, so every
    exercise pays K - I_t > 0. A path that is never in the money while alive ends at its
    knock-out close or quietly at N. The decision at close t uses only I_t and whether the
    option is still alive. A bracket for the holder rule (the past-contract stress windows of
    scripts/09_book.py); it is not a value-maximizing rule.
    """
    name = "first_itm"

    def end(self, paths: Paths, B: float, K: float) -> Ending:
        return _forward(paths, B, K, lambda t, idx: np.ones(idx.size, dtype=bool))


def design(I: np.ndarray, sigma: np.ndarray | None, K: float, basis: str,
           sigma_scale: float = 1.0) -> np.ndarray:
    """Full design matrix (rows = paths) for a basis; see the module docstring."""
    if basis not in BASES:
        raise ValueError(f"unknown basis {basis!r}; expected one of {list(BASES)}")
    x = I / K
    cols = [np.ones_like(x), x, x * x]
    if basis in ("x3", "x3_sigma"):
        cols.append(x ** 3)
    if basis == "x3_sigma":
        if sigma is None:
            raise ValueError("basis 'x3_sigma' needs paths.sigma (the model's volatility at each close)")
        s = sigma / sigma_scale
        cols += [s, s * s, x * s]
    return np.column_stack(cols)


@dataclass
class LSMCRule:
    """A frozen Longstaff-Schwartz exercise rule for one contract (B, K) and calendar length N.

    coef[t]      coefficients at close t (NaN where no regression was run: hold there)
    cols[t]      which basis columns were used at close t (volatility columns can be dropped)
    n_fit[t]     paths in the regression at close t
    cond[t]      condition number of the design matrix at close t
    """
    basis: str
    K: float
    B: float
    sigma_scale: float
    coef: np.ndarray
    cols: np.ndarray
    n_fit: np.ndarray
    cond: np.ndarray
    in_sample_value: float
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"lsmc_{self.basis}"

    @property
    def N(self) -> int:
        return self.coef.shape[0] - 1

    # -------------------------------------------------------------------------- fitting
    @classmethod
    def fit(cls, paths: Paths, B: float, K: float, basis: str = "x3",
            min_paths: int | None = None, meta: dict | None = None) -> "LSMCRule":
        """Fit by backward induction on `paths` (use a path set kept apart from evaluation)."""
        if basis not in BASES:
            raise ValueError(f"unknown basis {basis!r}; expected one of {list(BASES)}")
        k = BASES[basis]
        min_paths = 10 * k if min_paths is None else int(min_paths)
        I, N, n = paths.I, paths.N, paths.n
        sig = paths.sigma
        if basis == "x3_sigma" and sig is None:
            raise ValueError("basis 'x3_sigma' needs paths.sigma")
        sigma_scale = float(np.median(sig)) if sig is not None else 1.0
        G = _cash_index(paths)
        ko = knockout_time(I, B)

        # payoff of each path discounted to t = 0, under the rule fitted so far (hold to N)
        pv0 = np.where((ko > N) & (I[N] < K), (K - I[N]) / G[N], 0.0)
        coef = np.full((N + 1, k), np.nan)
        used = np.zeros((N + 1, k), dtype=bool)
        n_fit = np.zeros(N + 1, dtype=int)
        cond = np.full(N + 1, np.nan)
        for t in range(N - 1, 0, -1):
            idx = np.flatnonzero((ko > t) & (I[t] < K))
            n_fit[t] = idx.size
            if idx.size < min_paths:
                continue
            X = design(I[t, idx], None if sig is None else sig[t, idx], K, basis, sigma_scale)
            c = np.ones(k, dtype=bool)
            if basis in SIGMA_COLS:
                s = sig[t, idx]
                if np.ptp(s) <= 1e-9 * max(abs(float(s.mean())), 1e-300):
                    c[SIGMA_COLS[basis]] = False
            X = X[:, c]
            y = pv0[idx] * G[t, idx]                   # realized future payoff, discounted to t
            b, *_, sv = np.linalg.lstsq(X, y, rcond=None)
            cond[t] = float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf
            coef[t, c] = b
            used[t] = c
            cont = X @ b
            exer = K - I[t, idx]
            do = exer > cont
            pv0[idx[do]] = exer[do] / G[t, idx[do]]
        meta = dict(meta or {})
        meta.update({"n_paths_fit": int(n), "min_paths": min_paths, "N": int(N)})
        return cls(basis=basis, K=float(K), B=float(B), sigma_scale=sigma_scale, coef=coef,
                   cols=used, n_fit=n_fit, cond=cond, in_sample_value=float(pv0.mean()), meta=meta)

    # -------------------------------------------------------------------------- applying
    def continuation(self, t: int, I: np.ndarray, sigma: np.ndarray | None = None) -> np.ndarray:
        """Fitted continuation value at close t (NaN where no regression was run)."""
        c = self.cols[t]
        if not c.any():
            return np.full(np.shape(I), np.nan)
        if self.basis in SIGMA_COLS and c[SIGMA_COLS[self.basis]].any() and sigma is None:
            raise ValueError(f"{self.name} uses volatility at close {t}; pass sigma")
        if sigma is None and self.basis in SIGMA_COLS:
            sigma = np.zeros_like(np.asarray(I, float))   # columns unused at this close
        X = design(np.asarray(I, float), None if sigma is None else np.asarray(sigma, float),
                   self.K, self.basis, self.sigma_scale)
        return X[:, c] @ self.coef[t, c]

    def end(self, paths: Paths, B: float, K: float) -> Ending:
        if not (np.isclose(B, self.B) and np.isclose(K, self.K)):
            raise ValueError(f"rule fitted for B = {self.B}, K = {self.K}; got B = {B}, K = {K}")
        if paths.N != self.N:
            raise ValueError(f"rule fitted for N = {self.N}; paths have N = {paths.N}")
        I, sig = paths.I, paths.sigma

        def decide(t, idx):
            if not self.cols[t].any():
                return np.zeros(idx.size, dtype=bool)
            cont = self.continuation(t, I[t, idx], None if sig is None else sig[t, idx])
            return (K - I[t, idx]) > cont

        return _forward(paths, B, K, decide)

    def boundary(self, t: int, sigma: float | None = None, n_grid: int = 2001) -> float:
        """Exercise boundary at close t: the highest I below K where the rule exercises
        (NaN if it never exercises at t). A grid search, for figures and comparisons."""
        I = np.linspace(0.2 * self.K, self.K, n_grid)[:-1]
        if not self.cols[t].any():
            return float("nan")
        s = None if sigma is None else np.full_like(I, sigma)
        ex = (self.K - I) > self.continuation(t, I, s)
        return float(I[ex].max()) if ex.any() else float("nan")

    # -------------------------------------------------------------------------- storage
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        head = {"basis": self.basis, "K": self.K, "B": self.B, "sigma_scale": self.sigma_scale,
                "in_sample_value": self.in_sample_value, "meta": self.meta}
        np.savez_compressed(path, coef=self.coef, cols=self.cols, n_fit=self.n_fit, cond=self.cond,
                            head=np.array(json.dumps(head, default=str)))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LSMCRule":
        with np.load(Path(path), allow_pickle=False) as z:
            head = json.loads(str(z["head"]))
            return cls(basis=head["basis"], K=head["K"], B=head["B"], sigma_scale=head["sigma_scale"],
                       coef=z["coef"], cols=z["cols"], n_fit=z["n_fit"], cond=z["cond"],
                       in_sample_value=head["in_sample_value"], meta=head["meta"])


class LatticeRule:
    """Exercise where T2's lattice says the option is worth only its payoff.

    solution: a src.lattice.LatticeSolution for the American knock-out put (constant
    volatility, the same calendar, rate and distribution schedule as the paths). On
    constant-volatility paths this is the optimal rule up to the lattice's grid error;
    on GARCH paths it ignores the volatility state and is a sensitivity only.
    """

    def __init__(self, solution, tol: float = 1e-12):
        if not getattr(solution, "american", False):
            raise ValueError("LatticeRule needs an American lattice solution")
        self.solution = solution
        self.tol = tol
        self.name = f"lattice_sigma{solution.sigma:.4f}"

    def end(self, paths: Paths, B: float, K: float) -> Ending:
        sol = self.solution
        if not (np.isclose(B, sol.B) and np.isclose(K, sol.K)):
            raise ValueError(f"lattice solved for B = {sol.B}, K = {sol.K}; got B = {B}, K = {K}")
        if paths.N != sol.N:
            raise ValueError(f"lattice has N = {sol.N}; paths have N = {paths.N}")
        I = paths.I

        def decide(t, idx):
            x = I[t, idx]
            return sol.value(t, x) <= (K - x) + self.tol

        return _forward(paths, B, K, decide)


# --------------------------------------------------------------------------------------
# the frozen rule (T13)
# --------------------------------------------------------------------------------------

def frozen_rule_path(fund_name: str, quick: bool | None = None) -> Path:
    """outputs/cache/06_exercise_rule_<fund>[_quick].npz, written by scripts/06_exercise_rule.py."""
    from src.config import PATHS, quick_mode
    q = quick_mode() if quick is None else quick
    return PATHS["cache"] / f"06_exercise_rule_{fund_name}{'_quick' if q else ''}.npz"


def load_frozen_rule(fund_name: str, quick: bool | None = None) -> LSMCRule:
    """The fund's frozen exercise rule, as scripts/06_exercise_rule.py saved it.

    Every later script ends the forward contracts with this rule (rule.end(paths, B, K)), so
    the hedged and the unhedged book face the same holder. It refuses a file fitted for
    another fund or for other contract terms than config.toml's.
    """
    from src.config import fund
    path = frozen_rule_path(fund_name, quick)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/06_exercise_rule.py first")
    rule = LSMCRule.load(path)
    terms = fund(fund_name)
    if rule.meta.get("fund") != fund_name:
        raise ValueError(f"{path} holds a rule for {rule.meta.get('fund')!r}, not {fund_name!r}")
    if not (np.isclose(rule.B, terms["B"]) and np.isclose(rule.K, terms["K"])
            and rule.N == int(terms["N"])):
        raise ValueError(f"{path}: rule fitted for B = {rule.B}, K = {rule.K}, N = {rule.N}; "
                         f"config.toml has B = {terms['B']}, K = {terms['K']}, N = {terms['N']}")
    return rule
