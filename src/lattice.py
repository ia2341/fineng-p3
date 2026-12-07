"""Value, delta and gamma of the knock-out put on a grid in log I, at constant volatility (T2).

Contract (AGENTS.md, handout): strike K, knock-out at the first close t >= 1 with I_t >= B,
exercise allowed at closes t = 1..N (American) or only at N (European), automatic at N if in
the money. Interest accrues by calendar time u_t.

Dynamics between closes. The step from close t-1 to close t carries one trading day of
variance, sigma^2, whatever the number of calendar days (sigma is per trading day, as in
src/interfaces.py), and the drift uses calendar time, dt_t = u_t - u_{t-1}:

    I_t = I_{t-1} * (exp(r dt_t) - q_t) * exp(-sigma^2/2 + sigma Z_t),   dist_t = q_t I_{t-1}

so E_{t-1}[I_t + dist_t] = exp(r dt_t) I_{t-1} exactly: the no-risk-premia drift with a
proportional distribution that lowers the price-based level on its ex-date.

Method: backward induction over closes with the exact Gaussian transition in x = log I
(the "QUAD" method of Andricopoulos, Widdicks, Duck and Newton, 2003). The value at close t
is represented as a piecewise-linear function of x on a uniform grid whose top node is
log B, so the knock-out discontinuity sits exactly on a node. Each step integrates that
function against the normal density in closed form (hat-function weights from the Gaussian
partial expectation), so there is no time-stepping error, weekends need no sub-steps, and
barrier and exercise are applied only at closes. Below the grid the value is the deep
in-the-money limit (best deterministic exercise date for a payoff linear in I), integrated
in closed form too. Alternatives considered:
Crank-Nicolson in log I with sub-steps (needs Rannacher smoothing after each barrier and
exercise date and adds time-stepping error) and a trinomial tree (the barrier would fall
between nodes unless the tree is re-centred, and convergence is slow and oscillating).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from src.interfaces import ContractCalendar

_SQ2PI = np.sqrt(2.0 * np.pi)


def _pdf(d: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * d * d) / _SQ2PI


# ------------------------------------------------------------------------------------------
# Calendar
# ------------------------------------------------------------------------------------------

def _as_u(cal: ContractCalendar | np.ndarray) -> np.ndarray:
    u = np.asarray(cal.u if isinstance(cal, ContractCalendar) else cal, dtype=float)
    if u.ndim != 1 or u[0] != 0.0 or np.any(np.diff(u) <= 0):
        raise ValueError("u must be (N+1,), start at 0 and increase")
    return u


# ------------------------------------------------------------------------------------------
# Closed-form pieces
# ------------------------------------------------------------------------------------------

def bs_put_forward(F: float, K: float, total_sd: float, disc: float) -> float:
    """Black-Scholes put from the forward: disc * (K N(-d2) - F N(-d1)), total_sd = sigma*sqrt(T)."""
    d1 = (np.log(F / K) + 0.5 * total_sd ** 2) / total_sd
    d2 = d1 - total_sd
    return float(disc * (K * ndtr(-d2) - F * ndtr(-d1)))


def forward_factor(u: np.ndarray, r: float, q_sched: np.ndarray | None) -> np.ndarray:
    """g_t = exp(r dt_t) - q_t, the expected price growth over the step into close t (g_0 = 1)."""
    dt = np.diff(u, prepend=u[0])
    q = np.zeros_like(u) if q_sched is None else np.asarray(q_sched, dtype=float)
    if q.shape != u.shape:
        raise ValueError(f"q_sched must have shape {u.shape}; got {q.shape}")
    if q[0] != 0.0 or np.any(q < 0.0) or not np.all(np.isfinite(q)):
        raise ValueError("q_sched must be finite and >= 0, with q_sched[0] = 0 (no dist at t = 0)")
    g = np.exp(r * dt) - q
    g[0] = 1.0
    if np.any(g <= 0):
        raise ValueError("exp(r dt) - q must be positive at every close")
    return g


def _call_pe(a, m, s):
    """E[(Y - a)^+] for Y ~ N(m, s^2)."""
    d = (m - a) / s
    return (m - a) * ndtr(d) + s * _pdf(d)


def _put_pe(a, m, s):
    """E[(a - Y)^+] for Y ~ N(m, s^2)."""
    d = (a - m) / s
    return (a - m) * ndtr(d) + s * _pdf(d)


# ------------------------------------------------------------------------------------------
# Solver
# ------------------------------------------------------------------------------------------

def tail_lines(u: np.ndarray, r: float, K: float, g: np.ndarray,
               american: bool) -> tuple[np.ndarray, np.ndarray]:
    """Deep in-the-money limit of the value as lines A[t, s] - D[t, s] * I.

    Far below the strike the put finishes in the money with probability one, so its payoff
    K - I is linear and the only choice left is the exercise date s. The value at close t is
    max over allowed s of K exp(-r (u_s - u_t)) - I prod_{k=t+1..s} g_k exp(-r (u_s - u_t)).
    Allowed s: s = N (European); s >= max(t, 1) (American). Not-allowed entries hold
    A = -inf. Before an ex-date this limit is not "exercise now": the holder waits for the
    level to drop by the distribution.
    """
    N = len(u) - 1
    L = np.concatenate([[0.0], np.cumsum(np.log(g[1:]))])
    du = u[None, :] - u[:, None]                       # u_s - u_t
    A = K * np.exp(-r * du)
    D = np.exp(L[None, :] - L[:, None] - r * du)
    t_idx, s_idx = np.indices((N + 1, N + 1))
    ok = (s_idx == N) if not american else (s_idx >= np.maximum(t_idx, 1))
    A = np.where(ok, A, -np.inf)
    D = np.where(ok, D, 0.0)
    return A, D


def _tail_eval(A: np.ndarray, D: np.ndarray, t: int, I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Value and delta of the deep in-the-money limit at close t for levels I (1-D)."""
    if I.size == 0:
        return I.copy(), I.copy()
    vals = A[t][None, :] - D[t][None, :] * I[:, None]
    k = np.argmax(vals, axis=1)
    return vals[np.arange(I.size), k], -D[t][k]


@dataclass
class LatticeSolution:
    """Value of the option at every close on the native grid x = log I.

    V[t, j] is the value at close t of an option still alive at x[j]. The top node x[J] is
    log B, where V holds the left limit (the option is dead at I >= B for t >= 1).
    Below x[0] the value is the deep in-the-money limit in tail_lines.
    """
    x: np.ndarray
    V: np.ndarray
    sigma: float
    K: float
    B: float
    r: float
    u: np.ndarray
    american: bool
    lines_A: np.ndarray
    lines_D: np.ndarray
    barrier_on_grid: bool

    @property
    def N(self) -> int:
        return self.V.shape[0] - 1

    def grid_derivs(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """dV/dI and d2V/dI2 at close t on the native nodes (central differences in log I)."""
        I = np.exp(self.x)
        Vx = np.gradient(self.V[t], self.x)
        Vxx = np.gradient(Vx, self.x)
        return Vx / I, (Vxx - Vx) / I ** 2

    def _eval(self, t: int, I, kind: str) -> np.ndarray:
        I = np.asarray(I, dtype=float)
        shape = I.shape
        I = I.ravel()
        xi = np.log(I)
        if kind == "value":
            on_grid = self.V[t]
        else:
            d, gm = self.grid_derivs(t)
            on_grid = d if kind == "delta" else gm
        out = np.interp(xi, self.x, on_grid)
        if kind == "value" and self.american and t >= 1:
            # the value is at least the exercise value between nodes too
            out = np.maximum(out, self.K - I)
        lo = xi < self.x[0]
        tv, td = _tail_eval(self.lines_A, self.lines_D, t, I[lo])
        out[lo] = {"value": tv, "delta": td, "gamma": 0.0 * tv}[kind]
        dead = (I >= self.B) if self.barrier_on_grid else (xi > self.x[-1])
        out[dead] = 0.0
        return out.reshape(shape)

    def value(self, t: int, I) -> np.ndarray:
        return self._eval(t, I, "value")

    def delta(self, t: int, I) -> np.ndarray:
        return self._eval(t, I, "delta")

    def gamma(self, t: int, I) -> np.ndarray:
        return self._eval(t, I, "gamma")


def solve_lattice(sigma: float, K: float, B: float, r: float,
                  cal: ContractCalendar | np.ndarray, q_sched: np.ndarray | None = None,
                  american: bool = True, nodes_per_sd: int = 8, width_sd: float = 8.0,
                  I0: float = 100.0, variance_correction: bool = True) -> LatticeSolution:
    """Backward induction for the knock-out put (B = np.inf for no barrier).

    sigma          daily volatility (one trading day of variance per close-to-close step)
    q_sched        (N+1,) proportional distribution at each close, dist_t = q_t I_{t-1}
    nodes_per_sd   grid spacing h = sigma / nodes_per_sd in log I
    width_sd       the grid reaches width_sd total standard deviations (sigma sqrt(N)) below
                   log K, and, with no barrier, above max(log I0, log K)
    variance_correction  use sigma^2 - h^2/6 in the transition weights (see below)
    """
    u = _as_u(cal)
    N = len(u) - 1
    s = float(sigma)
    if s <= 0:
        raise ValueError("sigma must be positive")
    g = forward_factor(u, r, q_sched)
    dt = np.diff(u, prepend=u[0])
    disc = np.exp(-r * dt)
    m = np.log(g) - 0.5 * s * s               # mean log step into close t (m[0] unused)

    h = s / nodes_per_sd
    # Linear interpolation between nodes acts like extra variance h^2/6 per step on a smooth
    # value function (its mean error over a cell is f'' h^2 / 12), so the Gaussian used for
    # the weights carries sigma^2 - h^2/6. This removes the O(h^2) bias; the mean is unchanged.
    se = np.sqrt(s * s - h * h / 6.0) if variance_correction else s
    tot = s * np.sqrt(N)
    barrier_on_grid = bool(np.isfinite(B))
    x_top = np.log(B) if barrier_on_grid else max(np.log(I0), np.log(K)) + width_sd * tot
    x_bot = np.log(K) - width_sd * tot
    J = int(np.ceil((x_top - x_bot) / h))
    x = x_top - h * np.arange(J, -1, -1)      # x[J] = x_top exactly
    I = np.exp(x)

    # Below the grid: the deep in-the-money line that is optimal at the bottom node, used in
    # closed form in each step (its weight is below 1e-15 for nodes of interest).
    lines_A, lines_D = tail_lines(u, r, K, g, american)
    ksel = np.argmax(lines_A - lines_D * I[0], axis=1)
    tail_A = lines_A[np.arange(N + 1), ksel]
    tail_D = lines_D[np.arange(N + 1), ksel]

    payoff = np.maximum(K - I, 0.0)
    V = np.empty((N + 1, J + 1))
    V[N] = payoff
    idx = np.arange(J + 1)
    for t in range(N, 0, -1):
        mt = m[t]
        f = V[t]
        # interior nodes 1..J-1: full hat functions, translation invariant, as a convolution
        kb = int(np.ceil((width_sd * s + abs(mt)) / h)) + 2
        k = np.arange(-kb, kb + 1)
        a = k * h
        w = (_call_pe(a - h, mt, se) - 2.0 * _call_pe(a, mt, se) + _call_pe(a + h, mt, se)) / h
        f_int = f.copy()
        f_int[0] = 0.0
        f_int[J] = 0.0
        cont = np.convolve(f_int, w[::-1], mode="full")[kb:kb + J + 1]
        # top node J: left half-hat (the function is 0 at and above x[J] = log B)
        aJ = (J - idx) * h
        wJ = (_call_pe(aJ - h, mt, se) - _call_pe(aJ, mt, se)) / h - ndtr((mt - aJ) / se)
        # bottom node 0: right half-hat, then the tail below x[0]
        a0 = (0 - idx) * h
        w0 = (_put_pe(a0 + h, mt, se) - _put_pe(a0, mt, se)) / h - ndtr((a0 - mt) / se)
        z0 = (a0 - mt) / se
        tail = (tail_A[t] * ndtr(z0)
                - tail_D[t] * np.exp(x + mt + 0.5 * se * se) * ndtr(z0 - se))
        cont = disc[t] * (cont + wJ * f[J] + w0 * f[0] + tail)
        tprev = t - 1
        if american and tprev >= 1:
            V[tprev] = np.maximum(cont, payoff)
        else:
            V[tprev] = cont
    return LatticeSolution(x=x, V=V, sigma=s, K=K, B=B, r=r, u=u, american=american,
                           lines_A=lines_A, lines_D=lines_D, barrier_on_grid=barrier_on_grid)


def lattice_value(sigma: float, K: float, B: float, r: float, cal, q_sched=None,
                  american: bool = True, I0: float = 100.0, **kw) -> float:
    """Value at t = 0 for a start level I0 (100 by convention)."""
    sol = solve_lattice(sigma, K, B, r, cal, q_sched, american=american, I0=I0, **kw)
    return float(sol.value(0, I0))


# ------------------------------------------------------------------------------------------
# Hedge target: delta and gamma table over (t, I, sigma)
# ------------------------------------------------------------------------------------------

@dataclass
class LatticeTarget:
    """Implements src.interfaces.HedgeTarget from a table over closes, log I and sigma.

    V, D, G have shape (N+1, n_sigma, n_I): value, dV/dI and d2V/dI2 at close t on the
    uniform log-I grid logI, whose top point is log B and holds the left limit. Lookups
    interpolate linearly in t, log I and sigma; sigma is clamped to the grid ends and
    sigma=None uses base_sigma. I >= B gives 0 (knocked out). I below the grid uses the
    deep in-the-money limit (tail_lines): its delta, and gamma 0.
    """
    logI: np.ndarray
    sigmas: np.ndarray
    V: np.ndarray
    D: np.ndarray
    G: np.ndarray
    lines_A: np.ndarray
    lines_D: np.ndarray
    K: float
    B: float
    r: float
    base_sigma: float
    american: bool = True
    meta: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return self.V.shape[0] - 1

    # -- grid ends (additive helpers, T2 follow-up) ----------------------------------------
    @property
    def sigma_range(self) -> tuple[float, float]:
        """(lowest, highest) daily volatility in the table; lookups outside are clamped."""
        return float(self.sigmas[0]), float(self.sigmas[-1])

    def clamped(self, sigma) -> np.ndarray:
        """True where a lookup at this daily volatility would be clamped to a grid end.

        sigma=None (the lookup then uses base_sigma) gives False. NaN gives False too: a
        lookup at NaN returns NaN, not a value at a grid end.
        """
        if sigma is None:
            return np.zeros((), dtype=bool)
        s = np.asarray(sigma, dtype=float)
        lo, hi = self.sigma_range
        return (s < lo) | (s > hi)

    def clamp_share(self, sigma) -> float:
        """Share of the volatilities in sigma (any shape) that a lookup would clamp."""
        c = self.clamped(sigma)
        return float(c.mean()) if c.size else 0.0

    # -- HedgeTarget protocol ------------------------------------------------------------
    def opt_delta(self, t, I, sigma=None) -> np.ndarray:
        """dV/dI of the long put at close t (<= 0)."""
        return np.minimum(self._lookup(self.D, t, I, sigma, "delta"), 0.0)

    def opt_gamma(self, t, I, sigma=None) -> np.ndarray:
        """d2V/dI2 of the long put at close t."""
        return self._lookup(self.G, t, I, sigma, "gamma")

    def value(self, t, I, sigma=None) -> np.ndarray:
        return self._lookup(self.V, t, I, sigma, "value")

    # -- interpolation -------------------------------------------------------------------
    def _lookup(self, arr, t, I, sigma, kind: str) -> np.ndarray:
        I = np.asarray(I, dtype=float)
        sig = np.full(I.shape, self.base_sigma) if sigma is None else np.asarray(sigma, float)
        I, sig = np.broadcast_arrays(I, sig)
        shape = I.shape
        I, sig = I.ravel(), sig.ravel()
        tf = float(np.clip(t, 0, self.N))
        t0 = int(np.floor(tf))
        t1 = min(t0 + 1, self.N)
        wt = tf - t0

        xi = np.log(I)
        x0, dx = self.logI[0], self.logI[1] - self.logI[0]
        n_I = len(self.logI)
        p = np.clip((xi - x0) / dx, 0.0, n_I - 1.0)
        i0 = np.minimum(np.floor(p).astype(int), n_I - 2)
        wi = p - i0

        sg = self.sigmas
        sc = np.clip(sig, sg[0], sg[-1])
        if len(sg) == 1:
            s0 = s1 = np.zeros(sc.shape, dtype=int)
            ws = np.zeros(sc.shape)
        else:
            s0 = np.clip(np.searchsorted(sg, sc, side="right") - 1, 0, len(sg) - 2)
            ws = (sc - sg[s0]) / (sg[s0 + 1] - sg[s0])
            s1 = s0 + 1

        def bil(tt):
            a = arr[tt]
            return ((1 - ws) * ((1 - wi) * a[s0, i0] + wi * a[s0, i0 + 1])
                    + ws * ((1 - wi) * a[s1, i0] + wi * a[s1, i0 + 1]))

        out = bil(t0) if wt == 0.0 else (1 - wt) * bil(t0) + wt * bil(t1)
        lo = xi < x0
        if np.any(lo):
            v0, d0 = _tail_eval(self.lines_A, self.lines_D, t0, I[lo])
            v1, d1 = _tail_eval(self.lines_A, self.lines_D, t1, I[lo])
            tv = {"value": (v0, v1), "delta": (d0, d1), "gamma": (0 * v0, 0 * v1)}[kind]
            out[lo] = (1 - wt) * tv[0] + wt * tv[1]
        out[I >= self.B] = 0.0
        return out.reshape(shape)

    # -- persistence ---------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        # the tables are stored as float32 (about 1e-7 relative), the grids in float64
        np.savez(path, logI=self.logI, sigmas=self.sigmas, V=self.V.astype(np.float32),
                 D=self.D.astype(np.float32), G=self.G.astype(np.float32),
                 lines_A=self.lines_A, lines_D=self.lines_D, K=self.K, B=self.B, r=self.r,
                 base_sigma=self.base_sigma, american=self.american,
                 meta_keys=np.array(list(self.meta.keys()), dtype=str),
                 meta_vals=np.array([str(v) for v in self.meta.values()], dtype=str))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LatticeTarget":
        z = np.load(Path(path), allow_pickle=False)
        meta = dict(zip(z["meta_keys"].tolist(), z["meta_vals"].tolist()))
        return cls(logI=z["logI"], sigmas=z["sigmas"], V=z["V"].astype(float),
                   D=z["D"].astype(float), G=z["G"].astype(float),
                   lines_A=z["lines_A"], lines_D=z["lines_D"], K=float(z["K"]),
                   B=float(z["B"]), r=float(z["r"]), base_sigma=float(z["base_sigma"]),
                   american=bool(z["american"]), meta=meta)


def build_target(K: float, B: float, r: float, cal, sigmas, q_sched=None,
                 american: bool = True, base_sigma: float | None = None, n_I: int = 300,
                 I_lo: float | None = None, nodes_per_sd: int = 8,
                 width_sd: float = 8.0) -> LatticeTarget:
    """Solve the lattice at each sigma and tabulate value, delta and gamma on a common grid.

    The table's log-I grid runs from I_lo (default 0.25 K) to B; B must be finite.
    base_sigma (used when a lookup passes sigma=None) defaults to the middle grid value.
    """
    if not np.isfinite(B):
        raise ValueError("build_target needs a finite barrier")
    sigmas = np.sort(np.asarray(sigmas, dtype=float))
    I_lo = 0.25 * K if I_lo is None else float(I_lo)
    logI = np.linspace(np.log(I_lo), np.log(B), n_I)
    Ig = np.exp(logI)
    u = _as_u(cal)
    N = len(u) - 1
    V = np.empty((N + 1, len(sigmas), n_I))
    D = np.empty_like(V)
    G = np.empty_like(V)
    sol = None
    for k, s in enumerate(sigmas):
        sol = solve_lattice(s, K, B, r, u, q_sched, american=american,
                            nodes_per_sd=nodes_per_sd, width_sd=width_sd)
        for t in range(N + 1):
            V[t, k] = sol.value(t, Ig)
            D[t, k] = sol.delta(t, Ig)
            G[t, k] = sol.gamma(t, Ig)
            # the top point is the left limit at B, not the knocked-out value
            d, gm = sol.grid_derivs(t)
            V[t, k, -1], D[t, k, -1], G[t, k, -1] = sol.V[t, -1], d[-1], gm[-1]
    if base_sigma is None:
        base_sigma = float(sigmas[len(sigmas) // 2])
    meta = {"nodes_per_sd": nodes_per_sd, "width_sd": width_sd, "n_I": n_I, "I_lo": I_lo,
            "q_sum": float(0.0 if q_sched is None else np.sum(q_sched)),
            "sigma_min": float(sigmas[0]), "sigma_max": float(sigmas[-1]),
            "n_sigma": int(len(sigmas))}
    return LatticeTarget(logI=logI, sigmas=sigmas, V=V, D=D, G=G, lines_A=sol.lines_A,
                         lines_D=sol.lines_D, K=K, B=B, r=r, base_sigma=float(base_sigma),
                         american=american, meta=meta)


SPACINGS = ("log", "linear")


def sigma_grid(sigma_min: float, sigma_max: float, n_sigma: int,
               spacing: str = "log") -> np.ndarray:
    """Daily volatilities from sigma_min to sigma_max (both included), n_sigma points.

    spacing="log": equal ratios, sigma_k = sigma_min (sigma_max / sigma_min)^(k / (n_sigma - 1));
    "linear": equal steps.
    """
    lo, hi, n = float(sigma_min), float(sigma_max), int(n_sigma)
    if not (0.0 < lo < hi and np.isfinite(hi)) or n < 2:
        raise ValueError("need 0 < sigma_min < sigma_max and n_sigma >= 2")
    if spacing == "log":
        g = np.exp(np.linspace(np.log(lo), np.log(hi), n))
        g[0], g[-1] = lo, hi                     # the ends exactly as configured
        return g
    if spacing == "linear":
        return np.linspace(lo, hi, n)
    raise ValueError(f"spacing must be one of {SPACINGS}; got {spacing!r}")


def table_settings(quick: bool | None = None) -> dict:
    """Settings of the cached hedge-target table, from config.toml [lattice].

    In quick mode the keys of [lattice.quick] replace the full-size ones. Returns the scalar
    settings plus "sigmas" (the grid from sigma_grid) and "quick". The [lattice.checks]
    subtable is left out; scripts/11_lattice_checks.py reads it.
    """
    from src.config import CFG, quick_mode
    q = quick_mode() if quick is None else quick
    sec = CFG["lattice"]
    out = {k: v for k, v in sec.items() if not isinstance(v, dict)}
    if q:
        out.update(sec.get("quick", {}))
    out["quick"] = bool(q)
    out["sigmas"] = sigma_grid(out["sigma_min"], out["sigma_max"], out["n_sigma"],
                               out.get("spacing", "log"))
    return out


def cache_path(fund_name: str, quick: bool | None = None) -> Path:
    """outputs/cache/02_lattice_grid_<fund>[_quick].npz, written by scripts/02_lattice_grid.py."""
    from src.config import PATHS, quick_mode
    q = quick_mode() if quick is None else quick
    return PATHS["cache"] / f"02_lattice_grid_{fund_name}{'_quick' if q else ''}.npz"


def load_target(fund_name: str, quick: bool | None = None) -> LatticeTarget:
    """Load the table saved by scripts/02_lattice_grid.py for one fund."""
    path = cache_path(fund_name, quick)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/02_lattice_grid.py first")
    return LatticeTarget.load(path)
