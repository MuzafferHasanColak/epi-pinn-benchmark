"""SIDARTHE model (Giordano et al. 2020) with ward deaths tau1 (Giordano et al. 2021),
without vaccination. Compartments are fractions of N; t is in days since 24 Feb 2020.

The model is defined once, as a list of flows; the right-hand side, the merged rungs
and the PINN residual derive from it.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from epibench.paths import DATA_DIR

COMPARTMENTS = ("S", "I", "D", "A", "R", "T", "H", "E")
RATES = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "lambda", "eta", "rho",
         "theta", "mu", "kappa", "nu", "xi", "tau1", "sigma", "tau2")

# (source, target) of every flow, in the order flows() returns them.
FLOW_EDGES = (("S", "I"),
              ("I", "D"), ("I", "A"), ("I", "H"),
              ("D", "R"), ("D", "H"),
              ("A", "R"), ("A", "T"), ("A", "H"),
              ("R", "T"), ("R", "H"), ("R", "E"),
              ("T", "H"), ("T", "E"))

# ODE solver tolerances for ground truth and classical fits.
RTOL, ATOL = 1e-10, 1e-12


def flows(y, r):
    """Flows along FLOW_EDGES (fraction of N per day); y, r may be floats, arrays or tensors."""
    S, I, D, A, R, T, H, E = y
    (alpha, beta, gamma, delta, epsilon, zeta, lam, eta, rho,
     theta, mu, kappa, nu, xi, tau1, sigma, tau2) = r
    return [S * (alpha * I + beta * D + gamma * A + delta * R),   # infection (T does not transmit)
            epsilon * I, zeta * I, lam * I,                        # I: detected, symptoms, healed
            eta * D, rho * D,                                      # D: symptoms, healed
            theta * A, mu * A, kappa * A,                          # A: detected, critical, healed
            nu * R, xi * R, tau1 * R,                              # R: critical, healed, dies
            sigma * T, tau2 * T]                                   # T: healed, dies


def rhs(y, r):
    """dy/dt as a list of 8 entries (inflows minus outflows)."""
    f = flows(y, r)
    return [sum(f[k] for k, (_, tgt) in enumerate(FLOW_EDGES) if tgt == c)
            - sum(f[k] for k, (src, _) in enumerate(FLOW_EDGES) if src == c)
            for c in COMPARTMENTS]


def basic_reproduction_number(r):
    """R0 of one rate set, formula of Giordano et al. (2020)."""
    p = dict(zip(RATES, r))
    r1 = p["epsilon"] + p["zeta"] + p["lambda"]
    r2 = p["eta"] + p["rho"]
    r3 = p["theta"] + p["mu"] + p["kappa"]
    r4 = p["nu"] + p["xi"] + p["tau1"]
    return (p["alpha"] + p["beta"] * p["epsilon"] / r2 + p["gamma"] * p["zeta"] / r3
            + p["delta"] * p["epsilon"] * p["eta"] / (r2 * r4)
            + p["delta"] * p["theta"] * p["zeta"] / (r3 * r4)) / r1


@dataclass(frozen=True)
class StepRates:
    """Rates that are constant between change times (a step function of t)."""

    starts: np.ndarray   # (K,) time each interval begins; starts[0] == 0, increasing
    values: np.ndarray   # (K, len(RATES)), 1/day

    def __post_init__(self):
        starts = np.asarray(self.starts, dtype=float)
        values = np.asarray(self.values, dtype=float)
        if starts.ndim != 1 or starts[0] != 0 or np.any(np.diff(starts) <= 0):
            raise ValueError("starts must begin at 0 and increase strictly")
        if values.shape != (len(starts), len(RATES)):
            raise ValueError(f"values must have shape ({len(starts)}, {len(RATES)})")
        if np.any(values < 0):
            raise ValueError("rates must be non-negative")
        object.__setattr__(self, "starts", starts)
        object.__setattr__(self, "values", values)

    def index(self, t):
        """Interval index in force at time(s) t."""
        return np.searchsorted(self.starts, t, side="right") - 1

    def __call__(self, t):
        """Rates at time(s) t: shape (17,) for a scalar t, (n, 17) for n times."""
        return self.values[self.index(np.asarray(t, dtype=float))]


def load_giordano2021(path: Path = DATA_DIR / "giordano2021_rates.csv") -> StepRates:
    """The published rates (data/README.md). An interval starting on day d acts from
    t = d - 2, as in the authors' one-day Euler step."""
    table = np.genfromtxt(path, delimiter=",", names=True)
    starts = np.maximum(table["start_day"] - 2, 0)
    return StepRates(starts, np.column_stack([table[name] for name in RATES]))


def integrate_piecewise(segment_rhs, jumps, y0, t_eval, rtol=RTOL, atol=ATOL) -> np.ndarray:
    """LSODA, restarted at every jump so no step crosses a discontinuity.
    segment_rhs(a, b) returns f(t, y) on [a, b]. Returns (len(t_eval), len(y0))."""
    t_eval = np.asarray(t_eval, dtype=float)
    if t_eval.ndim != 1 or np.any(np.diff(t_eval) <= 0):
        raise ValueError("t_eval must be strictly increasing")
    jumps = np.asarray(jumps, dtype=float)
    inner = jumps[(jumps > t_eval[0]) & (jumps < t_eval[-1])]
    edges = np.concatenate([[t_eval[0]], inner, [t_eval[-1]]])

    out = np.empty((len(t_eval), len(y0)))
    out[0] = y = np.asarray(y0, dtype=float)
    for a, b in zip(edges[:-1], edges[1:]):
        inside = (t_eval > a) & (t_eval <= b)
        seg_t = np.union1d(t_eval[inside], [b])
        sol = solve_ivp(segment_rhs(a, b), (a, b), y, method="LSODA", t_eval=seg_t,
                        rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"LSODA failed on [{a}, {b}]: {sol.message}")
        out[inside] = sol.y.T[np.isin(seg_t, t_eval[inside])]
        y = sol.y[:, -1]
    return out


def solve(rates: StepRates, y0, t_eval, rtol=RTOL, atol=ATOL, rhs_fn=rhs) -> np.ndarray:
    """Solve from y0 at t_eval[0]; rhs_fn defaults to SIDARTHE. Returns (len(t_eval), len(y0))."""
    def segment_rhs(a, _):
        r = rates(a)
        return lambda _, y: np.array(rhs_fn(y, r))

    return integrate_piecewise(segment_rhs, rates.starts, y0, t_eval, rtol, atol)
