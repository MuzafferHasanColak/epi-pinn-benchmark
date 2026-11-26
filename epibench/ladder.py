"""The complexity ladder: six nested rungs cut out of SIDARTHE by exact merging.

A rung's rates are the merged SIDARTHE flows divided by the source group's size, so
every rung reproduces the merged SIDARTHE trajectory. The rates are tabulated on a fine
grid; the same table defines the ground truth and the PINN's physics term.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from epibench import refit
from epibench import sidarthe as sd

T_END = refit.N_DAYS - 1.0     # synthetic period t = 0..306 (days 1-307)
GRID_STEP = 0.01               # days between tabulated rate values

# Transmission coefficient of each SIDARTHE compartment (T does not transmit).
_TRANSMISSION = {"I": "alpha", "D": "beta", "A": "gamma", "R": "delta"}


@dataclass(frozen=True)
class Rung:
    size: int
    label: str
    groups: dict                 # rung compartment -> tuple of SIDARTHE compartments

    @cached_property
    def compartments(self):
        return tuple(self.groups)

    @cached_property
    def group_of(self):
        return {c: g for g, members in self.groups.items() for c in members}

    @cached_property
    def entry(self):
        """The compartment new infections enter (the one containing SIDARTHE's I)."""
        return self.group_of["I"]

    @cached_property
    def infectious(self):
        """Compartments with a transmission rate."""
        return tuple(g for g, members in self.groups.items()
                     if any(c in _TRANSMISSION for c in members))

    @cached_property
    def transitions(self):
        """(source, target) of every non-infection flow between different groups."""
        edges = []
        for src, tgt in sd.FLOW_EDGES[1:]:                  # [0] is infection S -> I
            edge = (self.group_of[src], self.group_of[tgt])
            if edge[0] != edge[1] and edge not in edges:
                edges.append(edge)
        return tuple(edges)

    @cached_property
    def channels(self):
        """Names of the rung's rates, in the order of rhs()'s rate argument."""
        return (tuple(f"beta[{g}]" for g in self.infectious)
                + tuple(f"{s}->{t}" for s, t in self.transitions))

    def rhs(self, x, k):
        """dx/dt; x in self.compartments order, k in self.channels order."""
        idx = {c: i for i, c in enumerate(self.compartments)}
        n_inf = len(self.infectious)
        infection = x[idx["S"]] * sum(k[j] * x[idx[g]] for j, g in enumerate(self.infectious))
        flows = [("S", self.entry, infection)] + [
            (s, t, k[n_inf + j] * x[idx[s]]) for j, (s, t) in enumerate(self.transitions)]
        return [sum(f for _, t, f in flows if t == c) - sum(f for s, _, f in flows if s == c)
                for c in self.compartments]

    def merge(self, y):
        """SIDARTHE states (n, 8) -> rung states (n, size)."""
        cols = {c: i for i, c in enumerate(sd.COMPARTMENTS)}
        return np.column_stack([sum(y[:, cols[c]] for c in members)
                                for members in self.groups.values()])

    def effective_rates(self, y, r):
        """Merged rates (n, len(channels)) from SIDARTHE states (n, 8) and rates (n, 17)."""
        cols = {c: i for i, c in enumerate(sd.COMPARTMENTS)}
        rate = {name: r[:, j] for j, name in enumerate(sd.RATES)}
        size = dict(zip(self.compartments, self.merge(y).T))
        f = sd.flows(y.T, r.T)
        out = [sum(rate[_TRANSMISSION[c]] * y[:, cols[c]]
                   for c in self.groups[g] if c in _TRANSMISSION) / size[g]
               for g in self.infectious]
        for s, t in self.transitions:
            total = sum(f[k] for k, (a, b) in enumerate(sd.FLOW_EDGES)
                        if k > 0 and self.group_of[a] == s and self.group_of[b] == t)
            out.append(total / size[s])
        return np.column_stack(out)


RUNGS = {r.size: r for r in (
    Rung(3, "SIR", {"S": ("S",), "Infected": ("I", "D", "A", "R", "T"), "Removed": ("H", "E")}),
    Rung(4, "SIRD", {"S": ("S",), "Infected": ("I", "D", "A", "R", "T"),
                     "Recovered": ("H",), "Dead": ("E",)}),
    Rung(5, "SIQRD", {"S": ("S",), "Undetected": ("I", "A"), "Detected": ("D", "R", "T"),
                      "Recovered": ("H",), "Dead": ("E",)}),
    Rung(6, "+ care setting", {"S": ("S",), "Undetected": ("I", "A"), "Home": ("D",),
                               "Hospital": ("R", "T"), "Recovered": ("H",), "Dead": ("E",)}),
    Rung(7, "+ ward vs ICU", {"S": ("S",), "Undetected": ("I", "A"), "Home": ("D",),
                              "Ward": ("R",), "ICU": ("T",), "Recovered": ("H",), "Dead": ("E",)}),
    Rung(8, "SIDARTHE", {c: (c,) for c in sd.COMPARTMENTS}),
)}


@dataclass(frozen=True)
class RateTable:
    """Rates on a fine grid, linear in between. A jump time appears twice in `times`
    (left limit first), so jumps stay exact."""

    times: np.ndarray        # (n,) non-decreasing
    values: np.ndarray       # (n, n_channels)

    @cached_property
    def jumps(self):
        return self.times[1:][np.diff(self.times) == 0]

    def __call__(self, t):
        """Rates at time(s) t, right-continuous at jumps."""
        t = np.asarray(t, dtype=float)
        i = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 2)
        w = np.clip((t - self.times[i]) / (self.times[i + 1] - self.times[i]), 0, 1)[..., None]
        return (1 - w) * self.values[i] + w * self.values[i + 1]


def sidarthe_reference(t_end=T_END, step=GRID_STEP):
    """SIDARTHE solution with the refitted rates on a grid of spacing <= step:
    (times, states (n, 8), rates (n, 17)); interval boundaries appear twice."""
    stored = refit.load()
    starts = stored.rates.starts[stored.rates.starts < t_end]
    edges = np.append(starts, t_end)
    times, interval = [], []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        n = int(np.ceil((b - a) / step)) + 1
        times.append(np.linspace(a, b, n))
        interval.append(np.full(n, k))
    times, interval = np.concatenate(times), np.concatenate(interval)
    unique, where = np.unique(times, return_inverse=True)
    states = sd.solve(stored.rates, stored.y0, unique)[where]
    return times, states, stored.rates.values[interval]


def rate_table(rung, reference=None):
    times, y, r = reference or sidarthe_reference()
    return RateTable(times, rung.effective_rates(y, r))


# rates inside a segment [a, b] are read at t clipped to [a + EPS, b - EPS]
_EPS = 1e-9


def solve(rung, table, x0, t_eval, rtol=sd.RTOL, atol=sd.ATOL):
    """The rung's own ODE with the tabulated rates."""
    def segment_rhs(a, b):
        return lambda t, x: np.array(rung.rhs(x, table(min(max(t, a + _EPS), b - _EPS))))

    return sd.integrate_piecewise(segment_rhs, table.jumps, x0, t_eval, rtol, atol)


@dataclass(frozen=True)
class GroundTruth:
    rung: Rung
    table: RateTable
    times: np.ndarray        # (n,)
    states: np.ndarray       # (n, rung.size), fractions of N


def ground_truth(rung, t_eval, reference=None):
    """Ground truth of one rung at times t_eval >= 0, started at t = 0."""
    reference = reference or sidarthe_reference()
    table = rate_table(rung, reference)
    x0 = rung.merge(reference[1][:1])[0]
    t_eval = np.asarray(t_eval, dtype=float)
    if t_eval[0] < 0:
        raise ValueError("ground truth starts at t = 0")
    from_zero = t_eval[0] > 0
    grid = np.concatenate([[0.0], t_eval]) if from_zero else t_eval
    states = solve(rung, table, x0, grid)
    return GroundTruth(rung, table, t_eval, states[1:] if from_zero else states)
