"""Refit of the SIDARTHE rates as a continuous ODE to the Italian data.

The published rates were fitted with a one-day Euler step, so each is rescaled by a
multiplier fitted by penalised least squares. `python -m epibench.refit` recomputes
data/sidarthe_refit.json (~10 min).
"""

import json
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from epibench import italy
from epibench import sidarthe as sd
from epibench.paths import DATA_DIR, REPO_ROOT

N_DAYS = 307              # t = 0..306: 24 Feb - 26 Dec 2020, before vaccination starts
PENALTY = 0.3
RESULT_PATH = DATA_DIR / "sidarthe_refit.json"
OBSERVED = ("home", "ward", "icu", "recovered", "deaths")

# 'recovered' counts only people healed from detected compartments
_DETECTED_HEALING = [k for k, (src, tgt) in enumerate(sd.FLOW_EDGES)
                     if tgt == "H" and src in ("D", "R", "T")]
# columns of OBSERVED in the extended state
_OBSERVED_COLUMNS = [2, 4, 5, 8, 7]


def rhs_with_recovered(y, r):
    """SIDARTHE plus a 9th state: the running total of people healed from D, R, T."""
    f = sd.flows(y[:8], r)
    return sd.rhs(y[:8], r) + [sum(f[k] for k in _DETECTED_HEALING)]


def observe(solution):
    """(n_times, 9) extended solution -> (5, n_times) in the order of OBSERVED."""
    return solution[:, _OBSERVED_COLUMNS].T


def start_state(data: italy.ItalyData, undetected_i, undetected_a):
    """Extended start state at t = 0 from the data and the given I, A (people)."""
    home, ward, icu, recovered, deaths = (data.fractions(n)[0] for n in OBSERVED)
    i0, a0 = undetected_i / italy.POPULATION, undetected_a / italy.POPULATION
    s0 = 1 - (i0 + home + a0 + ward + icu + recovered + deaths)
    return np.array([s0, i0, home, a0, ward, icu, recovered, deaths, recovered])


@dataclass(frozen=True)
class Refit:
    rates: sd.StepRates
    y0: np.ndarray        # SIDARTHE start state (8,), fractions of N, at t = 0


def fit(published=None, data=None, penalty=PENALTY, n_days=N_DAYS, verbose=0):
    """Run the refit. Returns the dictionary that is stored as JSON."""
    published = published or sd.load_giordano2021()
    data = data or italy.load()
    t = np.arange(float(n_days))
    observed = np.vstack([data.fractions(n)[:n_days] for n in OBSERVED])
    scale = observed.max(axis=1, keepdims=True)

    n_intervals = int(np.sum(published.starts < n_days - 1))
    starts = published.starts[:n_intervals]
    base = published.values[:n_intervals]
    free = base > 0                                  # rates published as 0 stay 0
    n_free = int(free.sum())

    def unpack(z):
        multipliers = np.ones_like(base)
        multipliers[free] = np.exp(z[:n_free])
        return sd.StepRates(starts, base * multipliers), start_state(data, *np.exp(z[n_free:]))

    def residuals(z):
        rates, y0 = unpack(z)
        solution = sd.solve(rates, y0, t, rhs_fn=rhs_with_recovered)
        return np.concatenate([((observe(solution) - observed) / scale).ravel(),
                               penalty * z[:n_free]])

    z0 = np.concatenate([np.zeros(n_free), np.log([1000.0, 50.0])])
    start = time.time()
    result = least_squares(residuals, z0, method="trf", diff_step=1e-6, verbose=verbose)
    rates, y0 = unpack(result.x)
    solution = sd.solve(rates, y0, t, rhs_fn=rhs_with_recovered)
    rel_l2 = np.linalg.norm(observe(solution) - observed, axis=1) / np.linalg.norm(observed, axis=1)
    log_m = np.abs(result.x[:n_free])

    return {
        "description": "SIDARTHE rates refitted as a continuous ODE; "
                       "rates in 1/day, compartments as fractions of N, t in days since t0.",
        "t0": str(data.dates[0]),
        "n_days": n_days,
        "penalty": penalty,
        "data": {"url": italy.URL, "sha256": italy.SHA256, "population": italy.POPULATION},
        "published_rates": str((DATA_DIR / "giordano2021_rates.csv").relative_to(REPO_ROOT)),
        "starts": starts.tolist(),
        "rates": {name: rates.values[:, j].tolist() for j, name in enumerate(sd.RATES)},
        "y0": dict(zip(sd.COMPARTMENTS, y0[:8].tolist())),
        "fit_rel_l2": dict(zip(OBSERVED, rel_l2.round(6).tolist())),
        "multipliers": {"median_abs_log": float(np.median(log_m)),
                        "p90_abs_log": float(np.percentile(log_m, 90)),
                        "max_factor": float(np.exp(log_m.max()))},
        "optimizer": {"status": int(result.status), "message": result.message,
                      "nfev": int(result.nfev), "seconds": round(time.time() - start)},
    }


def load(path=RESULT_PATH) -> Refit:
    """The stored refit: step-function rates and the SIDARTHE start state."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    values = np.column_stack([stored["rates"][name] for name in sd.RATES])
    y0 = np.array([stored["y0"][c] for c in sd.COMPARTMENTS])
    return Refit(sd.StepRates(np.array(stored["starts"]), values), y0)


if __name__ == "__main__":
    italy.download()
    stored = fit(verbose=2)
    RESULT_PATH.write_text(json.dumps(stored, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: stored[k] for k in ("fit_rel_l2", "multipliers", "optimizer")}, indent=1))
