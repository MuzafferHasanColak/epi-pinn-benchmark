"""Real-data case study (Italy): reconstruction of t = 0..306 from reports every delta
days, then a 60-day forecast; both scored against the reports.

The model is SIDARTHE with the reported recovered (Hd) in place of all healed (H). The
published rates are the start; a subset is learned as one factor per interval.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from epibench import italy, metrics, observations, refit
from epibench import sidarthe as sd

RECON_END = 306.0                      # t of 26 Dec 2020 (day 307): last reconstructed day
FORECAST_END = RECON_END + 60          # t of 24 Feb 2021 (day 367)
DELTAS = (1, 4, 7, 14, 28)             # reporting intervals; delta 1 is scored on the forecast only

OBSERVED = refit.OBSERVED              # home, ward, icu, recovered, deaths

_DETECTED_HEALING = [j for j, (src, tgt) in enumerate(sd.FLOW_EDGES)
                     if tgt == "H" and src in ("D", "R", "T")]

TRANSMISSION = ("alpha", "beta", "gamma", "delta")    # learned as one factor per interval
CARE = ("eta", "rho", "nu", "xi", "sigma", "tau1", "tau2")
# learned rate sets (besides transmission); chosen by checks/real_data_check.py
LEARNED = {"transmission": (), "transmission+care": ("epsilon",) + CARE}
RATE_SET = "transmission+care"


class Model:
    """SIDARTHE with the reported recovered (Hd) in place of H; same interface as ladder.Rung."""

    size = 8
    label = "SIDARTHE (reported recovered)"
    compartments = ("S", "I", "D", "A", "R", "T", "E", "Hd")
    channels = sd.RATES
    observed = (2, 4, 5, 7, 6)          # columns of OBSERVED: D, R, T, Hd, E

    def rhs(self, x, k):
        S, I, D, A, R, T, E, _ = x
        y = (S, I, D, A, R, T, 0.0, E)                    # H is not needed by any flow
        d = sd.rhs(y, k)
        f = sd.flows(y, k)
        healed_after_diagnosis = sum(f[j] for j in _DETECTED_HEALING)
        return [d[0], d[1], d[2], d[3], d[4], d[5], d[7], healed_after_diagnosis]


MODEL = Model()


@dataclass(frozen=True)
class RateParameters:
    """Rates = published value * exp(z @ tie); `tie` maps parameters to rate entries."""

    starts: np.ndarray       # (K,) interval starts (t)
    base: np.ndarray         # (K, 17) published values
    tie: np.ndarray          # (n_parameters, K * 17) of 0/1

    def values(self, z):
        return self.base * np.exp((np.asarray(z) @ self.tie).reshape(self.base.shape))

    def step_rates(self, z):
        return sd.StepRates(self.starts, self.values(z))

    @property
    def n_parameters(self):
        return self.tie.shape[0]


def rate_parameters(learned, published=None) -> RateParameters:
    """Published intervals before RECON_END, with transmission and LEARNED[learned] free."""
    published = published or sd.load_giordano2021()
    k = int(np.sum(published.starts < RECON_END))
    base = published.values[:k]
    columns = {name: j for j, name in enumerate(sd.RATES)}
    groups = [TRANSMISSION] + [(name,) for name in LEARNED[learned]]
    rows = []
    for interval in range(k):
        for group in groups:
            row = np.zeros((k, len(sd.RATES)))
            for name in group:
                row[interval, columns[name]] = 1.0
            row *= base > 0
            if row.any():
                rows.append(row.ravel())
    return RateParameters(published.starts[:k], base, np.array(rows))


@dataclass(frozen=True)
class Reports:
    """Training reports of one delta, in the shape the PINN code expects."""

    times: np.ndarray        # (n,) report times, the last one at RECON_END
    values: np.ndarray       # (n, 5) reported series (OBSERVED), fractions of N
    offset: np.ndarray       # (8,) per model compartment
    scale: np.ndarray        # (8,)
    components: tuple = Model.observed
    anchors: tuple = ()      # extra data terms (name, times, values, components)


def daily_reports(data=None):
    """Every daily report from t = 0 to FORECAST_END: times (367,), values (367, 5)."""
    data = data or italy.load()
    n = int(FORECAST_END) + 1
    return np.arange(float(n)), np.column_stack([data.fractions(s)[:n] for s in OBSERVED])


def report_times(delta):
    """Every delta days, ending on the last reconstructed day."""
    return observations.anchored_times(RECON_END, RECON_END + 1, delta)


# Giordano et al.'s start state on 24 Feb 2020 (people, from their code)
GIORDANO_START = {"S": 59_999_777, "I": 200, "D": 20, "A": 1, "R": 2, "T": 0, "H": 0, "E": 7}


@lru_cache(maxsize=1)
def literature_ranges():
    """Largest I and A over the window in the published model (no report used)."""
    y0 = np.array([GIORDANO_START[c] for c in sd.COMPARTMENTS]) / italy.POPULATION
    x = sd.solve(sd.load_giordano2021(), y0, np.arange(RECON_END + 1))
    return x[:, 1].max(), x[:, 3].max()


def training_reports(delta, data=None, anchor=True) -> Reports:
    """Training reports at this delta and the scaling of every compartment.

    Reported series: min-max over the reports; S: by everyone ever detected; I and A:
    by `literature_ranges`. The S anchor fixes S at the first report, whose level the
    equations leave free."""
    t, values = daily_reports(data)
    times = report_times(delta)
    reported = values[times.astype(int)]
    low, high = reported.min(axis=0), reported.max(axis=0)
    ever_detected = reported.sum(axis=1).max()
    offset, scale = np.zeros(MODEL.size), np.zeros(MODEL.size)
    offset[0], scale[0] = 1 - ever_detected, ever_detected                 # S
    scale[1], scale[3] = literature_ranges()                               # I, A
    offset[list(MODEL.observed)] = low
    scale[list(MODEL.observed)] = high - low
    anchors = ((("S_anchor", times[:1], np.array([[1 - reported[0].sum()]]), (0,)),)
               if anchor else ())
    return Reports(times, reported, offset, scale, anchors=anchors)


def scored_days(report_times_):
    """Scored days: reconstruction (between reports) and forecast (after the window)."""
    t = np.arange(FORECAST_END + 1)
    reconstruction = (t > report_times_[0]) & (t < RECON_END) & ~np.isin(t, report_times_)
    forecast = t > RECON_END
    return reconstruction, forecast


def score(prediction, reported, report_times_):
    """Metrics against the reports per part; reconstruction is None for delta 1."""
    out = {}
    for part, days in zip(("reconstruction", "forecast"), scored_days(report_times_)):
        if not days.any():
            out[part] = None
            continue
        out[part] = dict(metrics.overall(reported[days], prediction[days]),
                         series=metrics.per_compartment(reported[days], prediction[days], OBSERVED))
    return out


def start_state(reported_row, i, a):
    """Model state from one report (D, R, T, Hd, E) and the undetected I, A."""
    home, ward, icu, recovered, deaths = reported_row
    s = 1 - (i + a + home + ward + icu + recovered + deaths)
    return np.array([s, i, home, a, ward, icu, deaths, recovered])


def solve(rates: sd.StepRates, y0, t_eval):
    return sd.solve(rates, y0, t_eval, rhs_fn=MODEL.rhs)


@dataclass(frozen=True)
class ClassicalFit:
    z: np.ndarray                 # learned log factors
    rates: sd.StepRates
    y0: np.ndarray                # state at the first report
    t0: float
    prediction: np.ndarray        # (367, 8), NaN before the first report
    status: int
    nfev: int


def classical_fit(reports: Reports, parameters: RateParameters, penalty=refit.PENALTY,
                  **kwargs) -> ClassicalFit:
    """ODE least squares on the training reports, starting at the first report (I and
    A fitted); a penalty pulls the rates toward the published values."""
    t0 = reports.times[0]
    scale = reports.values.max(axis=0)

    def unpack(z):
        n = parameters.n_parameters
        return parameters.step_rates(z[:n]), start_state(reports.values[0], *np.exp(z[n:]))

    def residuals(z):
        rates, y0 = unpack(z)
        fitted = solve(rates, y0, reports.times)[:, list(MODEL.observed)]
        return np.concatenate([((fitted - reports.values) / scale).ravel(),
                               penalty * z[:parameters.n_parameters]])

    current_detected = reports.values[0, :3].sum()
    z0 = np.concatenate([np.zeros(parameters.n_parameters), np.log([current_detected] * 2)])
    result = least_squares(residuals, z0, method="trf", diff_step=1e-6, **kwargs)
    rates, y0 = unpack(result.x)
    t = np.arange(FORECAST_END + 1)
    prediction = np.full((len(t), MODEL.size), np.nan)
    prediction[t >= t0] = solve(rates, y0, t[t >= t0])
    return ClassicalFit(result.x[:parameters.n_parameters], rates, y0, t0, prediction,
                        int(result.status), int(result.nfev))
