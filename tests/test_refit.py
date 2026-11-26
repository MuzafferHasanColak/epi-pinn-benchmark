import json

import numpy as np
import pytest

from epibench import refit
from epibench import sidarthe as sd


@pytest.fixture(scope="module")
def stored():
    return json.loads(refit.RESULT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def result():
    return refit.load()


def test_refit_converged(stored):
    assert stored["optimizer"]["status"] > 0


def test_refit_keeps_the_published_change_dates_and_zeros(result):
    published = sd.load_giordano2021()
    k = len(result.rates.starts)
    assert k == 22                                          # intervals starting before day 307
    np.testing.assert_array_equal(result.rates.starts, published.starts[:k])
    np.testing.assert_array_equal(result.rates.values == 0, published.values[:k] == 0)


def test_refit_stays_close_to_the_published_rates(stored):
    m = stored["multipliers"]
    assert m["median_abs_log"] < 0.05       # the typical rate moves by less than 5 %
    assert m["max_factor"] < 2.5


def test_start_state_is_a_distribution_with_detected_from_data(result, italy_data):
    assert abs(result.y0.sum() - 1) < 1e-12
    assert result.y0.min() >= 0
    detected = result.y0[[2, 4, 5, 7]] * 6e7                # D, R, T, E
    np.testing.assert_allclose(detected, [94, 101, 26, 7], rtol=1e-9)


def test_stored_rates_reproduce_the_stored_fit(stored, result, italy_data):
    """The saved parameters, re-simulated, fit the data as recorded (and well)."""
    t = np.arange(float(refit.N_DAYS))
    y0 = np.append(result.y0, result.y0[6])                 # recovered total starts at H
    solution = sd.solve(result.rates, y0, t, rhs_fn=refit.rhs_with_recovered)
    observed = np.vstack([italy_data.fractions(n)[:refit.N_DAYS] for n in refit.OBSERVED])
    rel_l2 = (np.linalg.norm(refit.observe(solution) - observed, axis=1)
              / np.linalg.norm(observed, axis=1))
    np.testing.assert_allclose(rel_l2, list(stored["fit_rel_l2"].values()), atol=1e-5)
    assert rel_l2.max() < 0.05
