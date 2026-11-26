import numpy as np
import pytest

from epibench import sidarthe as sd

# R0 per interval as printed in Giordano et al. (2021), Methods.
PUBLISHED_R0 = [2.5200, 1.7692, 1.9725, 1.3859, 0.9593, 1.0448, 0.9162, 0.8533, 1.0138,
                0.8997, 0.8715, 0.5008, 1.1494, 1.3398, 1.3776, 1.4154, 1.3439, 1.2464,
                1.0104, 0.9827, 0.9097, 0.9812, 1.0685, 0.9726, 0.8150, 0.9113, 1.0709,
                0.9516, 1.1747, 1.2004, 1.2651, 1.0579]


@pytest.fixture(scope="module")
def published():
    return sd.load_giordano2021()


def random_state_and_rates(seed=0):
    rng = np.random.default_rng(seed)
    y = rng.dirichlet(np.ones(len(sd.COMPARTMENTS)))
    r = rng.uniform(0.0, 0.5, len(sd.RATES))
    return y, r


def test_rhs_conserves_population():
    y, r = random_state_and_rates()
    assert abs(sum(sd.rhs(y, r))) < 1e-15


def test_rhs_matches_the_published_equations():
    y, r = random_state_and_rates(1)
    S, I, D, A, R, T, H, E = y
    p = dict(zip(sd.RATES, r))
    inf = S * (p["alpha"] * I + p["beta"] * D + p["gamma"] * A + p["delta"] * R)
    expected = [
        -inf,
        inf - (p["epsilon"] + p["zeta"] + p["lambda"]) * I,
        p["epsilon"] * I - (p["eta"] + p["rho"]) * D,
        p["zeta"] * I - (p["theta"] + p["mu"] + p["kappa"]) * A,
        p["eta"] * D + p["theta"] * A - (p["nu"] + p["xi"] + p["tau1"]) * R,
        p["mu"] * A + p["nu"] * R - (p["sigma"] + p["tau2"]) * T,
        p["lambda"] * I + p["rho"] * D + p["kappa"] * A + p["xi"] * R + p["sigma"] * T,
        p["tau1"] * R + p["tau2"] * T,
    ]
    np.testing.assert_allclose(sd.rhs(y, r), expected, rtol=1e-14, atol=1e-16)


def test_rhs_works_on_torch_tensors():
    torch = pytest.importorskip("torch")
    y, r = random_state_and_rates(2)
    out = sd.rhs([torch.tensor([v]) for v in y], r)
    np.testing.assert_allclose([o.item() for o in out], sd.rhs(y, r), rtol=1e-6)


def test_transcribed_rates_reproduce_published_r0(published):
    r0 = [sd.basic_reproduction_number(v) for v in published.values]
    np.testing.assert_allclose(r0, PUBLISHED_R0, atol=1e-4)


def test_start_days_map_to_the_continuous_clock(published):
    assert published.starts[:4].tolist() == [0.0, 2.0, 10.0, 20.0]   # days 1, 4, 12, 22
    assert published.starts[22] == 306.0                            # day 308: vaccination starts


def test_step_rates_switch_exactly_at_interval_starts(published):
    s = published.starts[1]
    np.testing.assert_array_equal(published(s - 1e-9), published.values[0])
    np.testing.assert_array_equal(published(s), published.values[1])
    assert published(np.array([0.0, s])).shape == (2, len(sd.RATES))


def test_step_rates_reject_invalid_input():
    with pytest.raises(ValueError):
        sd.StepRates(np.array([1.0]), np.ones((1, len(sd.RATES))))        # not starting at 0
    with pytest.raises(ValueError):
        sd.StepRates(np.array([0.0]), -np.ones((1, len(sd.RATES))))       # negative rate


def test_solution_conserves_population_and_stays_nonnegative(published):
    y0 = np.array([0, 200, 20, 1, 2, 0, 0, 7]) / 6e7    # the authors' start (their code)
    y0[0] = 1 - y0.sum()
    y = sd.solve(published, y0, np.arange(0.0, 307.0))
    assert np.abs(y.sum(axis=1) - 1).max() < 1e-9
    assert y.min() > -1e-12


def test_splitting_an_interval_does_not_change_the_solution(published):
    """Integrating piecewise at rate changes must not itself alter the solution."""
    one = sd.StepRates(np.array([0.0]), published.values[:1])
    split = sd.StepRates(np.array([0.0, 13.7, 40.0]), np.repeat(published.values[:1], 3, axis=0))
    y0 = np.array([0.99] + [0.01 / 7] * 7)
    t = np.linspace(0.0, 60.0, 61)
    np.testing.assert_allclose(sd.solve(split, y0, t), sd.solve(one, y0, t), rtol=1e-7, atol=1e-12)


def test_solve_rejects_unsorted_times(published):
    with pytest.raises(ValueError):
        sd.solve(published, np.eye(8)[0], [0.0, 2.0, 1.0])
