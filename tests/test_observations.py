import numpy as np
import pytest

from epibench import config, ladder
from epibench import observations as obs


@pytest.fixture(scope="module")
def reference():
    return ladder.sidarthe_reference()


@pytest.mark.parametrize("delta, n", [(1, 306), (2, 153), (4, 76), (7, 43), (14, 21), (28, 10)])
def test_random_start_grid(delta, n):
    t = obs.random_start_times(config.WINDOW_END, delta, offset=0.999)
    assert len(t) == n
    np.testing.assert_allclose(np.diff(t), delta)
    assert 0 <= t[0] < delta and t[-1] < config.WINDOW_END


@pytest.mark.parametrize("delta, n", [(1, 60), (2, 30), (4, 15), (7, 9), (14, 5)])
def test_anchored_grid_ends_at_the_origin(delta, n):
    origin = 143.0
    t = obs.anchored_times(origin, 60, delta)
    assert len(t) == n and t[-1] == origin
    assert t[0] >= origin - 60 + 1
    np.testing.assert_allclose(np.diff(t), delta)


def test_a_seed_fixes_everything_and_seeds_differ():
    a, b, c = obs.streams(3), obs.streams(3), obs.streams(4)
    assert a.init == b.init != c.init
    assert a.sampling.uniform() == b.sampling.uniform()
    assert a.noise.standard_normal() == b.noise.standard_normal()


def test_same_seed_same_relative_offset_for_every_delta(reference):
    rung = ladder.RUNGS[3]
    offsets = {d: obs.reconstruction_data(rung, d, seed=5, reference=reference).times[0] / d
               for d in (2, 7)}
    assert offsets[2] == pytest.approx(offsets[7])


def test_ground_truth_can_start_after_zero(reference):
    rung = ladder.RUNGS[5]
    full = ladder.ground_truth(rung, np.arange(0.0, 11.0), reference).states
    later = ladder.ground_truth(rung, np.arange(3.0, 11.0), reference).states
    np.testing.assert_allclose(later, full[3:], rtol=1e-8, atol=1e-14)


def test_noise_is_proportional_to_each_count(reference):
    """5 % of each compartment's count; for S, 5 % of the people who have left S."""
    rung = ladder.RUNGS[8]
    times = np.linspace(1.0, config.WINDOW_END, 3000)
    data = obs.observe(rung, times, np.random.default_rng(0), reference)
    counts = data.truth.copy(); counts[:, 0] = 1 - data.truth[:, 0]
    observed = data.values.copy(); observed[:, 0] = 1 - data.values[:, 0]
    relative = observed / counts - 1
    np.testing.assert_allclose(relative.std(axis=0), config.NOISE_LEVEL, rtol=0.06)
    assert np.all(np.abs(relative.mean(axis=0)) < 4 * config.NOISE_LEVEL / np.sqrt(len(times)))
    assert data.values.min() > 0


def test_reconstruction_data_shapes_and_scale(reference):
    for size, rung in ladder.RUNGS.items():
        data = obs.reconstruction_data(rung, delta=28, seed=0, reference=reference)
        assert data.values.shape == data.truth.shape == (10, size)
        np.testing.assert_array_equal(data.offset, data.values.min(axis=0))
        np.testing.assert_allclose(data.offset + data.scale, data.values.max(axis=0))
        assert np.all(data.scale > 0)
