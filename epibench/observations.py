"""Synthetic observations: sampling times, measurement noise, scaling.

One seed fixes the sampling offset, noise and network initialisation, identically for
both arms.
"""

from dataclasses import dataclass

import numpy as np

from epibench import config, ladder


@dataclass(frozen=True)
class SeedStreams:
    sampling: np.random.Generator
    noise: np.random.Generator
    init: int                          # seed for the network initialisation


def streams(seed: int) -> SeedStreams:
    sampling, noise, init = np.random.SeedSequence(seed).spawn(3)
    return SeedStreams(np.random.default_rng(sampling), np.random.default_rng(noise),
                       int(init.generate_state(1)[0]))


def random_start_times(t_end, delta, offset):
    """t_i = (offset + i) * delta on [0, t_end), offset in [0, 1)."""
    n = int(t_end // delta)
    return offset * delta + delta * np.arange(n)


def anchored_times(t_last, window, delta):
    """Points every delta days ending at t_last, within the last `window` days."""
    n = int((window - 1) // delta) + 1
    return t_last - delta * np.arange(n)[::-1]


@dataclass(frozen=True)
class Observations:
    times: np.ndarray        # (n,)
    values: np.ndarray       # (n, size) noisy observations, fractions of N
    truth: np.ndarray        # (n, size) noise-free values at the same times
    offset: np.ndarray       # (size,) per-compartment smallest observation
    scale: np.ndarray        # (size,) per-compartment observed range


def observe(rung, times, noise_rng, reference=None) -> Observations:
    """Noisy observations of all compartments at the given times.

    Proportional noise count * (1 + NOISE_LEVEL * e), e ~ N(0, 1), as in Shaier et al.
    (2022); for S the count is 1 - S. Offset and scale give min-max scaling over the
    observations.
    """
    truth = ladder.ground_truth(rung, times, reference).states
    s = rung.compartments.index("S")
    counts = truth.copy()
    counts[:, s] = 1 - truth[:, s]
    noisy = counts * (1 + config.NOISE_LEVEL * noise_rng.standard_normal(truth.shape))
    values = noisy.copy()
    values[:, s] = 1 - noisy[:, s]
    low, high = values.min(axis=0), values.max(axis=0)
    return Observations(np.asarray(times, float), values, truth, low, high - low)


def reconstruction_data(rung, delta, seed, reference=None) -> Observations:
    """Training data of one cell of the reconstruction sweep."""
    s = streams(seed)
    times = random_start_times(config.WINDOW_END, delta, s.sampling.uniform())
    return observe(rung, times, s.noise, reference)
