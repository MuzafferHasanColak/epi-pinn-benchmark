"""Experiment settings, in one place."""

from epibench.ladder import T_END

# Synthetic reconstruction sweep
WINDOW_END = T_END                     # window t in [0, 306] = days 1-307
DELTAS = (1, 2, 4, 7, 14, 28)          # reporting intervals (days)
NOISE_LEVEL = 0.05                     # proportional noise: sd = 5 % of the observed value
SEEDS = tuple(range(10))               # each seed: sampling offset, noise draw, initialisation
