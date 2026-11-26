"""Synthetic reconstruction sweep: seed x rung x delta x MLP/PINN.
Results: results/reconstruction_80k/.

Usage: .venv/bin/python experiments/reconstruction.py [workers]
"""

import sys

from epibench import config, ladder, pinn, runner

ARMS = ("mlp", "pinn")
SETTINGS = pinn.TrainingSettings()
EXPERIMENT = f"reconstruction_{SETTINGS.adam_steps // 1000}k"


def cells():
    return [runner.Cell(rung, delta, seed, arm, SETTINGS)
            for seed in config.SEEDS for rung in ladder.RUNGS
            for delta in config.DELTAS for arm in ARMS]


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    runner.run_all(cells(), EXPERIMENT, workers=workers,
                   log=lambda message: print(message, flush=True))
