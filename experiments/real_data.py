"""Real-data case study: delta x seed x MLP/PINN, plus one classical fit per delta
(run first, as the longest tasks). Results: results/real_data_80k_v2/.

Usage: .venv/bin/python experiments/real_data.py [workers]
"""

import sys

from epibench import config, pinn, realdata, runner

SETTINGS = pinn.TrainingSettings(collocation=runner.REAL_COLLOCATION)
EXPERIMENT = f"real_data_{SETTINGS.adam_steps // 1000}k_v2"


def cells():
    classical = [runner.RealCell(delta, 0, "classical") for delta in realdata.DELTAS]
    networks = [runner.RealCell(delta, seed, arm, SETTINGS)
                for seed in config.SEEDS for delta in realdata.DELTAS for arm in ("mlp", "pinn")]
    return classical + networks


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    runner.run_all(cells(), EXPERIMENT, workers=workers,
                   log=lambda message: print(message, flush=True))
