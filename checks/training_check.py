"""Training check: does the network (4 x 64, tanh) train with every arm, and when does
the error stop improving? `LR_DECAYS = (1.0, 0.1)` also compares a constant learning rate.

Usage: .venv/bin/python checks/training_check.py [workers]
"""

import csv
import multiprocessing as mp
import sys

import numpy as np

from epibench import config, ladder, metrics, observations, pinn
from epibench.paths import RESULTS_DIR

STEPS, EVERY, SEED = 30000, 1000, 100
LR_DECAYS = (0.1,)
CELLS = [(rung, delta, arm, decay) for decay in LR_DECAYS for rung in (8, 3)
         for delta in (1, 14) for arm in pinn.ARMS]
OUT = RESULTS_DIR / "training_check.csv"


def run(cell):
    import torch
    torch.set_num_threads(1)
    size, delta, arm, decay = cell
    reference = ladder.sidarthe_reference()
    rung = ladder.RUNGS[size]
    data = observations.reconstruction_data(rung, delta, SEED, reference)
    t = np.arange(0.0, config.WINDOW_END + 1)
    truth = ladder.ground_truth(rung, t, reference).states
    result = pinn.train(arm, rung, ladder.rate_table(rung, reference), data,
                        (0.0, config.WINDOW_END), observations.streams(SEED).init,
                        pinn.TrainingSettings(adam_steps=STEPS, lr_decay=decay), t,
                        eval_every=EVERY)
    return [(size, delta, arm, decay, step, metrics.overall(truth, pred)["e_l2"]
             if np.isfinite(pred).all() else float("nan"), weights[-1], result.seconds)
            for step, pred, weights in result.history]


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(workers) as pool, \
            open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rung", "delta", "arm", "lr_decay", "step", "e_l2", "data_weight",
                         "seconds_total"])
        for rows in pool.imap_unordered(run, CELLS):
            writer.writerows(rows)
            f.flush()
            size, delta, arm, decay = rows[0][:4]
            print(f"rung {size} delta {delta} {arm} lr_decay {decay}: E_L2 at 5k/10k/20k/30k = "
                  + " / ".join(f"{r[5]:.2e}" for r in rows if r[4] in (5000, 10000, 20000, 30000))
                  + f"  data weight {rows[-1][6]:.3g}  ({rows[-1][7]:.0f} s)", flush=True)
