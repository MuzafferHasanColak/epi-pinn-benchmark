"""Runs the cases of the convergence check that had not settled to 200,000 steps, with
two seeds (diagnostic only).

Usage: .venv/bin/python checks/convergence_extension.py [workers]
"""

import csv
import multiprocessing as mp
import sys

import convergence_check as cc
from epibench.paths import RESULTS_DIR

STEPS, SEEDS = 200000, (100, 101)
OUT = RESULTS_DIR / "convergence_extension"
SYNTHETIC = [(rung, delta, arm) for arm in ("lra", "pinn", "mlp") for rung in (8, 3)
             for delta in (14, 28)]
REAL = [(delta, arm) for delta in (1, 4, 28) for arm in ("pinn", "mlp")]


def run(task):
    seed, study, case = task
    cc.STEPS, cc.SEED = STEPS, seed
    return seed, study, (cc.run_synthetic if study == "synthetic" else cc.run_real)(case)


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(seed, study, case) for seed in SEEDS
             for study, cases in (("synthetic", SYNTHETIC[:4]), ("real", REAL),
                                  ("synthetic", SYNTHETIC[4:]))
             for case in cases]                       # longest first
    files = {s: open(OUT / f"{s}.csv", "w", newline="", encoding="utf-8")
             for s in ("synthetic", "real")}
    writers = {s: csv.writer(f) for s, f in files.items()}
    for s, w in writers.items():
        w.writerow(["seed"] + cc.HEADER[s])
    with mp.get_context("spawn").Pool(workers) as pool:
        for seed, study, rows in pool.imap_unordered(run, tasks):
            writers[study].writerows([(seed, *r) for r in rows])
            files[study].flush()
            print(f"seed {seed} {study} {rows[0][:-4] if study == 'synthetic' else rows[0][:2]}: "
                  f"done ({rows[-1][-1]} s)", flush=True)
    for f in files.values():
        f.close()
