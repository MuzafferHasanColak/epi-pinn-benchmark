"""Real-data check: which rate set (realdata.LEARNED) to learn, judged by the fit to the
training reports of the classical fit and the PINN.

Usage: .venv/bin/python checks/real_data_check.py [workers]
"""

import csv
import json
import multiprocessing as mp
import sys

import numpy as np

from epibench import observations, pinn
from epibench import realdata as rd
from epibench.paths import RESULTS_DIR

STEPS, EVERY, SEED = 30000, 1000, 100
OUT = RESULTS_DIR / "real_data_check"
CLASSICAL = [("classical", delta, "classical", learned)
             for learned in rd.LEARNED for delta in (1, 28)]
NETWORKS = [("network", delta, arm, learned) for delta in (4, 28)
            for arm, learned in (("pinn", "transmission"), ("pinn", "transmission+care"),
                                 ("mlp", "transmission"))]


def fit_to_reports(prediction, reports):
    """Relative L2 error per reported series on the training reports, and their E_L2."""
    fitted = prediction[reports.times.astype(int)]
    rel = np.linalg.norm(fitted - reports.values, axis=0) / np.linalg.norm(reports.values, axis=0)
    e_l2 = float(np.sqrt(np.mean(np.sum((fitted - reports.values) ** 2, axis=1))))
    return rel, e_l2


def row(kind, delta, arm, learned, step, prediction, reports, daily, seconds):
    rel, e_l2 = fit_to_reports(prediction, reports)
    scores = rd.score(prediction, daily, reports.times)
    return [kind, delta, arm, learned, step, e_l2, *rel.round(5),
            scores["reconstruction"]["e_l2"] if scores["reconstruction"] else "",
            scores["forecast"]["e_l2"], round(seconds)]


def run(task):
    import time
    import torch
    torch.set_num_threads(1)
    kind, delta, arm, learned = task
    _, daily = rd.daily_reports()
    reports = rd.training_reports(delta)
    parameters = rd.rate_parameters(learned)
    observed = list(rd.MODEL.observed)
    name = f"{kind}_delta{delta}_{arm}_{learned}"
    start = time.time()
    if kind == "classical":
        fit = rd.classical_fit(reports, parameters)
        rows = [row(kind, delta, arm, learned, fit.nfev, fit.prediction[:, observed], reports,
                    daily, time.time() - start)]
        z, prediction = fit.z, fit.prediction
    else:
        rates = pinn.TorchStepRates(parameters)
        t = np.arange(rd.FORECAST_END + 1)
        settings = pinn.TrainingSettings(adam_steps=STEPS, collocation=len(t))
        result = pinn.train(arm, rd.MODEL, rates, reports, (0.0, rd.FORECAST_END),
                            observations.streams(SEED).init, settings, t, eval_every=EVERY)
        rows = [row(kind, delta, arm, learned, step, pred[:, observed], reports, daily,
                    result.seconds) for step, pred, _ in result.history]
        z, prediction = rates.z.detach().numpy().astype(float), result.prediction
    np.savez_compressed(OUT / f"{name}.npz", prediction=prediction, z=z,
                        rates=parameters.values(z), starts=parameters.starts)
    return rows


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    OUT.mkdir(parents=True, exist_ok=True)
    header = ["kind", "delta", "arm", "learned", "step", "train_e_l2",
              *[f"train_rel_{s}" for s in rd.OBSERVED], "reconstruction_e_l2",
              "forecast_e_l2", "seconds"]
    with mp.get_context("spawn").Pool(workers) as pool, \
            open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for rows in pool.imap_unordered(run, NETWORKS + CLASSICAL):
            writer.writerows(rows)
            f.flush()
            last = dict(zip(header, rows[-1]))
            print(json.dumps(last), flush=True)
