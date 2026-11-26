"""Convergence check: how many Adam steps the networks need.

Runs selected synthetic and real-data cases for 80,000 steps. A budget N suffices if
doubling it improves the error by less than 10 % in every case.

Usage: .venv/bin/python checks/convergence_check.py all|synthetic|real [workers]
       .venv/bin/python checks/convergence_check.py decide
"""

import csv
import json
import multiprocessing as mp
import sys

import numpy as np

from epibench import config, ladder, metrics, observations, pinn
from epibench import realdata as rd
from epibench.paths import RESULTS_DIR

STEPS, EVERY, SEED = 80000, 1000, 100
CANDIDATES = (20000, 30000, 40000)
TOLERANCE = 0.10
OUT = RESULTS_DIR / "convergence_check"
# longest runs first, so the pool's tail is short
SYNTHETIC = [(rung, delta, arm) for arm in ("lra", "pinn", "mlp") for rung in (8, 3)
             for delta in (1, 14, 28)]
REAL = [(delta, arm) for delta in (1, 4, 28) for arm in ("pinn", "mlp")]
HEADER = {"synthetic": ["rung", "delta", "arm", "step", "e_l2", "data_weight", "seconds"],
          "real": ["delta", "arm", "step", "reconstruction_e_l2", "forecast_e_l2", "seconds"]}


def _settings(**kwargs):
    return pinn.TrainingSettings(adam_steps=STEPS, **kwargs)


def run_synthetic(case):
    import torch
    torch.set_num_threads(1)
    rung_size, delta, arm = case
    reference = ladder.sidarthe_reference()
    rung = ladder.RUNGS[rung_size]
    data = observations.reconstruction_data(rung, delta, SEED, reference)
    t = np.arange(0.0, config.WINDOW_END + 1)
    truth = ladder.ground_truth(rung, t, reference).states
    result = pinn.train(arm, rung, ladder.rate_table(rung, reference), data,
                        (0.0, config.WINDOW_END), observations.streams(SEED).init,
                        _settings(), t, eval_every=EVERY)
    return [(rung_size, delta, arm, step,
             metrics.overall(truth, pred)["e_l2"] if np.isfinite(pred).all() else float("nan"),
             weights[-1], round(result.seconds)) for step, pred, weights in result.history]


def run_real(case):
    import torch
    torch.set_num_threads(1)
    delta, arm = case
    _, daily = rd.daily_reports()
    reports = rd.training_reports(delta)
    rates = pinn.TorchStepRates(rd.rate_parameters(rd.RATE_SET))
    t = np.arange(rd.FORECAST_END + 1)
    result = pinn.train(arm, rd.MODEL, rates, reports, (0.0, rd.FORECAST_END),
                        observations.streams(SEED).init, _settings(collocation=len(t)), t,
                        eval_every=EVERY)
    rows = []
    for step, pred, _ in result.history:
        scores = rd.score(pred[:, list(rd.MODEL.observed)], daily, reports.times)
        rows.append((delta, arm, step,
                     scores["reconstruction"]["e_l2"] if scores["reconstruction"] else "",
                     scores["forecast"]["e_l2"], round(result.seconds)))
    return rows


def decide(study):
    """Smallest candidate budget that passes the rule (or None), with the evidence."""
    with open(OUT / f"{study}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    key_fields = ("rung", "delta", "arm") if study == "synthetic" else ("delta", "arm")
    errors = ("e_l2",) if study == "synthetic" else ("reconstruction_e_l2", "forecast_e_l2")
    series = {}
    for r in rows:
        for e in errors:
            if r[e] != "":
                series.setdefault(tuple(r[k] for k in key_fields) + (e,), {})[int(r["step"])] = float(r[e])
    report = {}
    for n in CANDIDATES:
        change = {" ".join(k): s[2 * n] / s[n] - 1 for k, s in series.items()}
        report[n] = {"passes": all(c > -TOLERANCE for c in change.values()),
                     "largest_improvement": min(change.values()),
                     "largest_increase": max(change.values()),
                     "failing": sorted(k for k, c in change.items() if c <= -TOLERANCE),
                     "rising_over_tolerance": sorted(k for k, c in change.items() if c >= TOLERANCE)}
    chosen = next((n for n in CANDIDATES if report[n]["passes"]), None)
    return {"study": study, "cases": len(series), "budget": chosen, "candidates": report}


def run(task):
    study, case = task
    return study, (run_synthetic if study == "synthetic" else run_real)(case)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "decide":
        decisions = {study: decide(study) for study in ("synthetic", "real")
                     if (OUT / f"{study}.csv").exists()}
        (OUT / "decision.json").write_text(json.dumps(decisions, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({s: d["budget"] for s, d in decisions.items()}))
        sys.exit(0)
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    studies = ("real", "synthetic") if what == "all" else (what,)
    tasks = [(study, case) for study in studies
             for case in (REAL if study == "real" else SYNTHETIC)]
    OUT.mkdir(parents=True, exist_ok=True)
    files = {study: open(OUT / f"{study}.csv", "w", newline="", encoding="utf-8")
             for study in studies}
    writers = {study: csv.writer(f) for study, f in files.items()}
    for study, writer in writers.items():
        writer.writerow(HEADER[study])
    with mp.get_context("spawn").Pool(workers) as pool:
        for study, rows in pool.imap_unordered(run, tasks):
            writers[study].writerows(rows)
            files[study].flush()
            print(f"{study} {rows[0][:-4] if study == 'synthetic' else rows[0][:2]}: done "
                  f"({rows[-1][-1]} s)", flush=True)
    for f in files.values():
        f.close()
