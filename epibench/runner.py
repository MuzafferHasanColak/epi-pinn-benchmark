"""Runs benchmark cells in parallel and saves every prediction to
results/<experiment>/ (metrics.jsonl, predictions/<cell key>.npz). Finished cells are
skipped, so an interrupted run resumes.
"""

import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from epibench import config, ladder, metrics, observations, pinn, realdata
from epibench.paths import RESULTS_DIR


@dataclass(frozen=True)
class Cell:
    """One training run of the reconstruction sweep."""

    rung: int
    delta: float
    seed: int
    arm: str
    settings: pinn.TrainingSettings = field(default_factory=pinn.TrainingSettings)
    label: str = ""                      # distinguishes settings within an experiment

    @property
    def key(self):
        key = f"rung{self.rung}_delta{self.delta:g}_seed{self.seed}_{self.arm}"
        return f"{key}_{self.label}" if self.label else key

    def run(self):
        return run_reconstruction(self)


REAL_COLLOCATION = int(realdata.FORECAST_END) + 1        # one physics point per day


@dataclass(frozen=True)
class RealCell:
    """One run of the real-data case study: "mlp", "pinn" or "classical" (one per delta)."""

    delta: float
    seed: int
    arm: str
    settings: pinn.TrainingSettings = field(
        default_factory=lambda: pinn.TrainingSettings(collocation=REAL_COLLOCATION))
    label: str = ""

    @property
    def key(self):
        key = (f"delta{self.delta:g}_classical" if self.arm == "classical"
               else f"delta{self.delta:g}_seed{self.seed}_{self.arm}")
        return f"{key}_{self.label}" if self.label else key

    def run(self):
        return run_real(self)


# predictions are also saved every CHECKPOINT_EVERY steps (shorter budgets)
CHECKPOINT_EVERY = 20000


@lru_cache(maxsize=1)
def _reference():
    return ladder.sidarthe_reference()


def run_reconstruction(cell: Cell):
    """Train one cell; returns (metrics row, arrays to save)."""
    reference = _reference()
    rung = ladder.RUNGS[cell.rung]
    table = ladder.rate_table(rung, reference)
    data = observations.reconstruction_data(rung, cell.delta, cell.seed, reference)
    eval_times = np.arange(0.0, config.WINDOW_END + 1)
    truth = ladder.ground_truth(rung, eval_times, reference).states
    result = pinn.train(cell.arm, rung, table, data, (0.0, config.WINDOW_END),
                        observations.streams(cell.seed).init, cell.settings, eval_times,
                        eval_every=CHECKPOINT_EVERY)

    def scores(prediction):
        return dict(metrics.overall(truth, prediction),
                    compartments=metrics.per_compartment(truth, prediction, rung.compartments))

    row = {"key": cell.key, "rung": cell.rung, "delta": cell.delta, "seed": cell.seed,
           "arm": cell.arm, "label": cell.label, "settings": asdict(cell.settings),
           "n_observations": len(data.times), "seconds": round(result.seconds, 1),
           "finite": result.finite, "weight_physics": float(result.weights[0]),
           "weight_data": float(result.weights[-1])}
    if result.finite:
        row.update(scores(result.prediction))
    row["checkpoints"] = {str(step): scores(pred) if np.isfinite(pred).all() else None
                          for step, pred, _ in result.history}
    arrays = {"times": eval_times, "prediction": result.prediction.astype(np.float32),
              "truth": truth.astype(np.float32), "obs_times": data.times,
              "obs_values": data.values.astype(np.float32),
              **_checkpoint_arrays(result.history)}
    return row, arrays


def _checkpoint_arrays(history):
    return {"checkpoint_steps": np.array([step for step, _, _ in history]),
            "checkpoint_predictions": np.array([p for _, p, _ in history], dtype=np.float32)}


@lru_cache(maxsize=1)
def _daily_reports():
    return realdata.daily_reports()


def run_real(cell: RealCell):
    """Train (or fit) one real-data cell; returns (metrics row, arrays to save)."""
    times, daily = _daily_reports()
    reports = realdata.training_reports(cell.delta)
    parameters = realdata.rate_parameters(realdata.RATE_SET)
    start = time.time()
    history = []
    if cell.arm == "classical":
        fit = realdata.classical_fit(reports, parameters)
        prediction, z, settings = fit.prediction, fit.z, None
    else:
        rates = pinn.TorchStepRates(parameters)
        result = pinn.train(cell.arm, realdata.MODEL, rates, reports, (0.0, realdata.FORECAST_END),
                            observations.streams(cell.seed).init, cell.settings, times,
                            eval_every=CHECKPOINT_EVERY)
        prediction, settings, history = result.prediction, asdict(cell.settings), result.history
        z = rates.z.detach().numpy().astype(float)
    seconds = time.time() - start
    observed = list(realdata.MODEL.observed)
    scored = times >= reports.times[0]

    def scores(prediction):
        reported = prediction[:, observed]
        return (realdata.score(reported, daily, reports.times)
                if np.isfinite(reported[scored]).all() else None)

    row = {"key": cell.key, "delta": cell.delta, "seed": cell.seed, "arm": cell.arm,
           "label": cell.label, "settings": settings, "rate_set": realdata.RATE_SET,
           "n_reports": len(reports.times), "seconds": round(seconds, 1),
           "finite": bool(np.isfinite(prediction[scored][:, observed]).all())}
    if row["finite"]:
        row.update(scores(prediction))
    if history:
        row["checkpoints"] = {str(step): scores(pred) for step, pred, _ in history}
    arrays = {"times": times, "prediction": prediction.astype(np.float32),
              "reported": daily.astype(np.float32), "report_times": reports.times,
              "rates": parameters.values(z), "rate_starts": parameters.starts,
              **(_checkpoint_arrays(history) if history else {})}
    return row, arrays


def _worker(cell):
    import torch
    torch.set_num_threads(1)
    return cell, *cell.run()


def run_all(cells, experiment, workers=6, log=print):
    """Run the cells not yet done, `workers` at a time. A cell is done if its row exists
    and its .npz loads; the .npz is written before the row, so a crash only reruns a cell."""
    out = RESULTS_DIR / experiment
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"
    _end_with_newline(metrics_path)
    done = {row["key"] for row in _read_rows(metrics_path)}
    todo = []
    for cell in cells:
        path = out / "predictions" / f"{cell.key}.npz"
        if cell.key in done and _loads(path):
            continue
        path.unlink(missing_ok=True)
        todo.append(cell)
    log(f"{experiment}: {len(cells)} cells, {len(todo)} to run")
    start = time.time()
    with mp.get_context("spawn").Pool(workers) as pool, open(metrics_path, "a", encoding="utf-8") as f:
        for i, (cell, row, arrays) in enumerate(pool.imap_unordered(_worker, todo), 1):
            path = out / "predictions" / f"{cell.key}.npz"
            partial = path.with_suffix(".partial.npz")
            np.savez_compressed(partial, **arrays)
            os.replace(partial, path)
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            error = row.get("e_l2", (row.get("forecast") or {}).get("e_l2", "non-finite"))
            log(f"  {i}/{len(todo)} {cell.key}: E_L2 {error} "
                f"({row['seconds']} s) [{time.time() - start:.0f} s]")


def _loads(path):
    """True if the .npz exists and every array in it reads back (zip checksums)."""
    try:
        with np.load(path) as saved:
            for name in saved.files:
                saved[name]
        return True
    except Exception:
        return False


def _read_rows(path):
    """Metric rows of a metrics.jsonl, skipping a line cut off by a crash."""
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _end_with_newline(path):
    """After a crash mid-line, start the next row on a fresh line."""
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
        if last != b"\n":
            with open(path, "ab") as f:
                f.write(b"\n")


def load_metrics(experiment):
    """All metric rows of an experiment (the latest row per cell key)."""
    path = RESULTS_DIR / experiment / "metrics.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    return list({row["key"]: row for row in _read_rows(path)}.values())
