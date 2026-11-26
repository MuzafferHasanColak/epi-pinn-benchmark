"""Error metrics of Zinihi, Ehrhardt & Ammi (2026), §4.4, over time points n = 0..M.

Per compartment s:
    RMSE(s)   = sqrt( 1/(M+1) * sum_n (s_n - s_hat_n)^2 )
    MAE(s)    = 1/(M+1) * sum_n |s_n - s_hat_n|
    RelErr(s) = ||s - s_hat||_2 / ||s||_2 * 100 %
Whole state x_n (all compartments at time n):
    E_L2   = sqrt( 1/(M+1) * sum_n ||x_n - x_hat_n||_2^2 )
    E_Linf = max_n ||x_n - x_hat_n||_inf
"""

import numpy as np


def _check(truth, prediction):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if truth.ndim != 2 or truth.shape != prediction.shape:
        raise ValueError("truth and prediction must both have shape (n_times, n_compartments)")
    return truth, prediction


def per_compartment(truth, prediction, compartments):
    """{compartment: {"rmse", "mae", "rel_err"}}; rel_err in percent."""
    truth, prediction = _check(truth, prediction)
    if truth.shape[1] != len(compartments):
        raise ValueError("one name per compartment column expected")
    error = prediction - truth
    rmse = np.sqrt(np.mean(error ** 2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    rel_err = np.linalg.norm(error, axis=0) / np.linalg.norm(truth, axis=0) * 100
    return {c: {"rmse": float(rmse[j]), "mae": float(mae[j]), "rel_err": float(rel_err[j])}
            for j, c in enumerate(compartments)}


def overall(truth, prediction):
    """{"e_l2", "e_linf"} over the whole state."""
    truth, prediction = _check(truth, prediction)
    error = prediction - truth
    return {"e_l2": float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))),
            "e_linf": float(np.max(np.abs(error)))}
