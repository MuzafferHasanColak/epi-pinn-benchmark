import numpy as np
import pytest

from epibench import metrics

COMPARTMENTS = ("S", "I", "R")


def trajectory():
    t = np.linspace(0, 1, 50)
    i = 0.01 * np.sin(np.pi * t)
    r = 0.05 * t
    return np.column_stack([1 - i - r, i, r])


def test_perfect_prediction_scores_zero():
    x = trajectory()
    per = metrics.per_compartment(x, x, COMPARTMENTS)
    assert all(v == 0 for c in per.values() for v in c.values())
    assert metrics.overall(x, x) == {"e_l2": 0.0, "e_linf": 0.0}


def test_per_compartment_formulas():
    x = trajectory()
    per = metrics.per_compartment(x, x + 0.002, COMPARTMENTS)
    for j, c in enumerate(COMPARTMENTS):
        assert per[c]["rmse"] == pytest.approx(0.002)
        assert per[c]["mae"] == pytest.approx(0.002)
        assert per[c]["rel_err"] == pytest.approx(
            100 * 0.002 * np.sqrt(len(x)) / np.linalg.norm(x[:, j]))


def test_overall_formulas():
    x = trajectory()
    error = np.zeros_like(x)
    error[:, 1] = 0.003
    error[10, 2] = -0.01
    out = metrics.overall(x, x + error)
    assert out["e_l2"] == pytest.approx(np.sqrt(np.mean(np.sum(error ** 2, axis=1))))
    assert out["e_linf"] == pytest.approx(0.01)


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError):
        metrics.overall(np.zeros((5, 3)), np.zeros((5, 2)))
    with pytest.raises(ValueError):
        metrics.per_compartment(np.zeros((5, 3)), np.zeros((5, 3)), ("S", "I"))
