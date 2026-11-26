import numpy as np
import pytest
import torch

from epibench import pinn, refit
from epibench import realdata as rd
from epibench import sidarthe as sd

TINY = pinn.TrainingSettings(width=8, depth=1, collocation=16, adam_steps=30)


def test_model_matches_the_refit_equations():
    """Same equations as the refit's extended SIDARTHE, without H."""
    rng = np.random.default_rng(0)
    y = np.append(rng.uniform(0, 0.05, 8), 0.01)            # S I D A R T H E + recovered
    r = sd.load_giordano2021().values[7]
    full = refit.rhs_with_recovered(y, r)
    model = rd.MODEL.rhs(y[[0, 1, 2, 3, 4, 5, 7, 8]], r)
    np.testing.assert_allclose(model, [full[i] for i in (0, 1, 2, 3, 4, 5, 7, 8)], rtol=1e-14)


@pytest.mark.parametrize("learned, n", [("transmission", 22), ("transmission+care", 176)])
def test_rate_parameters(learned, n):
    p = rd.rate_parameters(learned)
    published = sd.load_giordano2021()
    assert len(p.starts) == 22 and p.starts[-1] < rd.RECON_END   # intervals before 26 Dec
    np.testing.assert_array_equal(p.starts, published.starts[:22])
    assert p.n_parameters == n
    np.testing.assert_array_equal(p.values(np.zeros(n)), p.base)
    z = np.random.default_rng(1).normal(0, 0.5, n)
    values = p.values(z)
    np.testing.assert_array_equal(values == 0, p.base == 0)       # zeros stay zero
    ratio = values / np.where(p.base > 0, p.base, 1)
    transmission = [sd.RATES.index(name) for name in rd.TRANSMISSION]
    assert np.allclose(ratio[:, transmission], ratio[:, transmission[:1]])   # one shared factor
    fixed = [sd.RATES.index(name) for name in sd.RATES
             if name not in rd.TRANSMISSION + rd.LEARNED[learned]]
    np.testing.assert_array_equal(values[:, fixed], p.base[:, fixed])


def test_torch_step_rates_match_numpy_and_hold_after_the_last_interval():
    p = rd.rate_parameters("transmission+care")
    z = np.random.default_rng(2).normal(0, 0.3, p.n_parameters)
    rates = pinn.TorchStepRates(p, torch.float64)
    rates.z.data = torch.as_tensor(z)
    t = np.concatenate([np.linspace(0, rd.FORECAST_END, 500), p.starts])
    np.testing.assert_allclose(rates(torch.as_tensor(t)).detach().numpy(), p.step_rates(z)(t),
                               rtol=1e-12)
    np.testing.assert_array_equal(p.step_rates(z)(rd.FORECAST_END), p.values(z)[-1])


def test_physics_residual_vanishes_on_a_model_solution():
    """An exact solution has zero residual, also after the last change date."""
    p = rd.rate_parameters("transmission")
    z = np.random.default_rng(3).normal(0, 0.2, p.n_parameters)
    y0 = rd.start_state([2e-6, 2e-6, 4e-7, 1e-7, 1e-7], 2e-5, 1e-5)
    t = np.linspace(0.5, rd.FORECAST_END - 0.5, 80)
    states = rd.solve(p.step_rates(z), y0, np.concatenate([[0.0], t]))[1:]
    dxdt = np.array(rd.MODEL.rhs(states.T, p.step_rates(z)(t).T)).T
    offset, scale = states.min(axis=0) * 0.5, states.max(axis=0) * 2
    rates = pinn.TorchStepRates(p, torch.float64)
    rates.z.data = torch.as_tensor(z)
    residual = pinn.physics_residual(rd.MODEL, rates, offset, scale, 0.0, rd.FORECAST_END)
    tau = torch.as_tensor(t / rd.FORECAST_END)[:, None]
    u = torch.as_tensor((states - offset) / scale)
    du = [torch.as_tensor(dxdt[:, j:j + 1] * rd.FORECAST_END / scale[j]) for j in range(8)]
    assert max(r.abs().max().item() for r in residual(tau, u, du)) < 1e-10


@pytest.mark.parametrize("delta, n, first", [(1, 307, 0), (4, 77, 2), (7, 44, 5),
                                             (14, 22, 12), (28, 11, 26)])
def test_training_reports(italy_data, delta, n, first):
    reports = rd.training_reports(delta, italy_data)
    assert len(reports.times) == n and reports.times[0] == first
    assert reports.times[-1] == rd.RECON_END
    assert reports.values.shape == (n, 5)
    assert reports.offset.shape == reports.scale.shape == (8,) and np.all(reports.scale > 0)
    observed = list(reports.components)
    np.testing.assert_allclose(reports.offset[observed], reports.values.min(axis=0))
    np.testing.assert_allclose(reports.offset[observed] + reports.scale[observed],
                               reports.values.max(axis=0))


@pytest.mark.parametrize("delta", rd.DELTAS)
def test_scored_days(delta):
    times = rd.report_times(delta)
    reconstruction, forecast = rd.scored_days(times)
    t = np.arange(rd.FORECAST_END + 1)
    assert not np.isin(t[reconstruction], times).any()
    assert forecast.sum() == 60 and t[forecast][0] == rd.RECON_END + 1
    assert reconstruction.sum() == (0 if delta == 1 else times[-1] - times[0] + 1 - len(times))


def test_classical_fit_runs_and_starts_at_the_first_report(italy_data):
    reports = rd.training_reports(28, italy_data)
    fit = rd.classical_fit(reports, rd.rate_parameters("transmission"), max_nfev=2)
    assert fit.t0 == reports.times[0]
    assert np.isnan(fit.prediction[:26]).all() and np.isfinite(fit.prediction[26:]).all()
    np.testing.assert_allclose(fit.prediction[26, list(rd.MODEL.observed)], reports.values[0])


def test_only_the_pinn_learns_rates(italy_data):
    reports = rd.training_reports(28, italy_data)
    t = np.arange(rd.FORECAST_END + 1)
    for arm in ("mlp", "pinn"):
        rates = pinn.TorchStepRates(rd.rate_parameters("transmission"))
        setup = pinn.build(arm, rd.MODEL, rates, reports, (0.0, rd.FORECAST_END), 0, TINY)
        assert setup.weights[-2:].tolist() == [5, 1]        # one MSE per reported series; S anchor
        result = pinn.train(arm, rd.MODEL, rates, reports, (0.0, rd.FORECAST_END), 0, TINY, t)
        assert result.finite and result.prediction.shape == (len(t), 8)
        moved = rates.z.detach().abs().max().item()
        assert (moved > 0) if arm == "pinn" else (moved == 0)


def test_s_anchor_is_one_minus_everyone_detected(italy_data):
    reports = rd.training_reports(14, italy_data)
    ((name, times, values, components),) = reports.anchors
    assert components == (0,) and times.tolist() == [reports.times[0]]
    assert values[0, 0] == pytest.approx(1 - reports.values[0].sum())
    assert rd.training_reports(14, italy_data, anchor=False).anchors == ()


def test_anchor_adds_a_data_term_of_weight_one(italy_data):
    reports = rd.training_reports(28, italy_data)
    rates = pinn.TorchStepRates(rd.rate_parameters(rd.RATE_SET))
    setup = pinn.build("pinn", rd.MODEL, rates, reports, (0.0, rd.FORECAST_END), 0, TINY)
    assert setup.weights.tolist() == [1.0] * 8 + [5.0, 1.0]


def test_undetected_compartments_are_scaled_by_the_published_model(italy_data):
    """I and A are scaled by their largest value in the published model, for every delta."""
    i_max, a_max = rd.literature_ranges()
    assert 150_000 < i_max * 6e7 < 250_000 and 3_000 < a_max * 6e7 < 6_000
    for delta in rd.DELTAS:
        reports = rd.training_reports(delta, italy_data)
        assert reports.offset[1] == reports.offset[3] == 0
        assert (reports.scale[1], reports.scale[3]) == (i_max, a_max)
