import dataclasses

import numpy as np
import pytest
import torch

from epibench import config, ladder, pinn
from epibench import observations as obs

TINY = pinn.TrainingSettings(width=8, depth=1, collocation=16, adam_steps=30)


@pytest.fixture(scope="module")
def reference():
    return ladder.sidarthe_reference()


@pytest.fixture(scope="module")
def sir(reference):
    rung = ladder.RUNGS[3]
    return rung, ladder.rate_table(rung, reference), obs.reconstruction_data(rung, 28, 0, reference)


def test_torch_rate_table_matches_numpy(reference):
    table = ladder.rate_table(ladder.RUNGS[7], reference)
    t = np.concatenate([np.random.default_rng(0).uniform(0, config.WINDOW_END, 500), table.jumps])
    torch_values = pinn.TorchRateTable(table, torch.float64)(torch.as_tensor(t)).numpy()
    np.testing.assert_allclose(torch_values, table(t), rtol=1e-12, atol=1e-15)


def test_physics_residual_vanishes_on_the_ground_truth(reference):
    """The true solution has zero residual in scaled variables."""
    rung = ladder.RUNGS[6]
    table = ladder.rate_table(rung, reference)
    t = np.linspace(1.0, 300.0, 50)
    truth = ladder.ground_truth(rung, t, reference).states
    offset, scale = truth.min(axis=0) * 0.7, truth.max(axis=0) * 1.3
    t_start, length = 0.0, config.WINDOW_END
    dxdt = np.array(rung.rhs(truth.T, table(t).T)).T
    residual = pinn.physics_residual(rung, pinn.TorchRateTable(table, torch.float64),
                                     offset, scale, t_start, length)
    tau = torch.as_tensor((t - t_start) / length)[:, None]
    u = torch.as_tensor((truth - offset) / scale)
    du_dtau = [torch.as_tensor(dxdt[:, j:j + 1] * length / scale[j]) for j in range(rung.size)]
    worst = max(r.abs().max().item() for r in residual(tau, u, du_dtau))
    assert worst < 1e-12


def test_arms_share_initialisation_and_differ_only_in_weights(sir):
    rung, table, data = sir
    setups = {arm: pinn.build(arm, rung, table, data, (0.0, config.WINDOW_END), 7, TINY)
              for arm in pinn.ARMS}
    first = [p.detach().clone() for p in setups["mlp"].model.net.parameters()]
    for arm, setup in setups.items():
        for a, b in zip(first, setup.model.net.parameters()):
            assert torch.equal(a, b), arm
        assert setup.problem.num_pde == rung.size and len(setup.weights) == rung.size + 1
    assert setups["mlp"].weights.tolist() == [0.0] * rung.size + [rung.size]
    assert setups["pinn"].weights.tolist() == [1.0] * rung.size + [rung.size]
    assert setups["lra"].weights.tolist() == [1.0] * rung.size + [rung.size]   # LRA's start


def test_unknown_arm_is_rejected(sir):
    rung, table, data = sir
    with pytest.raises(ValueError):
        pinn.build("gpinn", rung, table, data, (0.0, config.WINDOW_END), 0, TINY)


def test_every_arm_trains_and_predicts(sir):
    rung, table, data = sir
    t = np.arange(0.0, config.WINDOW_END + 1)
    for arm in pinn.ARMS:
        result = pinn.train(arm, rung, table, data, (0.0, config.WINDOW_END), 0, TINY, t)
        assert result.finite and result.prediction.shape == (len(t), rung.size)
        assert len(result.final_losses) == rung.size + 1
    assert result.arm == "lra" and result.weights[-1] != rung.size   # LRA moved the data weight
    assert result.weights[:-1].tolist() == [1.0] * rung.size        # physics weights stay 1


def test_history_records_predictions_at_checkpoints(sir):
    rung, table, data = sir
    t = np.arange(0.0, config.WINDOW_END + 1)
    result = pinn.train("lra", rung, table, data, (0.0, config.WINDOW_END), 0, TINY, t,
                        eval_every=10)
    assert [step for step, _, _ in result.history] == [10, 20, 30]
    np.testing.assert_allclose(result.history[-1][1], result.prediction)
    np.testing.assert_allclose(result.history[-1][2], result.weights)


def test_lr_decay_is_applied_every_step(sir):
    """Decay factor 0: the rate is 0 after one step, so 30 steps end where 1 ends."""
    rung, table, data = sir
    t = np.arange(0.0, config.WINDOW_END + 1)
    frozen = dataclasses.replace(TINY, lr_decay=0.0)
    one = pinn.train("mlp", rung, table, data, (0.0, config.WINDOW_END), 0,
                     dataclasses.replace(frozen, adam_steps=1), t)
    many = pinn.train("mlp", rung, table, data, (0.0, config.WINDOW_END), 0, frozen, t)
    constant = pinn.train("mlp", rung, table, data, (0.0, config.WINDOW_END), 0,
                          dataclasses.replace(TINY, lr_decay=1.0), t)
    np.testing.assert_allclose(many.prediction, one.prediction)
    assert not np.allclose(constant.prediction, one.prediction)


def test_lr_decay_stops_after_lr_decay_steps(sir):
    """Decay applies only for the first lr_decay_steps steps."""
    rung, table, data = sir
    t = np.arange(0.0, config.WINDOW_END + 1)
    once = dataclasses.replace(TINY, lr_decay=0.0, lr_decay_steps=1)
    one = pinn.train("mlp", rung, table, data, (0.0, config.WINDOW_END), 0,
                     dataclasses.replace(once, adam_steps=1), t)
    many = pinn.train("mlp", rung, table, data, (0.0, config.WINDOW_END), 0, once, t)
    np.testing.assert_allclose(many.prediction, one.prediction)
    never = pinn.train("mlp", rung, table, data, (0.0, config.WINDOW_END), 0,
                       dataclasses.replace(TINY, lr_decay=0.0, lr_decay_steps=0), t)
    constant = pinn.train("mlp", rung, table, data, (0.0, config.WINDOW_END), 0,
                          dataclasses.replace(TINY, lr_decay=1.0), t)
    np.testing.assert_allclose(never.prediction, constant.prediction)


def test_training_in_chunks_equals_one_call(sir):
    """Chunks of 10 + 10 + 7 steps end exactly where one call of 27 steps ends."""
    rung, table, data = sir
    t = np.arange(0.0, config.WINDOW_END + 1)
    settings = dataclasses.replace(TINY, adam_steps=27)
    once = pinn.train("pinn", rung, table, data, (0.0, config.WINDOW_END), 0, settings, t)
    chunked = pinn.train("pinn", rung, table, data, (0.0, config.WINDOW_END), 0, settings, t,
                         eval_every=10)
    assert [step for step, _, _ in chunked.history] == [10, 20, 27]
    np.testing.assert_array_equal(once.prediction, chunked.prediction)


def test_weighted_data_term_equals_sum_of_per_compartment_mses(sir):
    """The single data term x its weight = sum over compartments of their MSE."""
    rung, table, data = sir
    setup = pinn.build("lra", rung, table, data, (0.0, config.WINDOW_END), 3, TINY)
    tau = torch.as_tensor(((data.times - 0.0) / config.WINDOW_END)[:, None], dtype=torch.float32)
    u = setup.model.net(tau).detach().numpy()
    target = (data.values - data.offset) / data.scale
    expected = sum(np.mean((u[:, j] - target[:, j]) ** 2) for j in range(rung.size))
    bc = setup.problem.bcs[0]
    error = bc.error(None, None, torch.as_tensor(u), 0, len(u)).numpy()
    np.testing.assert_allclose(setup.weights[-1] * np.mean(error ** 2), expected, rtol=1e-5)
