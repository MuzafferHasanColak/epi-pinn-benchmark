"""The network arms on PINNacle / DeepXDE.

- "mlp":  data term only (physics weight 0);
- "pinn": physics and data terms with equal, fixed weights;
- "lra":  data weight set by learning rate annealing (Wang et al. 2021); not used in
          the final sweeps.

All arms share the network (4 x 64, tanh) and Adam. Time and compartments are scaled
to [0, 1]; the physics residual is scaled with them.
"""

import contextlib
import io
import time
from dataclasses import dataclass

import numpy as np
import torch

from epibench.pinnacle import BasePDE, LR_Adaptor, dde

ARMS = ("mlp", "pinn", "lra")
_TEST_POINTS = 32


@dataclass(frozen=True)
class TrainingSettings:
    width: int = 64
    depth: int = 4
    collocation: int = 307          # physics points in the domain (Hammersley), ~1 per day
    adam_steps: int = 80000         # convergence check: the PINN settles by ~80k
    learning_rate: float = 1e-3
    lr_decay: float = 0.1           # lr factor per 10,000 steps, applied every step: 1e-3 -> 1e-5
    lr_decay_steps: int = 20000     # the decay stops here; the rate then stays at 1e-5


class TorchRateTable:
    """ladder.RateTable evaluated on torch tensors (same interpolation, exact jumps)."""

    def __init__(self, table, dtype=torch.float32):
        self.times = torch.as_tensor(table.times, dtype=dtype)
        self.values = torch.as_tensor(table.values, dtype=dtype)

    def __call__(self, t):
        """t: (m,) tensor -> (m, n_channels)."""
        i = torch.clamp(torch.searchsorted(self.times, t, right=True) - 1, 0, len(self.times) - 2)
        t0, t1 = self.times[i], self.times[i + 1]
        w = torch.clamp((t - t0) / (t1 - t0), 0, 1)[:, None]
        return (1 - w) * self.values[i] + w * self.values[i + 1]


class TorchStepRates(torch.nn.Module):
    """Learnable step-function rates (real data): published value * exp(z @ tie), z = 0 at start."""

    def __init__(self, parameters, dtype=torch.float32):
        super().__init__()
        self.register_buffer("starts", torch.as_tensor(parameters.starts, dtype=dtype))
        self.register_buffer("base", torch.as_tensor(parameters.base, dtype=dtype))
        self.register_buffer("tie", torch.as_tensor(parameters.tie, dtype=dtype))
        self.z = torch.nn.Parameter(torch.zeros(parameters.n_parameters, dtype=dtype))

    def values(self):
        return self.base * torch.exp((self.z @ self.tie).reshape(self.base.shape))

    def forward(self, t):
        """t: (m,) tensor -> (m, 17)."""
        i = torch.clamp(torch.searchsorted(self.starts, t, right=True) - 1, 0, len(self.starts) - 1)
        return self.values()[i]


def physics_residual(rung, rates, offset, scale, t_start, length):
    """Residuals in scaled variables: du_j/dtau / length - f_j(x, t) / scale_j."""
    def residual(tau, u, du_dtau):
        t = t_start + length * tau[:, 0].detach()
        k = rates(t)
        x = [offset[j] + u[:, j:j + 1] * scale[j] for j in range(rung.size)]
        f = rung.rhs(x, [k[:, c:c + 1] for c in range(len(rung.channels))])
        return [du_dtau[j] / length - f[j] / scale[j] for j in range(rung.size)]
    return residual


class RungProblem(BasePDE):
    """One rung on [t_start, t_end]. `table`: known rates (ladder.RateTable) or learned
    ones (TorchStepRates). Optional `observations.components` and `.anchors` select the
    observed compartments and add extra data terms."""

    def __init__(self, rung, table, observations, domain, collocation):
        super().__init__()
        t_start, t_end = domain
        length = t_end - t_start
        offset = [float(o) for o in observations.offset]
        scale = [float(s) for s in observations.scale]
        components = list(getattr(observations, "components", range(rung.size)))
        rates = table if isinstance(table, torch.nn.Module) else TorchRateTable(table)
        residual = physics_residual(rung, rates, offset, scale, t_start, length)

        self.output_config = [{"name": c} for c in rung.compartments]
        self.bbox = [0.0, 1.0]
        self.geom = dde.geometry.Interval(0.0, 1.0)
        self.pde = lambda tau, u: residual(
            tau, u, [dde.grad.jacobian(u, tau, i=j, j=0) for j in range(rung.size)])
        self.set_pdeloss(names=[f"physics_{c}" for c in rung.compartments])

        # one point set for all compartments (faster than one per compartment); its
        # weight = number of compartments gives the sum of per-compartment MSEs
        tau_obs = ((observations.times - t_start) / length)[:, None]
        self.add_bcs([{"type": "pointset", "name": "data", "points": tau_obs,
                       "values": ((observations.values - np.array(offset)[components])
                                  / np.array(scale)[components]),
                       "component": components}])
        anchors = list(getattr(observations, "anchors", ()))
        for name, times, values, anchor_components in anchors:
            c = list(anchor_components)
            self.add_bcs([{"type": "pointset", "name": name,
                           "points": ((np.asarray(times) - t_start) / length)[:, None],
                           "values": ((np.asarray(values) - np.array(offset)[c])
                                      / np.array(scale)[c]),
                           "component": c}])
        # an empty test set gives a NaN loss, which stops DeepXDE
        self.training_points(domain=collocation, boundary=0, test=_TEST_POINTS)
        self.offset, self.scale = np.array(offset), np.array(scale)
        self.domain = (t_start, t_end)
        self.n_observed = len(components)
        self.data_weights = [float(len(components))] + [float(len(a[3])) for a in anchors]


@dataclass
class Setup:
    problem: RungProblem
    model: object                 # deepxde Model
    weights: np.ndarray           # loss weights: one per physics term, then the data term


def build(arm, rung, table, observations, domain, init_seed, settings) -> Setup:
    """Problem, network and loss weights; the seed gives every arm the same initialisation."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    dde.config.set_random_seed(init_seed)
    problem = RungProblem(rung, table, observations, domain, settings.collocation)
    net = dde.nn.FNN([1] + [settings.width] * settings.depth + [rung.size],
                     "tanh", "Glorot normal").float()
    model = problem.create_model(net)
    physics_weight = 0.0 if arm == "mlp" else 1.0
    weights = np.array([physics_weight] * problem.num_pde + problem.data_weights)
    return Setup(problem, model, weights)


@dataclass
class TrainingResult:
    arm: str
    times: np.ndarray             # (n,) evaluation times
    prediction: np.ndarray        # (n, size) fractions of N (unscaled)
    weights: np.ndarray           # final loss weights (LRA: the last computed ones)
    final_losses: np.ndarray      # unweighted training loss per term at the end
    seconds: float
    finite: bool
    history: list                 # [(step, prediction at eval_times, loss weights)] if eval_every is set


class _StepEveryBatch(dde.callbacks.Callback):
    """Steps a learning-rate schedule once per Adam step, for the first `steps` steps."""

    def __init__(self, schedule, steps):
        super().__init__()
        self.schedule = schedule
        self.remaining = steps

    def on_batch_end(self):
        if self.remaining > 0:
            self.schedule.step()
            self.remaining -= 1


def train(arm, rung, table, observations, domain, init_seed, settings, eval_times,
          eval_every=None) -> TrainingResult:
    """Train one arm with Adam; optionally record predictions every `eval_every` steps."""
    setup = build(arm, rung, table, observations, domain, init_seed, settings)
    model, net, weights = setup.model, setup.model.net, setup.weights
    t_start, t_end = setup.problem.domain
    tau = ((np.asarray(eval_times, float) - t_start) / (t_end - t_start))[:, None]

    def predict():
        return model.predict(tau.astype(np.float32)) * setup.problem.scale + setup.problem.offset

    learned = list(table.parameters()) if isinstance(table, torch.nn.Module) else []
    adam = torch.optim.Adam(list(net.parameters()) + learned, lr=settings.learning_rate)
    # LRA updates `weights` in place
    optimizer = LR_Adaptor(adam, weights, setup.problem.num_pde) if arm == "lra" else adam
    callbacks = []
    if settings.lr_decay != 1.0:
        schedule = torch.optim.lr_scheduler.ExponentialLR(adam, settings.lr_decay ** 1e-4)
        callbacks.append(_StepEveryBatch(schedule, settings.lr_decay_steps))
    # chunks of eval_every steps; same result as one call (tested)
    chunk = eval_every or settings.adam_steps
    marks = list(range(chunk, settings.adam_steps, chunk)) + [settings.adam_steps]
    history, start, done = [], time.time(), 0
    with contextlib.redirect_stdout(io.StringIO()):
        model.compile(optimizer, loss_weights=weights)
        for mark in marks:
            model.train(iterations=mark - done, display_every=mark - done, callbacks=callbacks)
            done = mark
            if eval_every:
                history.append((done, predict(), weights.copy()))
    seconds = time.time() - start

    prediction = predict()
    return TrainingResult(arm, np.asarray(eval_times, float), prediction, weights.copy(),
                          np.asarray(model.train_state.loss_train, float), seconds,
                          bool(np.isfinite(prediction).all()), history)
