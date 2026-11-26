"""The pinned environment and the vendored PINNacle code load as tested in tool selection."""

import hashlib
from pathlib import Path

import numpy as np
import scipy
import torch

from epibench.pinnacle import VENDOR_DIR, BasePDE, dde


def test_pinned_versions():
    assert np.__version__ == "1.26.4"
    assert scipy.__version__ == "1.17.1"
    assert torch.__version__.split("+")[0] == "2.14.0"


def test_deepxde_is_the_vendored_copy_on_pytorch():
    assert dde.__version__ == "1.8.1"
    assert dde.backend.backend_name == "pytorch"
    assert VENDOR_DIR in Path(dde.__file__).resolve().parents


def test_vendored_files_unchanged():
    """Every vendored file still matches the checksum recorded when it was copied."""
    for line in (VENDOR_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        actual = hashlib.sha256((VENDOR_DIR / name).read_bytes()).hexdigest()
        assert actual == expected, f"vendored file modified: {name}"


def test_basepde_builds_and_trains_a_tiny_ode_model():
    """y' = -y with one data point builds and trains on the pytorch backend."""

    class Decay(BasePDE):
        def __init__(self):
            super().__init__()
            self.output_config = [{"name": "y"}]
            self.bbox = [0.0, 1.0]
            self.geom = dde.geometry.Interval(0.0, 1.0)
            self.pde = lambda x, y: [dde.grad.jacobian(y, x, i=0, j=0) + y]
            self.set_pdeloss(names=["res_y"])
            self.add_bcs([{"type": "pointset", "name": "data", "points": np.zeros((1, 1)),
                           "values": np.ones((1, 1)), "component": 0}])
            self.training_points(domain=16, boundary=0, test=16)

    dde.config.set_random_seed(0)
    net = dde.nn.FNN([1, 8, 1], "tanh", "Glorot normal").float()
    model = Decay().create_model(net)
    model.compile(torch.optim.Adam(net.parameters(), 1e-3), loss_weights=[1.0, 1.0])
    model.train(iterations=1, display_every=1)
    assert np.isfinite(model.predict(np.array([[0.5]], dtype=np.float32))).all()
