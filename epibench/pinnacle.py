"""Single entry point to the vendored PINNacle / DeepXDE code; sets the pytorch backend
before DeepXDE is first imported."""

import os
import sys
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent.parent / "third_party" / "pinnacle"

os.environ.setdefault("DDEBACKEND", "pytorch")
if os.environ["DDEBACKEND"] != "pytorch":
    raise RuntimeError("epibench requires the DeepXDE pytorch backend (DDEBACKEND=pytorch).")
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

import deepxde as dde  # noqa: E402
from src.optimizer import LR_Adaptor  # noqa: E402
from src.pde.baseclass import BasePDE  # noqa: E402

__all__ = ["dde", "BasePDE", "LR_Adaptor", "VENDOR_DIR"]
