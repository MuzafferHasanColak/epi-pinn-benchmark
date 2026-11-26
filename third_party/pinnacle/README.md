# Vendored PINNacle code

Unmodified copy of the parts of PINNacle this benchmark uses.

- Source: https://github.com/i207M/PINNacle
- Commit: `6f8d69c9c84c41d19644e4ceebdc64c4a11d3adf` (2026-07-24)
- License: MIT, see `LICENSE` (applies to PINNacle).

| Path | What it is |
|---|---|
| `deepxde/` | DeepXDE 1.8.1 as bundled and patched by PINNacle (adds the `closure(skip_backward)` and `opt.losses` hooks that PINNacle's optimizers need). DeepXDE itself is licensed under LGPL-2.1: https://github.com/lululxvi/deepxde/blob/master/LICENSE |
| `src/pde/baseclass.py` | `BasePDE`: problem definition (residuals, point-set data terms). |
| `src/optimizer/` | `LR_Adaptor` (learning rate annealing loss weighting); the other optimizers (`LR_Adaptor_NTK`, `Adam_LBFGS`, `MultiAdam`) are kept but unused. |

Why vendored instead of a git submodule: PINNacle is not a pip package and its
repository is ~1 GB (reference datasets); the benchmark needs ~0.8 MB of it. Copying
the files pins the exact code that was tested (tool_tests/pinnacle in the thesis
folder). The files are byte-identical to the commit above; do not edit them — wrap
behaviour in `epibench` instead.

`src/__init__.py` is deliberately not copied: it imports PINNacle modules this
benchmark does not use. `src` works as a namespace package without it.
