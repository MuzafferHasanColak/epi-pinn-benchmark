# epi-pinn-benchmark

Benchmark of how a physics-informed neural network (PINN)
compares with an identical MLP trained without the physics loss, depending on

- the amount of training data (reporting interval Δ), and
- model complexity: six nested COVID-19 compartmental models cut out of SIDARTHE
  (3–8 compartments).

The synthetic experiments use data with a known ground truth. A real-data case study
(Italy, Feb 2020 – Feb 2021) adds a 60-day forecast and a classical least-squares fit as
a third method.

## Code

| Path | Contents |
|---|---|
| `epibench/sidarthe.py` | SIDARTHE equations, step-function rates, ODE solver |
| `epibench/ladder.py` | the six nested models (exact merging of compartments) and their ground truth |
| `epibench/refit.py` | refit of the published SIDARTHE rates as a continuous ODE → `data/sidarthe_refit.json` |
| `epibench/observations.py` | synthetic observations: sampling times, noise, scaling |
| `epibench/config.py` | settings of the synthetic sweep |
| `epibench/pinn.py` | the networks (MLP, PINN) on top of PINNacle / DeepXDE |
| `epibench/pinnacle.py` | the only entry point to the vendored PINNacle code |
| `epibench/realdata.py` | real-data case study: Italian reports, learnable rates, classical fit, scoring |
| `epibench/italy.py` | download and loader of the Italian data |
| `epibench/metrics.py` | error metrics (RMSE, MAE, relative error, E_L2, E_L∞) |
| `epibench/stats.py` | paired PINN–MLP comparisons: gap, sign test, bootstrap, Holm correction |
| `epibench/runner.py` | runs experiments in parallel and saves every prediction |
| `experiments/` | the two sweeps: `reconstruction.py` (synthetic), `real_data.py` (Italy) |
| `analysis/` | tables (`synthetic.py`, `real_data.py`) and figures (`figures.py`) |
| `checks/` | one-off checks behind design decisions (network, learning rate, step budget, learned rates) |
| `tests/` | pytest suite |
| `data/` | input files with provenance (`data/README.md`) |
| `third_party/pinnacle/` | PINNacle, vendored unmodified |

## Running

Python 3.12, CPU only. From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m epibench.italy                          # download the Italian data
.venv/bin/python -m pytest                                  # tests

.venv/bin/python experiments/reconstruction.py [workers]    # synthetic sweep, 720 runs
.venv/bin/python experiments/real_data.py [workers]         # real data, 105 runs
.venv/bin/python analysis/synthetic.py                      # tables -> results/analysis/
.venv/bin/python analysis/real_data.py
.venv/bin/python analysis/figures.py                        # figures -> results/figures/
```

`[workers]` is the number of parallel processes. On a 16-thread desktop the synthetic
sweep takes about 8 h and the real-data sweep about 2 h; an interrupted sweep resumes
when restarted. Results go to `results/`, which is not in git.

## Data and third-party code

- Italian Civil Protection COVID-19 data,
  [pcm-dpc/COVID-19](https://github.com/pcm-dpc/COVID-19) (CC-BY-4.0), downloaded at a
  pinned version, not redistributed.
- SIDARTHE rates of Giordano et al. (2021), *Nature Medicine* 27:993–998, taken from the
  authors' code (`data/README.md`).
- PINNacle (MIT) with its bundled DeepXDE 1.8.1 (LGPL-2.1) in `third_party/pinnacle/`.
