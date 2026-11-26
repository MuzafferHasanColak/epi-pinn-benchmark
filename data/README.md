# Data files

## `giordano2021_rates.csv`

The 17 SIDARTHE rates of Giordano et al. (2021), *Modeling vaccination rollouts,
SARS-CoV-2 variants and the requirement for non-pharmaceutical interventions in Italy*,
Nature Medicine 27:993–998, https://doi.org/10.1038/s41591-021-01334-5 — the 32
piecewise-constant intervals fitted to the Italian data (24 Feb 2020 – 26 Mar 2021).

- `start_day`: first day of the interval in the authors' numbering (day 1 = 24 Feb
  2020); each row holds until the next row's `start_day`.
- Rates in 1/day. `xi` is the ward → healed rate (printed as χ in the paper's table,
  `csi` in the code); `tau1` / `tau2` are deaths from the ward / ICU.
- Transcribed from the authors' code (`SIDARTHE-V/load_parameters.m`; α from
  `load_scenario.m`, where it is stored as 0.998 × a list), from
  https://giuliagiordano.dii.unitn.it/docs/papers/VaccineVariantsCode.zip — the code
  that produced their figures.
- The paper's printed table differs from the code in some entries. Within the
  benchmark period (intervals 0–21, days 1–307): τ₁ in intervals 18, 20, 21 (the
  printed list is shifted by one position), ξ in interval 21, and σ in intervals 18
  and 19 (swapped). Later intervals: α (30), ε (23, 25–28), τ₁ (22), λ (27), ξ (22,
  25–28, 30, 31). The code values are the authors' actual values: they reproduce the
  paper's published R₀ for all 32 intervals to within 5·10⁻⁵ (checked in
  `tests/test_sidarthe.py`), so the differences are typos in the printed table.
- The authors simulate these rates with a one-day explicit Euler step, so they are
  not the rates of the continuous ODE; the benchmark uses them only as the starting
  point of a refit.

## `sidarthe_refit.json`

The benchmark's SIDARTHE ground-truth parameters, produced by `python -m
epibench.refit`: the rates above refitted as a continuous ODE to
the Italian data of 24 Feb – 26 Dec 2020, plus the start state and fit diagnostics.
Regenerate it only deliberately — every synthetic ground truth derives from it.

## `cache/` (not version-controlled)

`dpc-covid19-ita-andamento-nazionale.csv`: Italian Civil Protection national data
(https://github.com/pcm-dpc/COVID-19, CC-BY-4.0), pinned to commit `fc82987` and
checked by SHA-256 (`epibench/italy.py`). Download with `python -m epibench.italy`.
