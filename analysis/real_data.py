"""Tables of the real-data case study (results/real_data_80k_v2/) -> results/analysis/real_data/.

PINN vs MLP: pairs matched on seed (see epibench.stats). The classical fit is one
deterministic run per delta, so a network is compared with it without a test.

Usage: .venv/bin/python analysis/real_data.py
"""

import csv

import numpy as np

from epibench import config, realdata, runner, sidarthe, stats
from epibench.paths import RESULTS_DIR

EXPERIMENT = "real_data_80k_v2"
FIRST_RUN = "real_data_80k"            # optional: compared only if present
BUDGETS = (20000, 40000, 60000, 80000)
SEEDS = config.SEEDS
PARTS = {"reconstruction": [d for d in realdata.DELTAS if d > 1], "forecast": list(realdata.DELTAS)}
COMPARISONS = (("pinn", "mlp"), ("pinn", "classical"), ("mlp", "classical"))
FIRST_WAVE = 150                       # days 1-150: the first wave, up to the summer trough
OUT = RESULTS_DIR / "analysis" / "real_data"


def load(experiment=EXPERIMENT):
    """{(arm, delta, seed, step): {part: scores}}; the classical fit under every seed and step."""
    out = {}
    for row in runner.load_metrics(experiment):
        if row["arm"] == "classical":
            for s in SEEDS:
                for step in BUDGETS:
                    out[("classical", row["delta"], s, step)] = row
        else:
            for step, scores in row["checkpoints"].items():
                out[(row["arm"], row["delta"], row["seed"], int(step))] = scores
    return out


def errors(R, arm, delta, step, part):
    return np.array([R[(arm, delta, s, step)][part]["e_l2"] for s in SEEDS])


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return rows


def by_delta(R):
    """PINN/MLP: gap, interval, sign test with Holm. Network vs classical: gap, range, wins."""
    rows = []
    for part, deltas in PARTS.items():
        for step in BUDGETS:
            for a, b in COMPARISONS:
                first = [errors(R, a, d, step, part) for d in deltas]
                second = [errors(R, b, d, step, part) for d in deltas]
                if b == "classical":
                    for d, x, y in zip(deltas, first, second):
                        r = x / y
                        rows.append([part, step, f"{a}/{b}", d, np.median(x), np.median(y), stats.gap(r),
                                     r.min(), r.max(), "min-max over seeds", int((x < y).sum()), "", "", ""])
                    continue
                results = [stats.paired(x, y) for x, y in zip(first, second)]
                for d, x, y, c, h in zip(deltas, first, second, results, stats.holm([c.p for c in results])):
                    rows.append([part, step, f"{a}/{b}", d, np.median(x), np.median(y), c.ratio, c.low, c.high,
                                 "order statistics 97.9 %", c.wins, c.p, h, c.equivalent])
    return write("by_delta", ["part", "steps", "comparison", "delta", "first_median", "second_median",
                              "ratio", "ratio_low", "ratio_high", "interval", "first_wins_of_10", "p_sign",
                              "p_holm", "equivalent_10pct"], rows)


def series(R, step=80000):
    rows = []
    for part, deltas in PARTS.items():
        for d in deltas:
            for name in realdata.OBSERVED:
                rows.append([part, d, name] + [np.median([R[(arm, d, s, step)][part]["series"][name]["rel_err"]
                                                          for s in SEEDS]) for arm in ("mlp", "pinn", "classical")])
    return write("series", ["part", "delta", "series", "mlp_rel_err_median", "pinn_rel_err_median",
                            "classical_rel_err_median"], rows)


def first_run(R, step=80000):
    """The PINN against the first run (coarse I/A scaling), same seed."""
    R1 = load(FIRST_RUN)
    rows = []
    for part, deltas in PARTS.items():
        for d in deltas:
            ratio = errors(R, "pinn", d, step, part) / errors(R1, "pinn", d, step, part)
            p1, m1 = errors(R1, "pinn", d, step, part), errors(R1, "mlp", d, step, part)
            rows.append([part, d, stats.gap(ratio), int((ratio < 1).sum()), stats.gap(p1 / m1), int((p1 < m1).sum()),
                         bool(np.allclose(m1, errors(R, "mlp", d, step, part)))])
    return write("pinn_vs_first_run", ["part", "delta", "median_ratio", "improved_of_10", "first_run_pinn_mlp_gap",
                                       "first_run_pinn_wins_of_10", "mlp_identical"], rows)


def hidden(experiment=EXPERIMENT, name="pinn_hidden"):
    """The PINN's undetected I and A (people) at the end of the window."""
    rows = []
    for d in realdata.DELTAS:
        for s in SEEDS:
            x = np.load(RESULTS_DIR / experiment / "predictions" / f"delta{d}_seed{s}_pinn.npz")["prediction"]
            x = x.astype(float) * realdata.italy.POPULATION
            end = int(realdata.RECON_END)
            rows.append([d, s, x[end, 1], x[end, 3], x[:end + 1, 3].min()])
    return write(name, ["delta", "seed", "I_26_dec", "A_26_dec", "lowest_A_in_window"], rows)


def _pred(key):
    return np.load(RESULTS_DIR / EXPERIMENT / "predictions" / f"{key}.npz")


def negatives():
    """Runs with values below -1 person per method and compartment, and where (80k)."""
    rows = []
    end = int(realdata.RECON_END)
    for method in ("pinn", "mlp", "classical"):
        keys = ([f"delta{d}_seed{s}_{method}" for d in realdata.DELTAS for s in SEEDS] if method != "classical"
                else [f"delta{d}_classical" for d in realdata.DELTAS])
        for j, name in enumerate(realdata.MODEL.compartments):
            count = {"before": 0, "window": 0, "forecast": 0, "scored": 0}
            deepest, deepest_scored, ndays = 0.0, 0.0, []
            for key in keys:
                z = _pred(key)
                x, rt = z["prediction"][:, j].astype(float) * realdata.italy.POPULATION, z["report_times"].astype(int)
                day = np.arange(len(x))
                neg = x < -1
                held_out = (day > rt.min()) & (day < rt.max()) & ~np.isin(day, rt)
                scored = (held_out | (day > end)) if j in realdata.MODEL.observed else np.zeros_like(neg)
                for part, m in (("before", day < rt.min()), ("window", (day >= rt.min()) & (day <= end)),
                                ("forecast", day > end), ("scored", scored)):
                    count[part] += bool((neg & m).any())
                deepest = min(deepest, float(np.nanmin(x)))
                if (neg & scored).any():
                    deepest_scored = min(deepest_scored, float(x[neg & scored].min()))
                ndays.append(int((neg & (day >= rt.min()) & (day <= end)).sum()))
            rows.append([method, name, len(keys), count["before"], count["window"], count["forecast"],
                         count["scored"], deepest, deepest_scored, float(np.median([n for n in ndays if n] or [0]))])
    return write("negatives", ["method", "compartment", "runs", "negative_before_first_report",
                               "negative_in_window", "negative_in_forecast", "negative_on_scored_day",
                               "deepest_people", "deepest_on_scored_day_people",
                               "median_negative_days_in_window"], rows)


def negative_i_mechanism():
    """Why the PINN's I goes negative: learned rates, net growth rate of I and the
    residual of its equation on the negative days (80k), with the classical fit's rates."""
    ix = {r: i for i, r in enumerate(sidarthe.RATES)}
    per_run, fit = [], {"alpha": [], "epsilon": []}
    for d in realdata.DELTAS:
        c = _pred(f"delta{d}_classical")
        for s in SEEDS:
            z = _pred(f"delta{d}_seed{s}_pinn")
            x, rates, starts = z["prediction"].astype(float), z["rates"].astype(float), z["rate_starts"]
            S, I, D, A, R = (x[:, j] for j in range(5))
            days = np.arange(1, int(realdata.RECON_END))
            days = days[I[days] * realdata.italy.POPULATION < -1]
            if not len(days):
                continue
            p = {r: rates[np.searchsorted(starts, days, side="right") - 1, i] for r, i in ix.items()}
            inflow = S[days] * (p["beta"] * D[days] + p["gamma"] * A[days] + p["delta"] * R[days])
            out = p["epsilon"] + p["zeta"] + p["lambda"]
            residual = (I[days + 1] - I[days - 1]) / 2 - (S[days] * p["alpha"] * I[days] + inflow - out * I[days])
            per_run.append([np.median(p["epsilon"]), np.median(p["alpha"]), np.median(S[days] * p["alpha"] - out),
                            np.median(np.abs(residual) / np.abs(inflow))])
            k = np.searchsorted(c["rate_starts"], days, side="right") - 1
            for r in fit:
                fit[r].append(np.median(c["rates"][k, ix[r]]))
    v = np.median(np.array(per_run), axis=0)
    rows = [["pinn", len(per_run), *v], ["classical", "", float(np.median(fit["epsilon"])),
                                          float(np.median(fit["alpha"])), "", ""]]
    return write("negative_i_mechanism", ["method", "runs_with_negative_I", "epsilon", "alpha",
                                          "net_growth_of_I", "residual_of_I_vs_inflow"], rows)


def trajectory_facts():
    """Values behind the trajectory figures (peak of the first wave, last day)."""
    rows = []
    for d in realdata.DELTAS:
        reported = np.load(RESULTS_DIR / EXPERIMENT / "predictions" / f"delta{d}_classical.npz")["reported"]
        reported = reported.astype(float)
        lo, hi = reported.min(axis=0), reported.max(axis=0)
        scale = lambda x: (x - lo) / (hi - lo)  # noqa: E731
        keys = {"mlp": [f"delta{d}_seed{s}_mlp" for s in SEEDS], "pinn": [f"delta{d}_seed{s}_pinn" for s in SEEDS],
                "classical": [f"delta{d}_classical"]}
        for method, names in keys.items():
            runs = [scale(np.load(RESULTS_DIR / EXPERIMENT / "predictions" / f"{n}.npz")["prediction"]
                          [:, list(realdata.MODEL.observed)].astype(float)) for n in names]
            for j, series_name in enumerate(realdata.OBSERVED):
                peak = [np.nanmax(x[:FIRST_WAVE, j]) for x in runs]     # the classical fit starts at its first report
                end = [x[-1, j] for x in runs]
                rows.append([d, method, series_name, min(peak), max(peak), np.max(scale(reported)[:FIRST_WAVE, j]),
                             min(end), max(end), scale(reported)[-1, j]])
    return write("trajectory_facts", ["delta", "method", "series", "first_wave_peak_min", "first_wave_peak_max",
                                      "reported_first_wave_peak", "last_day_min", "last_day_max",
                                      "reported_last_day"], rows)


def _fmt_p(p):
    return f"{p:.0e}" if p < 0.001 else f"{p:.3f}"


def _hidden_table(hidden_rows):
    """Per delta: median (min–max) over the seeds, and the runs with A < 0 on 26 Dec."""
    lines = ["| Δ | I on 26 Dec | A on 26 Dec | lowest A in window | A < 0 on 26 Dec |", "|---|---|---|---|---|"]
    for d in realdata.DELTAS:
        rs = [r for r in hidden_rows if r[0] == d]
        cols = [[r[j] for r in rs] for j in (2, 3, 4)]
        lines.append(f"| {d} | " + " | ".join(f"{np.median(c):,.0f} ({min(c):,.0f} … {max(c):,.0f})" for c in cols)
                     + f" | {sum(r[3] < 0 for r in rs)}/10 |")
    return lines


def summary(rows, series_rows, first_rows, hidden_rows, first_hidden_rows, facts_rows, neg_rows, mech_rows):
    lines = ["# Real-data case study — analysis tables (generated by analysis/real_data.py)", ""]
    lines += ["All seeds see the same reports (one grid per Δ, one forecast window) and differ only in their",
              "initial weights: intervals and tests cover variation over initialisations, not over data.", ""]
    for part, deltas in PARTS.items():
        lines += [f"## {part.capitalize()}: median E_L2 (fractions of N) and gaps at 80k", "",
                  "PINN/MLP: gap [order-statistic interval, 97.9 %], PINN wins of 10, Holm p (sign test); ≈ : interval",
                  "within 10 % of 1. Network/classical: gap (min–max of the ratio over the 10 seeds), network wins",
                  "of 10; no test (the classical fit is one deterministic value).", "",
                  "| Δ | MLP | PINN | classical | PINN/MLP | PINN/classical | MLP/classical |",
                  "|---|---|---|---|---|---|---|"]
        for d in deltas:
            get = {comp: next(r for r in rows if r[0] == part and r[1] == 80000 and r[2] == comp and r[3] == d)
                   for comp in ("pinn/mlp", "pinn/classical", "mlp/classical")}
            med = {"pinn": get["pinn/mlp"][4], "mlp": get["pinn/mlp"][5], "classical": get["pinn/classical"][5]}
            pm = get["pinn/mlp"]
            cells_ = [f"{pm[6]:.2f} [{pm[7]:.2f}–{pm[8]:.2f}], {pm[10]}, {_fmt_p(pm[12])}" + (" ≈" if pm[13] else "")]
            cells_ += [f"{r[6]:.2f} ({r[7]:.2f}–{r[8]:.2f}), {r[10]}" for r in (get["pinn/classical"], get["mlp/classical"])]
            lines.append(f"| {d} | {med['mlp']:.2e} | {med['pinn']:.2e} | {med['classical']:.2e} | " + " | ".join(cells_) + " |")
        lines += ["", f"PINN/MLP over training ({part}): gap at 20k / 40k / 60k / 80k", "",
                  "| Δ | gaps |", "|---|---|"]
        for d in deltas:
            lines.append(f"| {d} | " + " / ".join(
                f"{next(r[6] for r in rows if r[0] == part and r[1] == s and r[2] == 'pinn/mlp' and r[3] == d):.2f}"
                for s in BUDGETS) + " |")
        lines.append("")
    lines += ["## Per series at 80k: median RelErr % (MLP / PINN / classical)", "",
              "| part | Δ | " + " | ".join(realdata.OBSERVED) + " |", "|---|---|" + "---|" * len(realdata.OBSERVED)]
    for part, deltas in PARTS.items():
        for d in deltas:
            rs = [next(r for r in series_rows if r[0] == part and r[1] == d and r[2] == n) for n in realdata.OBSERVED]
            lines.append(f"| {part} | {d} | " + " | ".join(f"{r[3]:.1f} / {r[4]:.1f} / {r[5]:.1f}" for r in rs) + " |")
    if first_rows is not None:
        lines += ["", "## PINN: this run / first run (coarse I/A scaling), same seed, 80k", "",
                  "Ratio: gap of this run's PINN error over the first run's, and the seeds improved of 10. First run:",
                  "PINN/MLP gap and PINN wins of 10 within the first run. MLP identical: the MLP's errors are the same",
                  "in both runs.", "",
                  "| part | Δ | ratio | improved | first run PINN/MLP | first run PINN wins | MLP identical |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]} | {r[4]:.2f} | {r[5]} | {'yes' if r[6] else 'no'} |"
                  for r in first_rows]
    lines += ["", "## PINN's undetected compartments (people, median (min … max) over seeds)", ""]
    lines += _hidden_table(hidden_rows)
    if first_hidden_rows is not None:
        lines += ["", "First run (coarse I/A scaling):", ""] + _hidden_table(first_hidden_rows)
    lines += ["", "## Trajectory figures at 80k: series scaled to [0, 1] by their range in the daily reports", "",
              f"First-wave peak: largest value over days 1–{FIRST_WAVE}; last day: day 367. Networks: min–max over",
              "the seeds; reports: the reported value.", "",
              "| Δ | series | MLP peak | PINN peak | classical peak | reported peak | MLP last | PINN last | "
              "classical last | reported last |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d in realdata.DELTAS:
        for n in realdata.OBSERVED:
            f = {m: next(r for r in facts_rows if r[0] == d and r[1] == m and r[2] == n) for m in ("mlp", "pinn", "classical")}
            rng = lambda lo, hi: f"{lo:.2f}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}–{hi:.2f}"  # noqa: E731
            lines.append(f"| {d} | {n} | " + " | ".join(rng(f[m][3], f[m][4]) for m in f) + f" | {f['mlp'][5]:.2f} | "
                         + " | ".join(rng(f[m][6], f[m][7]) for m in f) + f" | {f['mlp'][8]:.2f} |")
    lines += ["", "## Negative predictions at 80k (people; descriptive)", "",
              "Runs with a value below −1 person: before the first report, in the reconstruction window (first",
              "report to day 307), in the forecast, and on a scored day (reported series only). Days: median",
              "number of negative days in the window over the runs concerned. The MLP's I and A enter neither",
              "its data term nor any physics term.", "",
              "| method | compartment | runs | before | window | forecast | scored day | deepest | deepest scored | days |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]:,.0f} | {r[8]:,.0f} | {r[9]:.0f} |"
              for r in neg_rows if r[3] or r[4] or r[5]]
    p, c = mech_rows
    lines += ["", "## Why the PINN's I goes negative (days with I < −1 person, median over days, then runs)", "",
              f"PINN ({p[1]} runs): learned ε {p[2]:.3f}, α {p[3]:.3f} per day; net growth of I "
              f"S·α − (ε + ζ + λ) = {p[4]:+.3f} per day; |residual of I's equation| / inflow from D, A, R = {p[5]:.2f}.",
              f"Classical fit on the same days: ε {c[2]:.3f}, α {c[3]:.3f} per day."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    R = load()
    has_first = (RESULTS_DIR / FIRST_RUN / "metrics.jsonl").exists()
    if not has_first:
        print(f"results/{FIRST_RUN}/ not found: skipping the comparison with the first run")
    summary(by_delta(R), series(R), first_run(R) if has_first else None, hidden(),
            hidden(FIRST_RUN, "pinn_hidden_first_run") if has_first else None,
            trajectory_facts(), negatives(), negative_i_mechanism())
    print(f"tables in {OUT}")
