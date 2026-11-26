"""Tables of the synthetic sweep (results/reconstruction_80k/) -> results/analysis/synthetic/.

Pairs are matched on seed, and the seed is the independent unit (see epibench.stats).

Usage: .venv/bin/python analysis/synthetic.py
"""

import csv
from functools import lru_cache

import numpy as np

from epibench import config, italy, ladder, runner, stats
from epibench.paths import RESULTS_DIR

EXPERIMENT = "reconstruction_80k"
FIRST_SWEEP = "reconstruction"                 # 20k steps, with the LRA arm; optional
BUDGETS = (20000, 40000, 60000, 80000)
RUNGS, DELTAS, SEEDS = sorted(ladder.RUNGS), config.DELTAS, config.SEEDS
CLUSTERS = np.tile(SEEDS, len(RUNGS))           # seed of each pooled pair (rung-major order)
LADDER = RUNGS[-1] - RUNGS[0]                    # 5 compartments from rung 3 to rung 8
METRICS = ("e_l2", "e_linf", "mean_rel_err")
N = italy.POPULATION                             # people per unit, for the tables in people
OUT = RESULTS_DIR / "analysis" / "synthetic"


def load():
    """{(rung, delta, seed, arm, step): {"e_l2", "e_linf", "mean_rel_err", "rel_err": {c: %}}}"""
    out = {}
    for row in runner.load_metrics(EXPERIMENT):
        for step, c in row["checkpoints"].items():
            rel = {name: m["rel_err"] for name, m in c["compartments"].items()}
            out[(row["rung"], row["delta"], row["seed"], row["arm"], int(step))] = {
                "e_l2": c["e_l2"], "e_linf": c["e_linf"],
                "mean_rel_err": float(np.mean(list(rel.values()))), "rel_err": rel}
    return out


def errors(R, arm, step, metric, rungs=RUNGS, deltas=DELTAS):
    return np.array([R[(k, d, s, arm, step)][metric] for k in rungs for d in deltas for s in SEEDS])


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return rows


def saved(k, d, s, arm):
    """A run's saved daily prediction (at 80k), ground truth and reports."""
    return np.load(RESULTS_DIR / EXPERIMENT / "predictions" / f"rung{k}_delta{d}_seed{s}_{arm}.npz")


def cells(R):
    rows = []
    for step in BUDGETS:
        for k in RUNGS:
            for d in DELTAS:
                p, m = errors(R, "pinn", step, "e_l2", [k], [d]), errors(R, "mlp", step, "e_l2", [k], [d])
                c = stats.paired(p, m)
                rows.append([k, d, step, np.median(m), np.median(p), c.ratio, c.low, c.high, c.wins, c.p])
    return write("cells", ["rung", "delta", "steps", "mlp_median", "pinn_median", "ratio", "ratio_low",
                           "ratio_high", "pinn_wins_of_10", "p_sign_uncorrected"], rows)


def pooled(R):
    """Per delta: gap with cluster bootstrap and sign-flip test, and each arm's errors."""
    rows = []
    for metric in METRICS:
        for step in BUDGETS:
            p = {d: errors(R, "pinn", step, metric, deltas=[d]) for d in DELTAS}
            m = {d: errors(R, "mlp", step, metric, deltas=[d]) for d in DELTAS}
            results = [stats.clustered(p[d], m[d], CLUSTERS) for d in DELTAS]
            for d, c, h in zip(DELTAS, results, stats.holm([c.p for c in results])):
                r = p[d] / m[d]
                rows.append([metric, step, d, c.ratio, c.low, c.high, c.wins, c.p, h,
                             h < 0.05 and c.high < 1, c.equivalent, np.median(m[d]), np.median(p[d]),
                             m[d].min(), m[d].max(), p[d].min(), p[d].max(), r.min(), r.max()])
    return write("pooled_by_delta", ["metric", "steps", "delta", "ratio", "ratio_low", "ratio_high",
                                     "pinn_wins_of_60", "p", "p_holm", "pinn_better", "equivalent_10pct",
                                     "mlp_median", "pinn_median", "mlp_min", "mlp_max", "pinn_min", "pinn_max",
                                     "pair_ratio_min", "pair_ratio_max"], rows)


def log_ratio(R, step, k, d, s, metric="e_l2"):
    return np.log(R[(k, d, s, "pinn", step)][metric] / R[(k, d, s, "mlp", step)][metric])


def trends(R):
    """Gap vs delta: Spearman within rung x seed, median per seed, sign test over seeds."""
    rows = []
    for step in BUDGETS:
        units = [[log_ratio(R, step, k, d, s) for d in DELTAS] for k in RUNGS for s in SEEDS]
        t = stats.trend(np.array(DELTAS), units, CLUSTERS)
        rows.append([step, t.n, t.median, t.low, t.high, t.p])
    return write("trends", ["steps", "seeds", "median_spearman", "low", "high", "p"], rows)


def _complexity_outcome(low, high, significant):
    """factor = gap at rung 8 / gap at rung 3."""
    if 1 / stats.MARGIN <= low and high <= stats.MARGIN:
        return "no effect (within 10 %)"
    return "effect" if significant else "no consistent effect"


def complexity(R):
    """Gap vs rung: per seed, the slope of log(PINN/MLP) on the number of compartments,
    reported as the factor exp(5 * slope) from rung 3 to rung 8 (> 1: PINN advantage shrinks)."""
    rows = []
    for step in BUDGETS:
        slope = {d: stats.slopes(RUNGS, [[log_ratio(R, step, k, d, s) for k in RUNGS] for s in SEEDS])
                 for d in DELTAS}
        values = [(f"delta {d}", slope[d]) for d in DELTAS]
        values += [("all deltas", np.median([slope[d] for d in DELTAS], axis=0)),
                   ("delta 28 - delta 1", slope[DELTAS[-1]] - slope[DELTAS[0]])]
        tests = [stats.location(v) for _, v in values]
        holm = list(stats.holm([t.p for t in tests[:len(DELTAS)]])) + [None, None]
        for (name, v), t, h in zip(values, tests, holm):
            p = t.p if h is None else h
            f = [float(np.exp(LADDER * x)) for x in (t.median, t.low, t.high, v.min(), v.max())]
            rows.append([step, name, t.n, *f[:3], t.p, p, _complexity_outcome(f[1], f[2], p < 0.05), *f[3:]])
    return write("complexity", ["steps", "within", "seeds", "factor_rung8_vs_rung3", "low", "high",
                                "p", "p_holm", "outcome", "seed_min", "seed_max"], rows)


def budget_effect(R):
    """Each run's error at 40k, 60k, 80k relative to its own 20k checkpoint."""
    rows = []
    for arm in ("mlp", "pinn"):
        for d in DELTAS:
            base = errors(R, arm, 20000, "e_l2", deltas=[d])
            for step in BUDGETS[1:]:
                ratio = errors(R, arm, step, "e_l2", deltas=[d]) / base
                rows.append([arm, d, step, stats.gap(ratio), np.mean(ratio < 1)])
    return write("budget_effect", ["arm", "delta", "steps", "median_error_vs_20k", "share_improved"], rows)


def compartments(R, step=80000):
    rows = []
    for k in RUNGS:
        for c in ladder.RUNGS[k].compartments:
            for d in DELTAS:
                p = np.array([R[(k, d, s, "pinn", step)]["rel_err"][c] for s in SEEDS])
                m = np.array([R[(k, d, s, "mlp", step)]["rel_err"][c] for s in SEEDS])
                rows.append([k, c, d, step, np.median(m), np.median(p), stats.gap(p / m), int((p < m).sum())])
    return write("compartments", ["rung", "compartment", "delta", "steps", "mlp_rel_err_median",
                                  "pinn_rel_err_median", "ratio", "pinn_wins_of_10"], rows)


def edges():
    """Share of each arm's error on the days before the first and after the last report, and
    the gap over the days between them (80k)."""
    rows = []
    for d in DELTAS:
        inner, share, n_edge = {"mlp": [], "pinn": []}, {"mlp": [], "pinn": []}, []
        for k in RUNGS:
            for s in SEEDS:
                for arm in ("mlp", "pinn"):
                    z = saved(k, d, s, arm)
                    sq = np.sum((z["prediction"].astype(float) - z["truth"].astype(float)) ** 2, axis=1)
                    between = (z["times"] >= z["obs_times"].min()) & (z["times"] <= z["obs_times"].max())
                    inner[arm].append(np.sqrt(sq[between].mean()))
                    share[arm].append(sq[~between].sum() / sq.sum())
                    n_edge.append(int((~between).sum()))
        ratio = np.array(inner["pinn"]) / np.array(inner["mlp"])
        rows.append([d, int(np.median(n_edge)), np.median(share["mlp"]), np.median(share["pinn"]),
                     stats.gap(ratio), int((ratio < 1).sum())])
    return write("edges", ["delta", "edge_days", "mlp_share_on_edges", "pinn_share_on_edges",
                           "gap_between_reports", "pinn_wins_between_reports_of_60"], rows)


def error_per_day(k=8):
    """Error per day on the first and last day of the window (rung 8, 80k)."""
    rows = []
    for d in DELTAS:
        for arm in ("mlp", "pinn"):
            err = np.array([np.linalg.norm((z["prediction"] - z["truth"]).astype(float), axis=1) * N
                            for z in (saved(k, d, s, arm) for s in SEEDS)])
            med = np.median(err, axis=0)
            rows.append([k, d, arm, med[0], med[-1]])
    return write("error_per_day", ["rung", "delta", "arm", "first_day_people", "last_day_people"], rows)


def negatives():
    """Runs with a compartment below -1 % of its range, and where (80k)."""
    rows = []
    for arm in ("mlp", "pinn"):
        for d in DELTAS:
            runs, where, worst = 0, {"before": 0, "between": 0, "after": 0}, 0.0
            for k in RUNGS:
                for s in SEEDS:
                    z = saved(k, d, s, arm)
                    x, truth, t = z["prediction"].astype(float), z["truth"].astype(float), z["times"]
                    scale = truth.max(axis=0) - truth.min(axis=0)
                    below = x < -0.01 * scale
                    runs += bool(below.any())
                    worst = min(worst, float((x / scale).min()))
                    for j in np.where(below.any(axis=0))[0]:
                        days = t[below[:, j]]
                        where["before" if days.max() < z["obs_times"].min() else
                              "after" if days.min() > z["obs_times"].max() else "between"] += 1
            rows.append([arm, d, runs, where["before"], where["between"], where["after"], worst])
    return write("negatives", ["arm", "delta", "runs_below_1pct_of_range_of_60", "compartments_before_first_report",
                               "compartments_between_reports", "compartments_after_last_report",
                               "worst_share_of_range"], rows)


def median_seed(R, k, d, step=80000):
    """The seed with the (lower) median gap: the representative run of the figures."""
    r = np.array([R[(k, d, s, "pinn", step)]["e_l2"] / R[(k, d, s, "mlp", step)]["e_l2"] for s in SEEDS])
    return SEEDS[int(np.argsort(r)[(len(r) - 1) // 2])]


def representative(R, k=8):
    """Values behind the trajectory figures for the representative run (80k)."""
    rows = []
    for d in DELTAS:
        s = median_seed(R, k, d)
        for arm in ("truth", "mlp", "pinn"):
            z = saved(k, d, s, "mlp" if arm == "truth" else arm)
            truth = z["truth"].astype(float)
            lo, hi = truth.min(axis=0), truth.max(axis=0)
            x = ((truth if arm == "truth" else z["prediction"].astype(float)) - lo) / (hi - lo)
            for j, c in enumerate(ladder.RUNGS[k].compartments):
                rows.append([k, d, s, arm, c, x[0, j], x[-1, j], x[:, j].max(), z["times"][x[:, j].argmax()],
                             z["obs_times"].max()])
    return write("representative", ["rung", "delta", "seed", "arm", "compartment", "first_day", "last_day",
                                    "max", "day_of_max", "last_report_day"], rows)


@lru_cache(maxsize=1)
def _reference():
    return ladder.sidarthe_reference()


def noise_fit():
    """Distance to the noisy observations relative to the ground truth's: 1 = like the
    truth, 0 = through the points."""
    truth_cache, rows = {}, []
    by_cell = {}
    for row in runner.load_metrics(EXPERIMENT):
        saved = np.load(RESULTS_DIR / EXPERIMENT / "predictions" / f"{row['key']}.npz")
        t_obs, obs = saved["obs_times"], saved["obs_values"].astype(float)
        key = (row["rung"], row["delta"], row["seed"])
        if key not in truth_cache:
            truth_cache[key] = ladder.ground_truth(ladder.RUNGS[row["rung"]], t_obs, _reference()).states
        scale = obs.max(axis=0) - obs.min(axis=0)
        noise = np.mean(((truth_cache[key] - obs) / scale) ** 2)
        for step, pred in zip(saved["checkpoint_steps"], saved["checkpoint_predictions"].astype(float)):
            at_obs = np.column_stack([np.interp(t_obs, saved["times"], pred[:, j]) for j in range(obs.shape[1])])
            by_cell.setdefault((row["arm"], row["delta"], int(step)), []).append(
                np.mean(((at_obs - obs) / scale) ** 2) / noise)
    for (arm, d, step), values in sorted(by_cell.items()):
        rows.append([arm, d, step, np.median(values)])
    return write("noise_fit", ["arm", "delta", "steps", "median_fit_vs_noise"], rows)


def first_sweep_lra():
    """The dropped LRA arm (first sweep, 20k steps): pooled per delta."""
    E = {(r["rung"], r["delta"], r["seed"], r["arm"]): r["e_l2"] for r in runner.load_metrics(FIRST_SWEEP)}
    rows = []
    for a, b in (("lra", "mlp"), ("lra", "pinn"), ("pinn", "mlp")):
        results = [stats.clustered([E[(k, d, s, a)] for k in RUNGS for s in SEEDS],
                                   [E[(k, d, s, b)] for k in RUNGS for s in SEEDS], CLUSTERS) for d in DELTAS]
        for d, c, h in zip(DELTAS, results, stats.holm([c.p for c in results])):
            rows.append([f"{a}/{b}", d, c.ratio, c.low, c.high, c.wins, h])
    return write("first_sweep_lra", ["comparison", "delta", "ratio", "ratio_low", "ratio_high",
                                     "first_arm_wins_of_60", "p_holm"], rows)


def _fmt_p(p):
    return f"{p:.0e}" if p < 0.001 else f"{p:.3f}"


def summary(pooled_rows, trend_rows, complexity_rows, cell_rows, budget_rows, noise_rows, lra_rows, edge_rows,
            day_rows, neg_rows):
    lines = ["# Synthetic sweep — analysis tables (generated by analysis/synthetic.py)", "",
             "Gap = median of PINN error / MLP error on the log scale (< 1: PINN better). The seed is the",
             "independent unit: a seed gives every rung the same report times and initial hidden-layer weights.", "",
             "## E_L2 of each arm at 80k, pooled per reporting interval (people; descriptive)", "",
             "Median (min–max) over the 60 runs of each arm; min–max of the 60 single pair ratios PINN/MLP.", "",
             "| Δ | MLP | PINN | pair ratios |", "|---|---|---|---|"]
    for d in DELTAS:
        r = next(r for r in pooled_rows if r[0] == "e_l2" and r[1] == 80000 and r[2] == d)
        lines.append(f"| {d} | {r[11] * N:,.0f} ({r[13] * N:,.0f}–{r[14] * N:,.0f}) | "
                     f"{r[12] * N:,.0f} ({r[15] * N:,.0f}–{r[16] * N:,.0f}) | {r[17]:.2f}–{r[18]:.2f} |")
    lines += ["", "## PINN / MLP, pooled per reporting interval (6 rungs x 10 seeds = 60 pairs)", "",
             "Gap [95 % cluster-bootstrap interval, seeds resampled], PINN wins of 60, Holm p of the sign-flip",
             "test flipping whole seeds (over the 6 intervals; smallest possible p 2/1024 ≈ 0.002, Holm 0.012).",
             "≈ : interval within 10 % of 1 (equivalent).", ""]
    for metric in METRICS:
        lines += [f"**{metric}**", "", "| Δ | " + " | ".join(f"{s // 1000}k" for s in BUDGETS) + " |",
                  "|---|" + "---|" * len(BUDGETS)]
        for d in DELTAS:
            cells_ = [next(r for r in pooled_rows if r[0] == metric and r[1] == s and r[2] == d) for s in BUDGETS]
            lines.append(f"| {d} | " + " | ".join(f"{r[3]:.2f} [{r[4]:.2f}–{r[5]:.2f}], {r[6]}, {_fmt_p(r[8])}"
                                                   + (" ≈" if r[10] else "") for r in cells_) + " |")
        lines.append("")
    lines += ["## Trend of log(PINN/MLP) over the reporting interval", "",
              "Spearman within rung x seed, median over the rungs of each seed; median over the 10 seeds",
              "[order-statistic interval, 97.9 %], sign test over the seeds.", "",
              "| steps | median ρ | interval | p |", "|---|---|---|---|"]
    lines += [f"| {r[0] // 1000}k | {r[2]:+.2f} | [{r[3]:+.2f}, {r[4]:+.2f}] | {_fmt_p(r[5])} |" for r in trend_rows]
    lines += ["", "## Gap vs model complexity", "",
              "Per seed and Δ: least-squares slope of log(PINN/MLP) on the number of compartments. Factor =",
              "gap at rung 8 / gap at rung 3 = exp(5 x slope), median over the 10 seeds [order-statistic interval,",
              "97.9 %]; > 1: the PINN's advantage shrinks with complexity. p: sign test over the seeds (Holm over",
              "the six Δ). Outcome (rule fixed before the run): interval within 10 % → no effect; p < 0.05 →",
              "effect; otherwise no consistent effect.", "",
              "Seeds: smallest and largest factor of a single seed.", "",
              "| steps | within | factor | interval | p (Holm) | outcome | seeds |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r[0] // 1000}k | {r[1]} | {r[3]:.2f} | [{r[4]:.2f}, {r[5]:.2f}] | {_fmt_p(r[7])} | {r[8]} | "
              f"{r[9]:.2f}–{r[10]:.2f} |" for r in complexity_rows]
    lines += ["", "## Single cells at 80k (descriptive): gap [order-statistic interval, 97.9 %], PINN wins of 10", "",
              "| rung | " + " | ".join(f"Δ {d}" for d in DELTAS) + " |", "|---|" + "---|" * len(DELTAS)]
    for k in RUNGS:
        rs = [next(r for r in cell_rows if r[0] == k and r[1] == d and r[2] == 80000) for d in DELTAS]
        lines.append(f"| {k} | " + " | ".join(f"{r[5]:.2f} [{r[6]:.2f}–{r[7]:.2f}], {r[8]}" for r in rs) + " |")
    lines += ["", "## Error at 40k / 60k / 80k relative to the same run at 20k (gap over the 60 runs; share improved)", "",
              "| arm | Δ | 40k | 60k | 80k |", "|---|---|---|---|---|"]
    for arm in ("mlp", "pinn"):
        for d in DELTAS:
            rs = [next(r for r in budget_rows if r[0] == arm and r[1] == d and r[2] == s) for s in BUDGETS[1:]]
            lines.append(f"| {arm} | {d} | " + " | ".join(f"{r[3]:.2f} ({r[4]:.0%})" for r in rs) + " |")
    lines += ["", "## Fit to the noisy training points relative to the noise (median; 1 = like the truth, 0 = through the points)", "",
              "| arm | " + " | ".join(f"Δ {d}" for d in DELTAS) + " |", "|---|" + "---|" * len(DELTAS)]
    for arm in ("mlp", "pinn"):
        for step in (20000, 80000):
            vals = [next(r[3] for r in noise_rows if r[0] == arm and r[1] == d and r[2] == step) for d in DELTAS]
            lines.append(f"| {arm} {step // 1000}k | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    if lra_rows is not None:
        lines += ["", "## Dropped LRA arm, first sweep (20k steps): gap, wins of 60, Holm p (sign-flip over seeds)",
                  "", "| comparison | " + " | ".join(f"Δ {d}" for d in DELTAS) + " |", "|---|" + "---|" * len(DELTAS)]
        for comp in ("lra/mlp", "lra/pinn", "pinn/mlp"):
            rs = [next(r for r in lra_rows if r[0] == comp and r[1] == d) for d in DELTAS]
            lines.append(f"| {comp} | " + " | ".join(f"{r[2]:.2f}, {r[5]}, {_fmt_p(r[6])}" for r in rs) + " |")
    lines += ["", "## Edges of the window at 80k (descriptive)", "",
              "Edge days: days before the first or after the last report (of 307). Share: median share of an",
              "arm's squared error on the edge days. Gap between reports: E_L2 over the days from the first to the",
              "last report only, gap of the 60 pairs and PINN wins.", "",
              "| Δ | edge days | MLP share | PINN share | gap between reports | PINN wins of 60 |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]:.0%} | {r[3]:.0%} | {r[4]:.2f} | {r[5]} |" for r in edge_rows]
    lines += ["", "## Error per day on the first and last day of the window, rung 8, 80k (people, median over seeds)", "",
              "| Δ | MLP first | PINN first | MLP last | PINN last |", "|---|---|---|---|---|"]
    for d in DELTAS:
        m, p = (next(r for r in day_rows if r[1] == d and r[2] == arm) for arm in ("mlp", "pinn"))
        lines.append(f"| {d} | {m[3]:,.0f} | {p[3]:,.0f} | {m[4]:,.0f} | {p[4]:,.0f} |")
    lines += ["", "## Negative predictions at 80k (descriptive)", "",
              "Runs (of 60) in which a compartment falls below −1 % of its range in the ground truth; the",
              "compartments concerned by where it happens; the deepest value as a share of the range.", "",
              "| arm | Δ | runs | before first report | between reports | after last report | deepest |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]:.1%} |" for r in neg_rows]
    lines += ["", "Representative runs of the trajectory figures (scaled values): `representative.csv`."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    R = load()
    compartments(R)
    representative(R)
    has_first = (RESULTS_DIR / FIRST_SWEEP / "metrics.jsonl").exists()
    if not has_first:
        print(f"results/{FIRST_SWEEP}/ not found: skipping the dropped LRA arm")
    summary(pooled(R), trends(R), complexity(R), cells(R), budget_effect(R), noise_fit(),
            first_sweep_lra() if has_first else None, edges(), error_per_day(), negatives())
    print(f"tables in {OUT}")
