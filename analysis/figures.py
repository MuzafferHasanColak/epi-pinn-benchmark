"""Figures from the saved predictions and metrics -> results/figures/{synthetic,real_data}/.

Sized for A4 (16 cm text width). PINN blue circles, MLP orange squares, classical fit
green diamonds; compartments in Paul Tol's muted palette.

Usage: .venv/bin/python analysis/figures.py
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from epibench import config, italy, ladder, realdata, runner, stats  # noqa: E402
from epibench.paths import RESULTS_DIR  # noqa: E402

SYN, REAL = "reconstruction_80k", "real_data_80k_v2"
OUT = RESULTS_DIR / "figures"
N = italy.POPULATION
STEP = 80000
BUDGETS = (20000, 40000, 60000, 80000)
RUNGS, DELTAS, SEEDS = sorted(ladder.RUNGS), config.DELTAS, config.SEEDS
CLUSTERS = np.tile(SEEDS, len(RUNGS))
T0 = np.datetime64("2020-02-24")

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLOR = {"pinn": "#2a78d6", "mlp": "#eb6834", "classical": "#1baf7a"}
MARKER = {"pinn": "o", "mlp": "s", "classical": "D"}
DASH = {"pinn": "-", "mlp": "-", "classical": (0, (4, 1.5))}
LABEL = {"pinn": "PINN", "mlp": "MLP", "classical": "Classical fit"}
BUDGET_COLOR = dict(zip(BUDGETS, ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")))
RUNG_NAME = {3: "Rung 3 (SIR)", 4: "Rung 4 (+ deaths)", 5: "Rung 5 (+ detection)",
             6: "Rung 6 (+ care setting)", 7: "Rung 7 (+ ward or ICU)", 8: "Rung 8 (SIDARTHE)"}
METRIC_NAME = {"e_l2": "$E_{L2}$", "e_linf": "$E_{L\\infty}$", "mean_rel_err": "mean RelErr"}

# one color per SIDARTHE compartment (Tol muted); merged compartments take their main part's
TOL = {"I": "#882255", "D": "#332288", "A": "#999933", "R": "#44AA99", "T": "#CC6677",
       "S": "#AA4499", "H": "#117733", "E": "#997700"}
PART = {"Infected": "I", "Undetected": "I", "Detected": "D", "Home": "D", "Hospital": "R", "Ward": "R",
        "ICU": "T", "Recovered": "H", "Removed": "H", "Dead": "E",
        "home": "D", "ward": "R", "icu": "T", "recovered": "H", "deaths": "E"}
MONOTONE = {"S", "H", "E"}                      # by the SIDARTHE part; the rest has epidemic peaks
SERIES_NAME = {"home": "home isolation", "ward": "ward", "icu": "ICU", "recovered": "recovered",
               "deaths": "deaths"}

TEXT_WIDTH = 16 / 2.54                             # inches, A4 thesis text width
PAGE_HEIGHT = 22 / 2.54                            # inches, a full-page figure with caption
PRINT_DPI = 600

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.3, "lines.solid_capstyle": "round", "figure.dpi": 150,
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.03,
    "figure.constrained_layout.w_pad": 0.03, "pdf.fonttype": 42})


# --------------------------------------------------------------------------- helpers

def color_of(name):
    return TOL[PART.get(name, name)]


def is_monotone(name):
    return PART.get(name, name) in MONOTONE


def people(value, _=None):
    """Compact people counts: 950, 12k, 1.2M."""
    v = abs(value)
    if v >= 1e6:
        return f"{value / 1e6:.3g}M"
    if v >= 1e3:
        return f"{value / 1e3:.3g}k"
    return f"{value:.3g}"


def days(d):
    return f"{d} day" if d == 1 else f"{d} days"


def save(fig, folder, name):
    path = OUT / folder
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / f"{name}.pdf")
    fig.savefig(path / f"{name}.png", dpi=PRINT_DPI)
    plt.close(fig)


def top_legend(fig, handles, ncol):
    fig.legend(handles=handles, loc="outside upper left", ncol=ncol, handlelength=2.0, columnspacing=1.4)


def grid_legend(fig, rows):
    """Legend above the panels, laid out in the given rows."""
    ncol = max(len(r) for r in rows)
    blank = plt.Line2D([], [], linestyle="", label=" ")
    rows = [list(r[:-1]) + [blank] * (ncol - len(r)) + [r[-1]] for r in rows]
    top_legend(fig, [r[c] for c in range(ncol) for r in rows], ncol)


def log_axis(ax, axis="y", subs=(1.0, 2.0, 5.0), fmt=people):
    getattr(ax, f"set_{axis}scale")("log")
    a = getattr(ax, f"{axis}axis")
    a.set_major_locator(LogLocator(subs=subs))
    a.set_major_formatter(FuncFormatter(fmt))
    a.set_minor_formatter(NullFormatter())


def ratio_axis(ax, axis="y"):
    log_axis(ax, axis, subs=(1.0, 2.0, 3.0, 5.0), fmt=lambda v, _: f"{v:g}")
    (ax.axhline if axis == "y" else ax.axvline)(1.0, color=AXIS, linewidth=0.8, zorder=1)


def equivalence_band(ax, axis="y"):
    """Gaps within 10 % of 1 (the equivalence margin of epibench.stats)."""
    (ax.axhspan if axis == "y" else ax.axvspan)(1 / stats.MARGIN, stats.MARGIN, color=GRID, alpha=0.7,
                                                linewidth=0, zorder=0)


EQUIVALENCE_HANDLE = plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.7, label="within 10 % of 1")


def delta_axis(ax, deltas, with_n=True):
    ax.set_xscale("log")
    ax.set_xticks(deltas)
    ax.set_xticklabels([f"{d}\n({int(306 // d)})" if with_n else f"{d}" for d in deltas])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(deltas[0] / 1.35, deltas[-1] * 1.35)


DELTA_LABEL = "reporting interval Δ (days)\n(number of reports)"


def date_axis(ax, t_max, every=2):
    """Day index t (0 = 24 Feb 2020) labelled every `every` months."""
    dates = T0 + np.arange(int(t_max) + 1)
    firsts = [i for i, d in enumerate(dates) if str(d)[8:10] == "01"]
    ticks = firsts[::every]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(dates[i].astype("datetime64[M]").item().strftime("%b")) for i in ticks])
    ax.set_xlim(0, t_max)


def arm_handles(arms, markers=True):
    return [plt.Line2D([], [], color=COLOR[a], linestyle=DASH[a], marker=MARKER[a] if markers else None,
                       markersize=3.5, label=LABEL[a]) for a in arms]


def jitter(n, width, rng):
    """Multiplicative jitter for points on a log axis."""
    return np.exp(rng.uniform(-width, width, n))


# --------------------------------------------------------------------------- synthetic data

def syn_metrics():
    E = {}
    for r in runner.load_metrics(SYN):
        for step, c in r["checkpoints"].items():
            E[(r["rung"], r["delta"], r["seed"], r["arm"], int(step))] = c
    return E


def syn_pred(rung, delta, seed, arm):
    return np.load(RESULTS_DIR / SYN / "predictions" / f"rung{rung}_delta{delta}_seed{seed}_{arm}.npz")


def errors(E, arm, d, step=STEP, metric="e_l2", rungs=RUNGS):
    """Rung-major, seed-minor (matches CLUSTERS)."""
    def one(c):
        if metric == "mean_rel_err":
            return np.mean([m["rel_err"] for m in c["compartments"].values()])
        return c[metric]
    return np.array([one(E[(k, d, s, arm, step)]) for k in rungs for s in SEEDS])


def median_seed(E, k, d, step=STEP):
    """The seed with the (lower) median gap: the representative run."""
    r = np.array([E[(k, d, s, "pinn", step)]["e_l2"] / E[(k, d, s, "mlp", step)]["e_l2"] for s in SEEDS])
    return SEEDS[int(np.argsort(r)[(len(r) - 1) // 2])]


# --------------------------------------------------------------------------- synthetic figures

def gap_vs_interval(E):
    """(a) both arms' errors, (b) the gap, vs delta."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 7.4 / 2.54))
    rng = np.random.default_rng(0)
    for arm, shift in (("pinn", 0.9), ("mlp", 1.1)):
        med = []
        for d in DELTAS:
            v = errors(E, arm, d) * N
            a.scatter(d * shift * jitter(len(v), 0.035, rng), v, s=3, color=COLOR[arm], alpha=0.35,
                      linewidths=0, marker=MARKER[arm])
            med.append(np.median(v))
        a.plot(np.array(DELTAS) * shift, med, color=COLOR[arm], marker=MARKER[arm], markersize=4.5,
               markeredgecolor="white", markeredgewidth=0.6, linewidth=1.0, label=LABEL[arm])
    log_axis(a)
    delta_axis(a, DELTAS)
    a.set_ylabel("$E_{L2}$ (people)")
    a.set_title("(a) Error of each network", loc="left")
    equivalence_band(b)
    for d in DELTAS:
        p, m = errors(E, "pinn", d), errors(E, "mlp", d)
        c = stats.clustered(p, m, CLUSTERS)
        b.scatter(d * jitter(len(p), 0.05, rng), p / m, s=3, color=INK2, alpha=0.3, linewidths=0)
        b.errorbar([d], [c.ratio], yerr=[[c.ratio - c.low], [c.high - c.ratio]], color=INK, marker="o",
                   markersize=4, capsize=0, elinewidth=1.2, zorder=4)
    ratio_axis(b)
    delta_axis(b, DELTAS)
    b.set_ylabel("PINN error ÷ MLP error")
    b.set_title("(b) Gap", loc="left")
    for ax in (a, b):
        ax.set_xlabel(DELTA_LABEL)
    top_legend(fig, arm_handles(("pinn", "mlp")) + [
        plt.Line2D([], [], color=INK, marker="o", markersize=3.5, label="gap, 95 % interval"),
        plt.Line2D([], [], color=INK2, alpha=0.5, marker="o", linestyle="", markersize=2.5, label="single pair"),
        EQUIVALENCE_HANDLE], 5)
    save(fig, "synthetic", "gap_vs_interval")


def _complexity_rows(E, step=STEP):
    """Per-seed slopes of log(PINN/MLP) on the number of compartments."""
    lr = {d: [[np.log(E[(k, d, s, "pinn", step)]["e_l2"] / E[(k, d, s, "mlp", step)]["e_l2"]) for k in RUNGS]
              for s in SEEDS] for d in DELTAS}
    slope = {d: stats.slopes(RUNGS, lr[d]) for d in DELTAS}
    ladder_steps = RUNGS[-1] - RUNGS[0]
    per_delta = [stats.location(slope[d]) for d in DELTAS]
    holm = stats.holm([t.p for t in per_delta])
    rows = [(f"Δ = {days(d)}", slope[d], t, h) for d, t, h in zip(DELTAS, per_delta, holm)]
    pooled = np.median([slope[d] for d in DELTAS], axis=0)
    rows.append(("all Δ", pooled, stats.location(pooled), None))
    diff = slope[DELTAS[-1]] - slope[DELTAS[0]]
    rows.append(("Δ 28 ÷ Δ 1", diff, stats.location(diff), None))
    return [(name, np.exp(ladder_steps * v), t, h, np.exp(ladder_steps * np.array([t.median, t.low, t.high])))
            for name, v, t, h in rows]


def complexity_effect(E):
    """Forest plot of the change of the gap from rung 3 to rung 8."""
    rows = _complexity_rows(E)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 7.0 / 2.54))
    equivalence_band(ax, "x")
    y = np.arange(len(rows))[::-1].astype(float)
    y[-2:] -= 0.5                                                  # gap before the summary rows
    for yi, (name, per_seed, t, h, (med, low, high)) in zip(y, rows):
        ax.scatter(per_seed, np.full(len(per_seed), yi), s=6, color=INK2, alpha=0.35, linewidths=0, zorder=2)
        ax.plot([low, high], [yi, yi], color=INK, linewidth=1.4, zorder=3)
        ax.plot(med, yi, "D" if h is None else "o", color=INK, markersize=4.5, zorder=4)
        p = t.p if h is None else h
        ax.text(1.01, yi, f"{'p' if h is None else 'Holm p'} = {p:.2f}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=7, color=INK2)
    ratio_axis(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("gap at rung 8 ÷ gap at rung 3   (< 1: the PINN's advantage grows with the number of "
                  "compartments)")
    ax.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    top_legend(fig, [plt.Line2D([], [], color=INK, marker="o", markersize=3.5, label="median of 10 seeds, 97.9 % interval"),
                     plt.Line2D([], [], color=INK2, alpha=0.5, marker="o", linestyle="", markersize=2.5,
                                label="single seed"), EQUIVALENCE_HANDLE], 3)
    save(fig, "synthetic", "complexity_effect")


def compartments(E, k, folder="synthetic", name=None):
    """Median RelErr of both arms per compartment, one panel per delta."""
    names = ladder.RUNGS[k].compartments
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, (3.2 + 0.55 * len(names)) / 2.54 * 2.0),
                             sharex=True, sharey=True)
    for ax, d in zip(axes.flat, DELTAS):
        for yi, c in zip(y, names):
            v = {arm: np.array([E[(k, d, s, arm, STEP)]["compartments"][c]["rel_err"] for s in SEEDS])
                 for arm in ("pinn", "mlp")}
            ax.plot([np.median(v["pinn"]), np.median(v["mlp"])], [yi, yi], color=AXIS, linewidth=1.6, zorder=1)
            for arm in ("pinn", "mlp"):
                ax.scatter(v[arm], np.full(len(v[arm]), yi), s=4, color=COLOR[arm], alpha=0.3, linewidths=0,
                           marker=MARKER[arm], zorder=2)
                ax.plot(np.median(v[arm]), yi, MARKER[arm], color=COLOR[arm], markersize=4.2,
                        markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        log_axis(ax, "x", subs=(1.0,), fmt=lambda v, _: f"{v:g} %")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Δ = {days(d)}", loc="left")
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(names)
    for ax in axes[1]:
        ax.set_xlabel("RelErr")
    top_legend(fig, arm_handles(("pinn", "mlp"), markers=True), 2)
    save(fig, folder, name or f"compartments_rung{k}")


def gap_heatmap(E):
    """Gap per rung x delta, with the PINN's wins of 10."""
    G = np.array([[stats.paired(errors(E, "pinn", d, rungs=[k]), errors(E, "mlp", d, rungs=[k])) for d in DELTAS]
                  for k in RUNGS])
    gap = np.array([[c.ratio for c in row] for row in G])
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 7.6 / 2.54))
    norm = LogNorm(1 / 7, 7)
    im = ax.imshow(gap, cmap="RdBu_r", norm=norm, aspect="auto")
    for i in range(len(RUNGS)):
        for j in range(len(DELTAS)):
            dark = abs(np.log(gap[i, j])) > 0.9
            ax.text(j, i, f"{gap[i, j]:.2f}\n{G[i, j].wins}/10", ha="center", va="center", fontsize=7,
                    color="white" if dark else INK)
    ax.set_xticks(range(len(DELTAS)))
    ax.set_xticklabels([f"{d}\n({306 // d})" for d in DELTAS])
    ax.set_yticks(range(len(RUNGS)))
    ax.set_yticklabels([RUNG_NAME[k] for k in RUNGS])
    ax.set_xlabel(DELTA_LABEL)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    pooled = [stats.clustered(errors(E, "pinn", d), errors(E, "mlp", d), CLUSTERS) for d in DELTAS]
    equivalent = [j for j, c in enumerate(pooled) if c.equivalent]
    if equivalent:
        lo, hi = min(equivalent) - 0.5, max(equivalent) + 0.5
        ax.add_patch(plt.Rectangle((lo, -0.5), hi - lo, len(RUNGS), fill=False, edgecolor=INK, linewidth=1.0,
                                   linestyle=(0, (3, 2)), clip_on=False))
        ax.text((lo + hi) / 2, -0.62, "within 10 % (pooled over rungs)", ha="center", va="bottom", fontsize=7,
                color=INK)
    cb = fig.colorbar(im, ax=ax, ticks=[0.2, 0.5, 1, 2, 5], fraction=0.05, pad=0.02)
    cb.ax.set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    cb.ax.minorticks_off()
    cb.set_label("gap: PINN ÷ MLP error (log scale)")
    cb.outline.set_visible(False)
    save(fig, "synthetic", "gap_heatmap")


def _scaled(x, lo, hi):
    return (x - lo) / np.where(hi > lo, hi - lo, 1.0)


def _syn_run(k, d, seed, arm):
    """One run, every compartment scaled to [0, 1] by its range in the ground truth."""
    z = syn_pred(k, d, seed, arm)
    truth = z["truth"].astype(float)
    lo, hi = truth.min(0), truth.max(0)
    return {"t": z["times"], "truth": _scaled(truth, lo, hi), "pred": _scaled(z["prediction"].astype(float), lo, hi),
            "obs_t": z["obs_times"], "obs": _scaled(z["obs_values"].astype(float), lo, hi)}


def _limits(arrays, pad=0.05):
    lo, hi = min(float(np.min(x)) for x in arrays), max(float(np.max(x)) for x in arrays)
    return lo - pad * (hi - lo), hi + pad * (hi - lo)


SUBFIG = "abcdef"
FIG_HEIGHT = {2: 17 / 2.54, 3: PAGE_HEIGHT}         # trajectory figures with 2 or 3 reporting intervals


def _compartment_rows(names):
    """Legend rows: peaked compartments + truth, monotone compartments + reports."""
    line = lambda c: plt.Line2D([], [], color=color_of(c), linewidth=1.4, label=c)  # noqa: E731
    return [[line(c) for c in names if not is_monotone(c)] + [plt.Line2D([], [], color=INK, linewidth=0.7,
                                                                         label="ground truth")],
            [line(c) for c in names if is_monotone(c)] + [plt.Line2D([], [], color=MUTED, marker="o", linestyle="",
                                                                     markersize=3, label="noisy reports of the run")]]


def trajectories(E, k, arm, deltas, folder, name):
    """One arm: all compartments of the representative run, per delta."""
    names = ladder.RUNGS[k].compartments
    groups = {"p": [j for j, c in enumerate(names) if not is_monotone(c)],
              "m": [j for j, c in enumerate(names) if is_monotone(c)]}
    rows = [f"{g}{d}" for d in deltas for g in "pm"]
    fig, ax = plt.subplot_mosaic([[r] for r in rows], figsize=(TEXT_WIDTH, FIG_HEIGHT[len(deltas)]),
                                 height_ratios=[3.0, 2.0] * len(deltas))
    for i, d in enumerate(deltas):
        seed = median_seed(E, k, d)
        runs = {a: _syn_run(k, d, seed, a) for a in ("mlp", "pinn")}
        r = runs[arm]
        for g, idx in groups.items():
            panel = ax[f"{g}{d}"]
            for j in idx:
                c = names[j]
                panel.plot(r["obs_t"], r["obs"][:, j], "o", color=color_of(c), markersize=2.0 if d < 4 else 2.8,
                           markeredgewidth=0, alpha=0.7, zorder=2)
                panel.plot(r["t"], r["pred"][:, j], color=color_of(c), linewidth=1.3, zorder=3)
                panel.plot(r["t"], r["truth"][:, j], color=INK, linewidth=0.6, zorder=4)
            panel.set_ylim(*_limits([runs[a]["pred"][:, idx] for a in runs] + [r["truth"][:, idx], r["obs"][:, idx]]))
            date_axis(panel, 306, every=1)
        ax[f"p{d}"].tick_params(labelbottom=False)
        ax[f"p{d}"].set_title(f"({SUBFIG[i]}) {LABEL[arm]}, Δ = {days(d)} ({306 // d} reports), seed {seed}",
                              loc="left")
        ax[f"p{d}"].set_ylabel("peaked (scaled)")
        ax[f"m{d}"].set_ylabel("monotone (scaled)")
    grid_legend(fig, _compartment_rows(names))
    save(fig, folder, name)


def error_over_time(k, deltas, folder, name):
    """Error per day of both arms (all seeds), one full-width panel per Δ."""
    fig, axes = plt.subplots(len(deltas), 1, figsize=(TEXT_WIDTH, (4.8 * len(deltas) + 1.0) / 2.54), sharey=True,
                             squeeze=False)
    for i, (ax, d) in enumerate(zip(axes[:, 0], deltas)):
        for arm in ("mlp", "pinn"):
            runs = [syn_pred(k, d, s, arm) for s in SEEDS]
            err = np.array([np.linalg.norm((z["prediction"] - z["truth"]).astype(float), axis=1) * N for z in runs])
            t = runs[0]["times"]
            ax.fill_between(t, err.min(0), err.max(0), color=COLOR[arm], alpha=0.14, linewidth=0)
            ax.plot(t, np.median(err, 0), color=COLOR[arm], linewidth=1.0)
        log_axis(ax, subs=(1.0,))
        date_axis(ax, 306, every=1)
        ax.set_ylabel("error per day (people)")
        ax.set_title(f"({SUBFIG[i]}) {RUNG_NAME[k]}, Δ = {days(d)} ({306 // d} reports)", loc="left")
    top_legend(fig, arm_handles(("pinn", "mlp"), markers=False)
               + [plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.18, label="min–max over 10 seeds")], 3)
    save(fig, folder, name)


def training_length(E):
    """(a) error at 80k / 20k per run; (b) distance to the noisy reports."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 7.4 / 2.54))
    rng = np.random.default_rng(1)
    for arm, shift in (("pinn", 0.9), ("mlp", 1.1)):
        med = []
        for d in DELTAS:
            r = errors(E, arm, d, step=80000) / errors(E, arm, d, step=20000)
            a.scatter(d * shift * jitter(len(r), 0.035, rng), r, s=3, color=COLOR[arm], alpha=0.35, linewidths=0,
                      marker=MARKER[arm])
            med.append(stats.gap(r))
        a.plot(np.array(DELTAS) * shift, med, color=COLOR[arm], marker=MARKER[arm], markersize=4.5,
               markeredgecolor="white", markeredgewidth=0.6, linewidth=1.0)
    ratio_axis(a)
    delta_axis(a, DELTAS)
    a.set_ylabel("error at 80k ÷ error at 20k (same run)")
    a.set_title("(a) Change of the error with training", loc="left")
    fit = {}
    with open(RESULTS_DIR / "analysis" / "synthetic" / "noise_fit.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fit[(row["arm"], int(float(row["delta"])), int(row["steps"]))] = float(row["median_fit_vs_noise"])
    for arm, shift in (("pinn", 0.92), ("mlp", 1.08)):
        for d in DELTAS:
            x, y0, y1 = d * shift, fit[(arm, d, 20000)], fit[(arm, d, 80000)]
            b.annotate("", xy=(x, y1), xytext=(x, y0),
                       arrowprops=dict(arrowstyle="-|>", color=COLOR[arm], linewidth=1.0, mutation_scale=7,
                                       shrinkA=0, shrinkB=0))
            b.plot(x, y0, MARKER[arm], color="white", markeredgecolor=COLOR[arm], markersize=4, markeredgewidth=0.9)
            b.plot(x, y1, MARKER[arm], color=COLOR[arm], markersize=4)
    delta_axis(b, DELTAS)
    b.set_ylim(-0.04, 1.08)
    b.set_ylabel("distance to the noisy reports\n(1: like the truth, 0: through them)")
    b.set_title("(b) Fit to the noisy reports, 20k → 80k", loc="left")
    for ax in (a, b):
        ax.set_xlabel(DELTA_LABEL)
    top_legend(fig, arm_handles(("pinn", "mlp")) + [
        plt.Line2D([], [], color=INK2, marker="o", markerfacecolor="white", linestyle="", markersize=3.5,
                   label="20k (open) → 80k (filled)")], 3)
    save(fig, "synthetic", "training_length")


def robustness(E):
    """Gap vs Δ for the three error measures (panels) at the four budgets (colors)."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 7.0 / 2.54), sharey=True)
    offsets = dict(zip(BUDGETS, (0.9, 0.965, 1.035, 1.1)))
    for ax, metric in zip(axes, ("e_l2", "e_linf", "mean_rel_err")):
        equivalence_band(ax)
        for step in BUDGETS:
            res = [stats.clustered(errors(E, "pinn", d, step, metric), errors(E, "mlp", d, step, metric), CLUSTERS)
                   for d in DELTAS]
            x = np.array(DELTAS) * offsets[step]
            med = np.array([r.ratio for r in res])
            err = np.array([[r.ratio - r.low for r in res], [r.high - r.ratio for r in res]])
            ax.errorbar(x, med, yerr=err, color=BUDGET_COLOR[step], marker="o", markersize=2.8, capsize=0,
                        elinewidth=0.8, linewidth=0.9, label=f"{step // 1000}k")
        ratio_axis(ax)
        delta_axis(ax, DELTAS)
        ax.set_title(METRIC_NAME[metric], loc="left")
        ax.set_xlabel(DELTA_LABEL)
    axes[0].set_ylabel("gap: PINN ÷ MLP error")
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles=handles + [EQUIVALENCE_HANDLE], loc="outside upper left", ncol=5, title="Adam steps:",
               title_fontsize=7.5, alignment="left")
    save(fig, "synthetic", "robustness")


# --------------------------------------------------------------------------- real data

def real_rows():
    return {r["key"]: r for r in runner.load_metrics(REAL)}


def real_pred(key):
    return np.load(RESULTS_DIR / REAL / "predictions" / f"{key}.npz")


def real_errors(rows):
    """Every seed of both networks and the classical fit per Δ; reconstruction | forecast."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 7.0 / 2.54), sharey=True)
    rng = np.random.default_rng(2)
    deltas = list(realdata.DELTAS)
    pos = {d: i for i, d in enumerate(deltas)}
    offset = {"pinn": -0.24, "mlp": 0.0, "classical": 0.24}
    for ax, part in zip(axes, ("reconstruction", "forecast")):
        for d in deltas:
            if part == "reconstruction" and d == 1:
                ax.text(pos[d], 0.5, "no held-out\ndays", transform=ax.get_xaxis_transform(), ha="center",
                        va="center", fontsize=7, color=MUTED)
                continue
            for arm in ("pinn", "mlp"):
                v = np.array([rows[f"delta{d}_seed{s}_{arm}"][part]["e_l2"] for s in SEEDS]) * N
                x = pos[d] + offset[arm]
                ax.scatter(x + rng.uniform(-0.06, 0.06, len(v)), v, s=7, color=COLOR[arm], alpha=0.55,
                           linewidths=0, marker=MARKER[arm], zorder=2)
                ax.plot([x - 0.09, x + 0.09], [np.median(v)] * 2, color=COLOR[arm], linewidth=1.8, zorder=3)
            c = rows[f"delta{d}_classical"][part]["e_l2"] * N
            ax.plot(pos[d] + offset["classical"], c, MARKER["classical"], color=COLOR["classical"], markersize=4.5,
                    zorder=3)
        log_axis(ax)
        ax.set_xticks(range(len(deltas)))
        ax.set_xticklabels([str(d) for d in deltas])
        ax.set_xlim(-0.6, len(deltas) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("reporting interval Δ (days)")
        ax.set_title("(a) Reconstruction, held-out days" if part == "reconstruction"
                     else "(b) Forecast, days 308–367", loc="left")
    axes[0].set_ylabel("$E_{L2}$, five reported series (people)")
    top_legend(fig, [plt.Line2D([], [], color=COLOR[a], marker=MARKER[a], linestyle="", markersize=3.5,
                                label=f"{LABEL[a]} (seeds; bar: median)") for a in ("pinn", "mlp")]
               + [plt.Line2D([], [], color=COLOR["classical"], marker="D", linestyle="", markersize=3.5,
                             label="Classical fit (deterministic)")], 3)
    save(fig, "real_data", "errors")


METHODS = ("mlp", "pinn", "classical")


def _real_runs(d, method):
    obs = list(realdata.MODEL.observed)
    if method == "classical":
        return [real_pred(f"delta{d}_classical")["prediction"][:, obs].astype(float)]
    return [real_pred(f"delta{d}_seed{s}_{method}")["prediction"][:, obs].astype(float) for s in SEEDS]


def real_trajectories(method, deltas, folder, name):
    """One method: the five series, every seed as a thin line, per delta."""
    groups = {"p": [j for j, n in enumerate(realdata.OBSERVED) if not is_monotone(n)],
              "m": [j for j, n in enumerate(realdata.OBSERVED) if is_monotone(n)]}
    rows = [f"{g}{d}" for d in deltas for g in "pm"]
    fig, ax = plt.subplot_mosaic([[r] for r in rows], figsize=(TEXT_WIDTH, FIG_HEIGHT[len(deltas)]),
                                 height_ratios=[3.0, 2.0] * len(deltas))
    for i, d in enumerate(deltas):
        z = real_pred(f"delta{d}_classical")
        reported, t, report_t = z["reported"].astype(float), z["times"], z["report_times"].astype(int)
        lo, hi = reported.min(0), reported.max(0)
        scaled = {m: [_scaled(x, lo, hi) for x in _real_runs(d, m)] for m in METHODS}
        rep = _scaled(reported, lo, hi)
        for g, idx in groups.items():
            panel = ax[f"{g}{d}"]
            panel.axvspan(realdata.RECON_END, realdata.FORECAST_END, color=GRID, alpha=0.5, linewidth=0, zorder=0)
            for j in idx:
                n = realdata.OBSERVED[j]
                for x in scaled[method]:
                    panel.plot(t, x[:, j], color=color_of(n), linewidth=1.3 if method == "classical" else 0.7,
                               alpha=1.0 if method == "classical" else 0.6,
                               linestyle=DASH["classical"] if method == "classical" else "-", zorder=3)
                panel.plot(report_t, rep[report_t, j], "o", color=MUTED, markersize=1.8 if d < 7 else 2.8,
                           markeredgewidth=0, zorder=2)
                panel.plot(t, rep[:, j], color=INK, linewidth=0.55, zorder=4)
            panel.set_ylim(*_limits([x[:, idx] for m in METHODS for x in scaled[m]] + [rep[:, idx]]))
            date_axis(panel, realdata.FORECAST_END, every=1)
        ax[f"p{d}"].tick_params(labelbottom=False)
        ax[f"p{d}"].set_title(f"({SUBFIG[i]}) {LABEL[method]}, Δ = {days(d)}", loc="left")
        ax[f"p{d}"].set_ylabel("peaked (scaled)")
        ax[f"m{d}"].set_ylabel("monotone (scaled)")
    line = lambda n: plt.Line2D([], [], color=color_of(n), linewidth=1.4,  # noqa: E731
                                linestyle=DASH["classical"] if method == "classical" else "-", label=SERIES_NAME[n])
    grid_legend(fig, [[line(n) for n in realdata.OBSERVED if not is_monotone(n)]
                      + [plt.Line2D([], [], color=INK, linewidth=0.7, label="daily reports")],
                      [line(n) for n in realdata.OBSERVED if is_monotone(n)]
                      + [plt.Line2D([], [], color=MUTED, marker="o", linestyle="", markersize=3, label="training reports"),
                         plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.8, label="forecast period")]])
    save(fig, folder, name)


def real_error_over_time(deltas, folder, name):
    """Error per day against the reports of the three methods, one full-width panel per Δ."""
    obs = list(realdata.MODEL.observed)
    fig, axes = plt.subplots(len(deltas), 1, figsize=(TEXT_WIDTH, (4.8 * len(deltas) + 1.0) / 2.54), sharey=True,
                             squeeze=False)
    for i, (ax, d) in enumerate(zip(axes[:, 0], deltas)):
        z = real_pred(f"delta{d}_classical")
        reported, t = z["reported"].astype(float), z["times"]
        ax.axvspan(realdata.RECON_END, realdata.FORECAST_END, color=GRID, alpha=0.5, linewidth=0, zorder=0)
        for arm in ("mlp", "pinn"):
            err = np.array([np.linalg.norm(x - reported, axis=1) * N for x in _real_runs(d, arm)])
            ax.fill_between(t, err.min(0), err.max(0), color=COLOR[arm], alpha=0.14, linewidth=0)
            ax.plot(t, np.median(err, 0), color=COLOR[arm], linewidth=1.0)
        c = np.linalg.norm(_real_runs(d, "classical")[0] - reported, axis=1) * N
        ax.plot(t, np.where(c >= 1, c, np.nan), color=COLOR["classical"], linestyle=DASH["classical"], linewidth=1.0)
        log_axis(ax, subs=(1.0,))
        ax.set_ylim(bottom=50)
        date_axis(ax, realdata.FORECAST_END, every=1)
        ax.set_ylabel("error per day (people)")
        ax.set_title(f"({SUBFIG[i]}) Δ = {days(d)}", loc="left")
    top_legend(fig, arm_handles(("pinn", "mlp", "classical"), markers=False)
               + [plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.18, label="min–max over 10 seeds"),
                  plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.8, label="forecast period")], 5)
    save(fig, folder, name)


if __name__ == "__main__":
    E = syn_metrics()
    gap_vs_interval(E)
    complexity_effect(E)
    compartments(E, 8)
    gap_heatmap(E)
    for arm in ("mlp", "pinn"):
        trajectories(E, 8, arm, (7, 28), "synthetic", f"trajectories_rung8_{arm}")
    error_over_time(8, (7, 28), "synthetic", "error_over_time_rung8")
    training_length(E)
    robustness(E)
    for k in RUNGS[:-1]:
        compartments(E, k, "synthetic/appendix")
    for k in RUNGS:
        for arm in ("mlp", "pinn"):
            trajectories(E, k, arm, (1, 2, 4), "synthetic/appendix", f"trajectories_rung{k}_{arm}_delta1-4")
            trajectories(E, k, arm, (7, 14, 28), "synthetic/appendix", f"trajectories_rung{k}_{arm}_delta7-28")
    rows = real_rows()
    real_errors(rows)
    for m in METHODS:
        real_trajectories(m, (4, 28), "real_data", f"trajectories_{m}")
        real_trajectories(m, (1, 7, 14), "real_data/appendix", f"trajectories_{m}_delta1-14")
    real_error_over_time((4, 28), "real_data", "error_over_time")
    print(f"figures in {OUT}")
