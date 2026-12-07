"""Static Matplotlib figures used inside the PDF report (same data as the Plotly charts)."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core.experiment import ALGOS, LOG_FLOOR
from core.benchmarks import BENCHMARKS
from .colors import ALGO_COLORS

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False})


def to_png(fig, dpi=170):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def convergence_png(result, func):
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for a in ALGOS:
        C = np.maximum(result.curves(func, a), LOG_FLOOR)
        q1, med, q3 = np.percentile(C, [25, 50, 75], axis=0)
        ax.plot(result.grid, med, color=ALGO_COLORS[a], lw=2, label=f"{a} (median)")
        ax.fill_between(result.grid, q1, q3, color=ALGO_COLORS[a], alpha=.2)
    ax.set_yscale("log"); ax.set_xlabel("Objective-function evaluations"); ax.set_ylabel("Best error f(x) - f*")
    ax.set_title(f"Convergence curve - {func}"); ax.legend()
    return to_png(fig)


def box_png(result, func):
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    data = [np.maximum(result.metric(func, a, "best_fitness"), LOG_FLOOR) for a in ALGOS]
    bp = ax.boxplot(data, patch_artist=True, showmeans=True)
    ax.set_xticks([1, 2]); ax.set_xticklabels(ALGOS)
    for patch, a in zip(bp["boxes"], ALGOS):
        patch.set_facecolor(ALGO_COLORS[a]); patch.set_alpha(.6)
    ax.set_yscale("log"); ax.set_ylabel("Final fitness"); ax.set_title(f"Run-to-run consistency - {func}")
    return to_png(fig)


def bars_png(summ, col, title, ylabel, log=False):
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    funcs = list(summ["function"].unique())
    x = np.arange(len(funcs)); w = .38
    for i, a in enumerate(ALGOS):
        v = summ[summ.algorithm == a].set_index("function").loc[funcs, col].values
        ax.bar(x + (i - .5) * w, np.maximum(v, LOG_FLOOR) if log else v, w, label=a, color=ALGO_COLORS[a])
    ax.set_xticks(x); ax.set_xticklabels(funcs); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend()
    if log:
        ax.set_yscale("log")
    return to_png(fig)


def landscape_png(fobj):
    fig = plt.figure(figsize=(6.4, 2.6))
    n = 70
    xs = np.linspace(fobj.lb, fobj.ub, n); XX, YY = np.meshgrid(xs, xs)
    Z = fobj(np.column_stack([XX.ravel(), YY.ravel()])).reshape(n, n); L = np.log10(1 + Z)
    ax = fig.add_subplot(1, 2, 1); c = ax.contourf(XX, YY, L, 25, cmap="viridis"); ax.plot(fobj.opt_coord, fobj.opt_coord, "y*", ms=11)
    ax.set_title(f"{fobj.name} contour", fontsize=9); ax.set_aspect("equal")
    ax3 = fig.add_subplot(1, 2, 2, projection="3d"); ax3.plot_surface(XX, YY, L, cmap="viridis", linewidth=0)
    ax3.set_title("3-D surface (log10(1+f))", fontsize=9); ax3.tick_params(labelsize=6)
    return to_png(fig)


def explore_png(result, func):
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    for a in ALGOS:
        D = result.curves(func, a, key="div")
        xpl = (D / np.maximum(D.max(axis=1, keepdims=True), 1e-300) * 100).mean(axis=0)
        ax.plot(result.grid, xpl, color=ALGO_COLORS[a], lw=2, label=f"{a} exploration %")
        ax.plot(result.grid, 100 - xpl, color=ALGO_COLORS[a], lw=1.5, ls="--", label=f"{a} exploitation %")
    ax.set_xlabel("Evaluations"); ax.set_ylabel("%"); ax.set_title(f"Exploration vs exploitation - {func}"); ax.legend(fontsize=7)
    return to_png(fig)


def eq_png(latex, size=12):
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${latex}$", fontsize=size)
    return to_png(fig, dpi=200)
