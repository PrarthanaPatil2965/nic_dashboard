"""
MODULE 6 - Interactive performance graphs (Plotly). All data comes from ExperimentResult.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core.experiment import ALGOS, LOG_FLOOR
from core.hho import STRATEGIES
from .colors import *


def convergence(result, func, extra_title=""):
    g = result.grid
    fig = go.Figure()
    for a in ALGOS:
        C = np.maximum(result.curves(func, a), LOG_FLOOR)
        q1, med, q3 = np.percentile(C, [25, 50, 75], axis=0)
        col = ALGO_COLORS[a]
        fig.add_trace(go.Scatter(x=g, y=q3, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g, y=q1, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=_rgba(col, .18), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g, y=med, mode="lines", name=f"{a} (median, IQR band)", line=dict(color=col, width=3)))
    style(fig, f"Convergence curve – {func}{extra_title}", 430, "Objective-function evaluations", "Best error  f(x) − f*  (log scale)")
    fig.update_yaxes(type="log")
    return fig


def _rgba(hexc, a):
    h = hexc.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def grouped_bar(summ, col, title, ytitle, log=False, err=None):
    fig = go.Figure()
    for a in ALGOS:
        d = summ[summ.algorithm == a]
        fig.add_trace(go.Bar(x=d["function"], y=np.maximum(d[col], LOG_FLOOR) if log else d[col], name=a,
                             marker_color=ALGO_COLORS[a], error_y=dict(type="data", array=d[err]) if err else None,
                             hovertemplate="%{x}<br>%{y:.4e}<extra>" + a + "</extra>"))
    style(fig, title, 400, "Benchmark function", ytitle)
    fig.update_layout(barmode="group")
    if log:
        fig.update_yaxes(type="log")
    return fig


def best_worst(summ):
    fig = go.Figure()
    for a in ALGOS:
        d = summ[summ.algorithm == a]
        for col, pat in (("best", ""), ("worst", "/")):
            fig.add_trace(go.Bar(x=d["function"], y=np.maximum(d[col], LOG_FLOOR), name=f"{a} {col}",
                                 marker=dict(color=ALGO_COLORS[a], pattern_shape=pat, line=dict(color="white", width=.5))))
    style(fig, "Best and worst final fitness over all runs", 420, "Benchmark function", "Final fitness (log scale)")
    fig.update_layout(barmode="group"); fig.update_yaxes(type="log")
    return fig


def boxplot(runs, func):
    fig = go.Figure()
    d = runs[runs.function == func]
    for a in ALGOS:
        fig.add_trace(go.Box(y=np.maximum(d[d.algorithm == a].best_fitness, LOG_FLOOR), name=a, boxpoints="all", jitter=.4,
                             pointpos=0, marker=dict(color=ALGO_COLORS[a], size=5), line=dict(color=ALGO_COLORS[a]),
                             boxmean=True))
    style(fig, f"Consistency across independent runs – {func}", 420, None, "Final fitness (log scale)", legend=False)
    fig.update_yaxes(type="log")
    return fig


def improvement_within(summ):
    return grouped_bar(summ, "mean_improvement_pct", "Fitness improvement during the run (initial best → final best)",
                       "Mean improvement (%)")


def improvement_between(summ):
    p = summ.pivot(index="function", columns="algorithm", values="mean")
    rel = 100 * (p["SSA"] - p["HHO"]) / p["SSA"].abs().replace(0, np.nan)
    fig = go.Figure(go.Bar(x=rel.index, y=rel.values, marker_color=[HHO_COLOR if v >= 0 else SSA_COLOR for v in rel.fillna(0)],
                           hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    style(fig, "Relative fitness improvement  (SSA mean − HHO mean) / SSA mean", 380, "Benchmark function",
          "Improvement of HHO over SSA (%)", legend=False)
    fig.add_annotation(text="positive (orange) = HHO better, negative (cyan) = SSA better", xref="paper", yref="paper",
                       x=0, y=1.08, showarrow=False, font=dict(size=11, color="#94a3b8"))
    return fig


def explore_exploit(result, func):
    fig = go.Figure()
    for a in ALGOS:
        D = result.curves(func, a, key="div")
        mx = np.maximum(D.max(axis=1, keepdims=True), 1e-300)
        xpl = (D / mx * 100).mean(axis=0)
        col = ALGO_COLORS[a]
        fig.add_trace(go.Scatter(x=result.grid, y=xpl, name=f"{a} exploration %", line=dict(color=col, width=3)))
        fig.add_trace(go.Scatter(x=result.grid, y=100 - xpl, name=f"{a} exploitation %", line=dict(color=col, width=2, dash="dash")))
    style(fig, f"Exploration vs exploitation (diversity-based) – {func}", 400, "Objective-function evaluations", "Percentage of search effort")
    return fig


def line_vs_dim(df, func, col, ytitle, log=False):
    d = df[df["function"] == func]
    fig = go.Figure()
    for a in ALGOS:
        x = d[d.algorithm == a].sort_values("dim")
        fig.add_trace(go.Scatter(x=x["dim"], y=np.maximum(x[col], LOG_FLOOR) if log else x[col], mode="lines+markers",
                                 name=a, line=dict(color=ALGO_COLORS[a], width=3)))
    style(fig, f"Scalability – {ytitle} vs dimension ({func})", 380, "Problem dimension D", ytitle)
    fig.update_xaxes(type="category")
    if log:
        fig.update_yaxes(type="log")
    return fig


def heatmap(df, algo, metric, xlabel, ylabel, title, log=False, colorscale="Viridis"):
    d = df[df.algorithm == algo]
    P = d.pivot(index="y", columns="x", values=metric)
    z = np.log10(np.maximum(P.values, LOG_FLOOR)) if log else P.values
    fig = go.Figure(go.Heatmap(x=[str(c) for c in P.columns], y=[str(i) for i in P.index], z=z, colorscale=colorscale,
                               colorbar=dict(title="log10" if log else metric),
                               hovertemplate=f"{xlabel}=%{{x}}<br>{ylabel}=%{{y}}<br>value=%{{z:.3f}}<extra></extra>"))
    style(fig, title, 380, xlabel, ylabel, legend=False)
    return fig


def advantage_heatmap(df, xlabel, ylabel, title):
    a = df[df.algorithm == "SSA"].set_index(["y", "x"])["mean"]
    h = df[df.algorithm == "HHO"].set_index(["y", "x"])["mean"]
    z = (np.log10(np.maximum(a, LOG_FLOOR)) - np.log10(np.maximum(h, LOG_FLOOR))).unstack()
    fig = go.Figure(go.Heatmap(x=[str(c) for c in z.columns], y=[str(i) for i in z.index], z=z.values,
                               colorscale="RdBu", zmid=0, colorbar=dict(title="Δ log10 f")))
    style(fig, title, 380, xlabel, ylabel, legend=False)
    fig.add_annotation(text="blue = HHO better (lower f), red = SSA better", xref="paper", yref="paper", x=0, y=1.08,
                       showarrow=False, font=dict(size=11, color="#94a3b8"))
    return fig


def live_convergence(opt_ssa, opt_hho, height=300):
    fig = go.Figure()
    for a, o in (("SSA", opt_ssa), ("HHO", opt_hho)):
        fig.add_trace(go.Scatter(x=o.hist_evals, y=np.maximum(np.array(o.hist_best), LOG_FLOOR), name=a,
                                 line=dict(color=ALGO_COLORS[a], width=3)))
    style(fig, "Live convergence (best fitness found so far)", height, "Evaluations", "Best fitness (log)")
    fig.update_yaxes(type="log")
    return fig


def hho_strategy_usage(opt_hho, height=300):
    snaps = [s for s in opt_hho.snapshots if "counts" in s and s["iteration"] > 0]
    fig = go.Figure()
    if snaps:
        it = [s["iteration"] for s in snaps]
        C = np.array([s["counts"] for s in snaps])
        for k in range(6):
            fig.add_trace(go.Scatter(x=it, y=C[:, k], stackgroup="one", name=STRATEGIES[k], line=dict(width=.5, color=STRATEGY_COLORS[k])))
    style(fig, "HHO – number of hawks per strategy in each iteration", height, "Iteration", "Hawks")
    fig.update_layout(legend=dict(font=dict(size=10)))
    return fig
