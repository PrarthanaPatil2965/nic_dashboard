"""Contour and 3-D surface plots of the benchmark functions (+ optional optimisation paths)."""
import numpy as np
import plotly.graph_objects as go
from .colors import style, ALGO_COLORS, FOOD_COLOR


def grid_eval(fobj, lb, ub, n=80, dim=2):
    xs, ys = np.linspace(lb, ub, n), np.linspace(lb, ub, n)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.tile(fobj.optimum(max(dim, 2)), (n * n, 1))     # other dims fixed at the optimum
    pts[:, 0], pts[:, 1] = XX.ravel(), YY.ravel()
    return xs, ys, fobj(pts).reshape(n, n)


def contour2d(fobj, lb, ub, paths=None, n=90, height=430, title=None, dim=2):
    xs, ys, Z = grid_eval(fobj, lb, ub, n, dim)
    fig = go.Figure(go.Contour(x=xs, y=ys, z=np.log10(1 + Z), colorscale="Viridis", showscale=True,
                               colorbar=dict(title="log10(1+f)"), line_width=0.4,
                               hovertemplate="x1=%{x:.2f}<br>x2=%{y:.2f}<br>log10(1+f)=%{z:.2f}<extra></extra>"))
    opt = fobj.opt_coord
    fig.add_trace(go.Scatter(x=[opt], y=[opt], mode="markers", name="Global minimum",
                             marker=dict(symbol="star", size=14, color=FOOD_COLOR, line=dict(color="black", width=1))))
    for algo, P in (paths or {}).items():
        P = np.asarray(P)
        fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode="lines+markers", name=f"{algo} best-so-far path",
                                 line=dict(color=ALGO_COLORS[algo], width=2), marker=dict(size=4)))
    style(fig, title or f"{fobj.name} – 2-D contour", height, "x₁", "x₂")
    fig.update_xaxes(range=[lb, ub]); fig.update_yaxes(range=[lb, ub], scaleanchor="x")
    return fig


def surface3d(fobj, lb, ub, paths=None, n=70, height=520, title=None, log_z=True):
    xs, ys, Z = grid_eval(fobj, lb, ub, n)
    zz = np.log10(1 + Z) if log_z else Z
    fig = go.Figure(go.Surface(x=xs, y=ys, z=zz, colorscale="Viridis", opacity=0.92, showscale=False,
                               contours=dict(z=dict(show=True, usecolormap=True, project_z=True))))
    for algo, P in (paths or {}).items():
        P = np.asarray(P)[:, :2]
        z = fobj(np.column_stack([P, np.tile(fobj.optimum(2)[2:], (len(P), 1))]) if P.shape[1] > 2 else P)
        z = np.log10(1 + z) if log_z else z
        fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=z + (0.02 * np.ptp(zz)), mode="lines+markers",
                                   name=f"{algo} best-so-far path", line=dict(color=ALGO_COLORS[algo], width=6),
                                   marker=dict(size=3, color=ALGO_COLORS[algo])))
    style(fig, title or f"{fobj.name} – 3-D surface", height)
    fig.update_layout(scene=dict(xaxis_title="x₁", yaxis_title="x₂",
                                 zaxis_title="log10(1+f)" if log_z else "f(x)", bgcolor="#0b1020"),
                      margin=dict(l=0, r=0, t=50, b=0))
    return fig
