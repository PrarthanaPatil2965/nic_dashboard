"""
MODULE 5 - Movement visualisation.
Every trace is drawn from the optimiser's recorded snapshots, i.e. from the REAL position
updates of the algorithm (nothing is faked or randomly animated).
"""
import numpy as np
import plotly.graph_objects as go
from core.hho import STRATEGIES
from .colors import *
from .landscape import grid_eval


def make_projector(P, mode):
    """Return a function mapping D-dim points to 2-D. Fitness is always computed in D dims."""
    if mode == "first2" or P.shape[1] <= 2:
        return lambda A: np.atleast_2d(A)[:, :2]
    mu = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - mu, full_matrices=False)
    V = Vt[:2].T
    return lambda A: (np.atleast_2d(A) - mu) @ V


def _segments(A, B):
    x, y = [], []
    for a, b in zip(A, B):
        x += [a[0], b[0], None]; y += [a[1], b[1], None]
    return x, y


def _chain(P):
    return P[:, 0].tolist(), P[:, 1].tolist()


def background(fobj, lb, ub, mode, dim, n=60):
    if mode != "first2":
        return None
    xs, ys, Z = grid_eval(fobj, lb, ub, n, dim)
    return go.Contour(x=xs, y=ys, z=np.log10(1 + Z), colorscale="Viridis", showscale=False, opacity=0.55,
                      line_width=0.3, hoverinfo="skip", name="landscape")


def ssa_traces(s, proj, show_prev=True, show_moves=True):
    P, Q, nl = proj(s["positions"]), proj(s["prev_positions"]), s["n_leaders"]
    mx, my = _segments(Q, P) if show_moves else ([], [])
    cx, cy = _chain(P[nl - 1:])
    F = proj(s["food"])
    return [
        go.Scatter(x=Q[:, 0] if show_prev else [], y=Q[:, 1] if show_prev else [], mode="markers",
                   name="previous positions", marker=dict(size=5, color="#94a3b8", opacity=.35)),
        go.Scatter(x=mx, y=my, mode="lines", name="position update", line=dict(color="#94a3b8", width=1), opacity=.45),
        go.Scatter(x=cx, y=cy, mode="lines", name="follower chain", line=dict(color=SSA_COLOR, width=1.5, dash="dot")),
        go.Scatter(x=P[nl:, 0], y=P[nl:, 1], mode="markers", name="followers",
                   marker=dict(size=9, color=SSA_COLOR, line=dict(color="white", width=.6))),
        go.Scatter(x=P[:nl, 0], y=P[:nl, 1], mode="markers", name="leaders",
                   marker=dict(size=12, symbol="diamond", color="#f0abfc", line=dict(color="white", width=1))),
        go.Scatter(x=F[:, 0], y=F[:, 1], mode="markers", name="food source",
                   marker=dict(size=20, symbol="star", color=FOOD_COLOR, line=dict(color="black", width=1))),
    ]


def hho_traces(s, proj, show_prev=True, show_moves=True, show_encircle=False):
    P, Q = proj(s["positions"]), proj(s["prev_positions"])
    st, R = s["strategy"], proj(s["rabbit"])
    mv = st >= 0
    mx, my = _segments(Q[mv], P[mv]) if show_moves else ([], [])
    dive = st >= 4
    dx, dy = _segments(Q[dive], P[dive])
    sieged = st >= 2
    ex, ey = _segments(P[sieged], np.tile(R, (sieged.sum(), 1))) if show_encircle else ([], [])
    ib = int(np.argmin(s["fitness"]))
    tr = [go.Scatter(x=Q[:, 0] if show_prev else [], y=Q[:, 1] if show_prev else [], mode="markers",
                     name="previous positions", marker=dict(size=5, color="#94a3b8", opacity=.35)),
          go.Scatter(x=mx, y=my, mode="lines", name="position update", line=dict(color="#94a3b8", width=1), opacity=.45),
          go.Scatter(x=ex, y=ey, mode="lines", name="encircling (hawk→rabbit)", line=dict(color="#f87171", width=.8, dash="dot"), opacity=.5),
          go.Scatter(x=dx, y=dy, mode="lines", name="rapid-dive move", line=dict(color="#facc15", width=2.5))]
    for k in range(-1, 6):
        m = st == k
        tr.append(go.Scatter(x=P[m, 0], y=P[m, 1], mode="markers",
                             name="not updated (budget end)" if k == -1 else STRATEGIES[k],
                             marker=dict(size=9, color=STRATEGY_COLORS[k], line=dict(color="white", width=.6)),
                             visible=True if (m.any() or k >= 0) else "legendonly"))
    tr.append(go.Scatter(x=[P[ib, 0]], y=[P[ib, 1]], mode="markers", name="best hawk (current)",
                         marker=dict(size=19, symbol="circle-open", color="white", line=dict(width=2.5))))
    tr.append(go.Scatter(x=R[:, 0], y=R[:, 1], mode="markers", name="rabbit (best-so-far)",
                         marker=dict(size=20, symbol="star", color=FOOD_COLOR, line=dict(color="black", width=1))))
    return tr


def _layout(fig, lb, ub, mode, title, height):
    style(fig, title, height, "x₁" if mode == "first2" else "PC 1", "x₂" if mode == "first2" else "PC 2")
    fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=10)), margin=dict(l=45, r=10, t=45, b=10))
    if mode == "first2":
        fig.update_xaxes(range=[lb, ub]); fig.update_yaxes(range=[lb, ub], scaleanchor="x")
    return fig


def live_figure(algo, opt, bg, mode, opts, height=470):
    s = opt.snapshots[-1]
    proj = make_projector(opt.pos if mode == "pca" else s["positions"], mode)
    tr = ssa_traces(s, proj, opts["prev"], opts["moves"]) if algo == "SSA" else \
        hho_traces(s, proj, opts["prev"], opts["moves"], opts["encircle"])
    fig = go.Figure(([bg] if bg is not None else []) + tr)
    return _layout(fig, opt.lb[0], opt.ub[0], mode,
                   f"{algo} – iteration {s['iteration']}  |  best f = {s['best_fit']:.4e}", height)


def replay_figure(algo, opt, bg, mode, opts, height=520, max_frames=150):
    snaps = opt.snapshots
    if len(snaps) > max_frames:
        idx = np.unique(np.linspace(0, len(snaps) - 1, max_frames).astype(int))
        snaps = [snaps[i] for i in idx]
    def build(s):
        proj = make_projector(s["positions"], mode)
        return ssa_traces(s, proj, opts["prev"], opts["moves"]) if algo == "SSA" else \
            hho_traces(s, proj, opts["prev"], opts["moves"], opts["encircle"])
    first = build(snaps[0])
    off = 1 if bg is not None else 0
    fig = go.Figure(([bg] if bg is not None else []) + first)
    tids = list(range(off, off + len(first)))
    fig.frames = [go.Frame(data=build(s), traces=tids, name=str(i),
                           layout=go.Layout(title_text=f"{algo} – iteration {s['iteration']} | best f = {s['best_fit']:.4e}"))
                  for i, s in enumerate(snaps)]
    _layout(fig, opt.lb[0], opt.ub[0], mode, f"{algo} replay", height)
    fig.update_layout(
        updatemenus=[dict(type="buttons", x=0, y=-0.02, showactive=False, buttons=[
            dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=120, redraw=True), fromcurrent=True)]),
            dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
        sliders=[dict(x=0.15, len=0.85, y=-0.02, steps=[dict(method="animate", label=str(snaps[i]["iteration"]),
                      args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for i in range(len(snaps))])])
    return fig
