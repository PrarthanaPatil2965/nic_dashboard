import streamlit as st
import numpy as np
from core.benchmarks import BENCHMARKS
from core.sensitivity import PARAMS, run_grid, run_scalability
from viz import charts
from .helpers import hero, get_cfg, show_plot

DEFAULTS = {"pop_size": "10, 20, 30, 50", "max_iter": "50, 100, 200, 300", "dim": "2, 5, 10, 20", "ssa.c1_max": "0.5, 1, 2, 3",
            "ssa.leader_fraction": "0.1, 0.3, 0.5, 0.8", "hho.e1_init": "1, 1.5, 2, 3", "hho.levy_beta": "1.2, 1.5, 1.8",
            "hho.jump_scale": "1, 1.5, 2, 3"}


def _parse(text, kind):
    try:
        vals = [float(t) for t in text.split(",") if t.strip()]
    except ValueError:
        return []
    return [int(v) for v in vals] if kind == "int" else vals


def render():
    hero("Parameter Sensitivity & Scalability", "How do population, iterations, dimension and algorithm parameters change fitness, convergence, time and consistency?")
    cfg = get_cfg()
    st.markdown("### 1. Two-parameter sensitivity grid (heat-maps)")
    st.caption("Algorithm-specific parameters only affect their own algorithm (e.g. SSA c1 does not change HHO).")
    c1, c2, c3 = st.columns(3)
    func = c1.selectbox("Function", cfg.functions)
    xn = c2.selectbox("X-axis parameter", list(PARAMS), 0)
    yn = c3.selectbox("Y-axis parameter", list(PARAMS), 1)
    xk, xkind = PARAMS[xn]; yk, ykind = PARAMS[yn]
    d1, d2, d3 = st.columns(3)
    xt = d1.text_input(f"{xn} values", DEFAULTS[xk], key="xv_" + xk)
    yt = d2.text_input(f"{yn} values", DEFAULTS[yk], key="yv_" + yk)
    nr = d3.slider("Runs per cell", 3, 30, 5)
    xv, yv = _parse(xt, xkind), _parse(yt, ykind)
    if st.button("🔬 Run sensitivity grid", type="primary"):
        if xk == yk or not xv or not yv:
            st.error("Choose two different parameters and valid comma-separated numbers.")
        else:
            bar = st.progress(0.0, "starting …")
            df = run_grid(cfg, func, xk, xv, yk, yv, nr, progress_cb=lambda p, m: bar.progress(min(p, 1.0), m))
            bar.empty()
            st.session_state["sens"] = dict(df=df, xlabel=xn, ylabel=yn, func=func, runs=nr)
    sens = st.session_state.get("sens")
    if sens:
        df, xl, yl = sens["df"], sens["xlabel"], sens["ylabel"]
        st.success(f"Showing grid for **{sens['func']}** ({sens['runs']} runs per cell; other settings from the configuration page).")
        met = st.radio("Metric", ["Mean fitness (log10)", "Consistency – std (log10)", "Execution time (s)", "Convergence – mean log10 error along curve", "Success rate (%)"], horizontal=True)
        col, log = {"Mean fitness (log10)": ("mean", True), "Consistency – std (log10)": ("std", True), "Execution time (s)": ("time_s", False),
                    "Convergence – mean log10 error along curve": ("auc_log", False), "Success rate (%)": ("success", False)}[met]
        a, b = st.columns(2)
        with a:
            show_plot(charts.heatmap(df, "SSA", col, xl, yl, f"SSA – {met}", log, "Teal"), key="sh_a")
        with b:
            show_plot(charts.heatmap(df, "HHO", col, xl, yl, f"HHO – {met}", log, "Oranges"), key="sh_b")
        show_plot(charts.advantage_heatmap(df, xl, yl, "Which algorithm is better in each cell?"), key="sh_c")
        import plotly.graph_objects as go
        from viz.colors import style, ALGO_COLORS
        fig = go.Figure()
        for algo in ("SSA", "HHO"):
            for yval, g in df[df.algorithm == algo].groupby("y"):
                g = g.sort_values("x")
                fig.add_trace(go.Scatter(x=g["x"], y=np.maximum(g[col], 1e-16) if log else g[col], mode="lines+markers",
                                         name=f"{algo}, {yl}={yval}", line=dict(color=ALGO_COLORS[algo], dash=["solid", "dash", "dot", "dashdot"][list(df.y.unique()).index(yval) % 4])))
        style(fig, f"Comparative lines – {met}", 400, xl, met)
        if log:
            fig.update_yaxes(type="log")
        show_plot(fig, key="sh_l")

    st.markdown("---")
    st.markdown("### 2. Scalability across problem dimensions")
    s1, s2, s3 = st.columns([2, 1, 1])
    dims = s1.multiselect("Dimensions", [2, 5, 10, 20, 30, 50, 100], [2, 5, 10, 20, 30])
    sr = s2.slider("Runs per dimension", 3, 30, 10)
    if s3.button("📈 Run scalability study", type="primary") and dims:
        bar = st.progress(0.0, "starting …")
        df = run_scalability(cfg, sorted(dims), sr, progress_cb=lambda p, m: bar.progress(min(p, 1.0), m))
        bar.empty()
        st.session_state["scal"] = df
    scal = st.session_state.get("scal")
    if scal is not None:
        ff = st.selectbox("Function", sorted(scal["function"].unique()), key="sc_f")
        a, b = st.columns(2)
        with a:
            show_plot(charts.line_vs_dim(scal, ff, "mean", "mean fitness", True), key="sc1")
            show_plot(charts.line_vs_dim(scal, ff, "std", "std of fitness", True), key="sc3")
        with b:
            show_plot(charts.line_vs_dim(scal, ff, "mean_time_s", "mean time (s)"), key="sc2")
            show_plot(charts.line_vs_dim(scal, ff, "success_rate_pct", "success rate (%)"), key="sc4")
