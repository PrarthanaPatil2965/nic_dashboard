import numpy as np
from dataclasses import replace
import streamlit as st
from core.benchmarks import BENCHMARKS
from core.analysis import summarize
from core.experiment import build_optimizer
from viz import charts, landscape
from .helpers import hero, get_cfg, need_results, show_plot


def _best_paths(cfg, func):
    paths = {}
    for a in ("SSA", "HHO"):
        o = build_optimizer(a, cfg, func, 2, 0).run()
        paths[a] = np.array(o.hist_best_pos)[:, :2]
    return paths


def render():
    hero("Graphical Comparison", "Interactive graphs – hover, zoom and toggle legend entries")
    res = need_results()
    if res is None:
        return
    summ = summarize(res.runs)
    f = st.selectbox("Function for per-function graphs", res.cfg.functions)
    tabs = st.tabs(["1 Convergence", "2 Time", "3 Average", "4 Best/Worst", "5 Box plot", "6 Std dev", "7 Improvement",
                    "8 Scalability", "9 Sensitivity", "10 Contour", "11 3-D surface", "Exploration/Exploitation"])
    with tabs[0]:
        show_plot(charts.convergence(res, f), key="g1")
        st.caption("Median over runs with the inter-quartile range as a band; x-axis counts objective evaluations so both algorithms are compared at equal cost.")
    with tabs[1]:
        show_plot(charts.grouped_bar(summ, "mean_time_s", "Mean execution time per run", "Time (s)", err=None), key="g2")
    with tabs[2]:
        show_plot(charts.grouped_bar(summ, "mean", "Average final fitness", "Mean fitness (log scale)", log=True), key="g3")
    with tabs[3]:
        show_plot(charts.best_worst(summ), key="g4")
    with tabs[4]:
        show_plot(charts.boxplot(res.runs, f), key="g5")
    with tabs[5]:
        show_plot(charts.grouped_bar(summ, "std", "Standard deviation of final fitness", "Std (log scale)", log=True), key="g6")
    with tabs[6]:
        show_plot(charts.improvement_within(summ), key="g7a")
        show_plot(charts.improvement_between(summ), key="g7b")
    with tabs[7]:
        scal = st.session_state.get("scal")
        if scal is None:
            st.info("Run the scalability study on page **I. Parameter Sensitivity**.")
        else:
            ff = st.selectbox("Function", sorted(scal["function"].unique()), key="g8f")
            show_plot(charts.line_vs_dim(scal, ff, "mean", "mean fitness", True), key="g8a")
            show_plot(charts.line_vs_dim(scal, ff, "mean_time_s", "mean time (s)"), key="g8b")
    with tabs[8]:
        sens = st.session_state.get("sens")
        if sens is None:
            st.info("Run a parameter grid on page **I. Parameter Sensitivity**.")
        else:
            df, xl, yl = sens["df"], sens["xlabel"], sens["ylabel"]
            show_plot(charts.heatmap(df, "SSA", "mean", xl, yl, f"SSA mean fitness (log10) – {sens['func']}", True), key="g9a")
            show_plot(charts.heatmap(df, "HHO", "mean", xl, yl, f"HHO mean fitness (log10) – {sens['func']}", True), key="g9b")
    cfg = get_cfg()
    with tabs[9]:
        b = BENCHMARKS[f]
        lb, ub = cfg.bounds_for(b, 2)
        c2 = replace(cfg, dim=2)
        show_plot(landscape.contour2d(b, lb[0], ub[0], paths=_best_paths(c2, f), title=f"{f}: best-so-far paths of a single measured 2-D run"), key="g10")
        st.caption("Illustrative but real: one 2-D run of each algorithm (run 0, same initial population, same budget). Not a statistical result.")
    with tabs[10]:
        b = BENCHMARKS[f]
        lb, ub = cfg.bounds_for(b, 2)
        c2 = replace(cfg, dim=2)
        show_plot(landscape.surface3d(b, lb[0], ub[0], paths=_best_paths(c2, f)), key="g11")
    with tabs[11]:
        show_plot(charts.explore_exploit(res, f), key="g12")
        st.caption("Exploration % = population diversity relative to its maximum in the run (Hussain et al., 2019); exploitation % = 100 − exploration %. Mean over runs.")
