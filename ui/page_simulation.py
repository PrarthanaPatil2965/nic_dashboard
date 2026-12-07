"""Live side-by-side simulation. Frames are produced by stepping the real algorithms."""
import time
import numpy as np
import streamlit as st
from core.benchmarks import BENCHMARKS
from core.experiment import build_optimizer
from core.hho import STRATEGIES
from viz import animation, charts
from .helpers import hero, get_cfg, show_plot


def _metrics(items):
    return "".join(f'<div class="metric"><span>{k}</span><b>{v}</b></div>' for k, v in items)


def _ssa_items(o):
    s = o.snapshots[-1]
    return [("Iteration", o.iteration), ("Evaluations", f"{o.evals}/{o.max_evals}"), ("Best fitness", f"{o.best_fit:.4e}"),
            ("Compute time", f"{o.elapsed:.3f} s"), ("c1", "-" if np.isnan(s["c1"]) else f"{s['c1']:.3f}"),
            ("Leaders / followers", f"{o.n_leaders} / {o.N - o.n_leaders}")]


def _hho_items(o):
    s = o.snapshots[-1]
    c = s["counts"]
    if o.iteration == 0 or c.sum() == 0:
        active = "– (initial population)"
    else:
        k = int(np.argmax(c)); active = f"{STRATEGIES[k]} ({c[k]}/{c.sum()})"
    phase = "–" if c.sum() == 0 else ("Exploration" if c[:2].sum() > c[2:].sum() else "Exploitation")
    return [("Iteration", o.iteration), ("Evaluations", f"{o.evals}/{o.max_evals}"), ("Best fitness", f"{o.best_fit:.4e}"),
            ("Compute time", f"{o.elapsed:.3f} s"), ("Dominant strategy", active), ("Phase", phase)]


def _new_sim(cfg, func, dim):
    sim = dict(func=func, dim=dim, running=True, bg={})
    for a in ("SSA", "HHO"):
        o = build_optimizer(a, cfg, func, dim, run=0, record_trajectory=True)
        o.initialize()
        sim[a] = o
    return sim


def render():
    hero("Live Simulation & Movement Visualisation",
         "SSA and HHO run simultaneously from the same initial population; every frame shows real position updates")
    cfg = get_cfg()
    sim = st.session_state.get("sim")
    locked = sim is not None

    c1, c2, c3, c4 = st.columns(4)
    func = c1.selectbox("Function", list(BENCHMARKS), disabled=locked, index=1 if not locked else list(BENCHMARKS).index(sim["func"]))
    dim = c2.slider("Simulation dimension", 2, 30, 2 if not locked else sim["dim"], disabled=locked,
                    help="D = 2 shows the true landscape. For D > 2 fitness uses all D dimensions; the plot is a 2-D projection.")
    fps = c3.slider("Animation speed (frames/s)", 1, 30, 8)
    ipf = c4.slider("Iterations per frame", 1, 10, 1)
    mode = "first2"
    o1, o2, o3, o4 = st.columns(4)
    if dim > 2:
        mode = {"First two variables (x₁, x₂) on landscape slice": "first2", "PCA projection of the population": "pca"}[
            o1.selectbox("Projection (D>2)", ["First two variables (x₁, x₂) on landscape slice", "PCA projection of the population"])]
    opts = dict(prev=o2.checkbox("Show previous positions", True), moves=o3.checkbox("Show movement vectors", True),
                encircle=o4.checkbox("HHO: show encircling lines", False))
    st.caption(f"Population N = {cfg.pop_size}, budget = {cfg.max_evals} evaluations (same for both). Change them on the *Parameter Configuration* page. "
               f"'Compute time' counts only time spent inside the algorithm.")

    b = st.columns(5)
    if b[0].button("▶ Start", type="primary"):
        st.session_state["sim"] = sim = _new_sim(cfg, func, dim)
    if b[1].button("⏸ Pause") and sim:
        sim["running"] = False
    if b[2].button("⏯ Resume") and sim:
        sim["running"] = True
    if b[3].button("⏭ Step") and sim:
        sim["running"] = False
        for a in ("SSA", "HHO"):
            sim[a].step()
    if b[4].button("↺ Reset"):
        st.session_state.pop("sim", None)
        st.rerun()

    if not sim:
        st.info("Press **Start** to launch both algorithms. For D = 2 the salps/hawks move on the actual contour of the function.")
        return
    if mode == "pca" and sim["dim"] <= 2:
        mode = "first2"
    fobj = BENCHMARKS[sim["func"]]
    if mode not in sim["bg"]:
        lb, ub = cfg.bounds_for(fobj, sim["dim"])
        sim["bg"][mode] = animation.background(fobj, lb[0], ub[0], mode, sim["dim"])
    bg = sim["bg"][mode]

    L, R = st.columns(2)
    with L:
        st.markdown('<span class="tag tag-ssa">SSA</span> leader ◆ · followers ● · food ★ · chain ┄', unsafe_allow_html=True)
        ssa_m, ssa_p = st.empty(), st.empty()
    with R:
        st.markdown('<span class="tag tag-hho">HHO</span> hawks coloured by active strategy · rabbit ★ · best hawk ◯', unsafe_allow_html=True)
        hho_m, hho_p = st.empty(), st.empty()
    conv_p = st.empty()
    strat_p = st.empty()

    def draw():
        n = st.session_state["frame"] = st.session_state.get("frame", 0) + 1
        so, ho = sim["SSA"], sim["HHO"]
        ssa_m.markdown(_metrics(_ssa_items(so)), unsafe_allow_html=True)
        hho_m.markdown(_metrics(_hho_items(ho)), unsafe_allow_html=True)
        show_plot(animation.live_figure("SSA", so, bg, mode, opts), key=f"s{n}", container=ssa_p)
        show_plot(animation.live_figure("HHO", ho, bg, mode, opts), key=f"h{n}", container=hho_p)
        show_plot(charts.live_convergence(so, ho), key=f"c{n}", container=conv_p)
        show_plot(charts.hho_strategy_usage(ho), key=f"u{n}", container=strat_p)

    draw()
    if sim["running"]:
        while not (sim["SSA"].done and sim["HHO"].done):
            for _ in range(ipf):
                for a in ("SSA", "HHO"):
                    sim[a].step()
            draw()
            time.sleep(1.0 / fps)
        sim["running"] = False
        st.rerun()
    if sim["SSA"].done and sim["HHO"].done:
        st.success(f"Finished. Final best fitness – SSA: {sim['SSA'].best_fit:.4e}, HHO: {sim['HHO'].best_fit:.4e} "
                   f"(global minimum = {fobj.f_min}). This is one run; use the multi-run experiment for conclusions.")
    if st.checkbox("🎞 Show replay with timeline slider (recorded trajectory)"):
        t1, t2 = st.tabs(["SSA replay", "HHO replay"])
        with t1:
            show_plot(animation.replay_figure("SSA", sim["SSA"], bg, mode, opts), key="rp_s")
        with t2:
            show_plot(animation.replay_figure("HHO", sim["HHO"], bg, mode, opts), key="rp_h")
