import streamlit as st
from core.benchmarks import BENCHMARKS
from viz.landscape import contour2d, surface3d
from .helpers import hero, show_plot


def render():
    hero("Benchmark Functions", "Known global minima allow validation of both algorithms")
    name = st.selectbox("Select benchmark function", list(BENCHMARKS))
    b = BENCHMARKS[name]
    c1, c2 = st.columns([1, 1])
    with c1:
        st.latex(b.latex)
        st.markdown(f"**Description:** {b.description}")
        st.markdown(f"**Type:** {b.modality}  \n**Global minimum:** f(x*) = {b.f_min} at x* = ({b.opt_coord}, …, {b.opt_coord})  \n"
                    f"**Standard search bounds:** [{b.lb}, {b.ub}]ᴰ")
    with c2:
        st.markdown("**Summary table**")
        import pandas as pd
        st.dataframe(pd.DataFrame([{"Function": k, "Bounds": f"[{v.lb}, {v.ub}]", "f*": v.f_min, "x*": v.opt_coord, "Type": v.modality}
                                   for k, v in BENCHMARKS.items()]), hide_index=True)
    t1, t2 = st.tabs(["2-D contour", "3-D surface"])
    with t1:
        show_plot(contour2d(b, b.lb, b.ub), key="bm_c")
        st.caption("Colour = log10(1+f). Star = global minimum. For D > 2 the plane x₁–x₂ is shown with all other variables fixed at their optimal value.")
    with t2:
        logz = st.checkbox("Log-scale height (log10(1+f))", True)
        show_plot(surface3d(b, b.lb, b.ub, log_z=logz), key="bm_s")
