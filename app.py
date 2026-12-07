"""
MODULE 7 - Streamlit entry point:  streamlit run app.py
"""
import streamlit as st
from ui.helpers import CSS, get_cfg
from ui import (page_home, page_theory, page_config, page_benchmarks, page_simulation,
                page_performance, page_graphs, page_stats, page_sensitivity, page_final, page_report)

st.set_page_config(page_title="SSA vs HHO – NIC Dashboard", page_icon="🧬", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

PAGES = {
    "A. Home / Overview": page_home.render,
    "B. Algorithm Theory": page_theory.render,
    "C. Parameter Configuration": page_config.render,
    "D. Benchmark Functions": page_benchmarks.render,
    "E. Live Simulation": page_simulation.render,
    "F. Performance Evaluation": page_performance.render,
    "G. Graphical Comparison": page_graphs.render,
    "H. Statistical Analysis": page_stats.render,
    "I. Parameter Sensitivity": page_sensitivity.render,
    "J. Final Comparison": page_final.render,
    "K. Report Generation": page_report.render,
}

get_cfg()
with st.sidebar:
    st.markdown("## 🧬 NIC AAT")
    st.markdown('<span class="tag tag-ssa">SSA</span> <span class="tag tag-hho">HHO</span>', unsafe_allow_html=True)
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.markdown("---")
    cfg = get_cfg()
    st.caption(f"N = {cfg.pop_size} · T = {cfg.max_iter} · D = {cfg.dim}\n\nBudget = {cfg.max_evals:,} evals · runs = {cfg.n_runs} · seed = {cfg.seed}")
    st.caption("✅ Results available" if st.session_state.get("result") is not None else "⚠️ No experiment run yet")

PAGES[page]()
