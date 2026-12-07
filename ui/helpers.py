"""Small UI helpers: version-safe plotting, session state, CSS."""
import streamlit as st
from core.config import ExperimentConfig

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#0e7490 0%,#312e81 55%,#9a3412 100%); padding: 1.6rem 1.8rem;
       border-radius: 16px; margin-bottom: 1rem;}
.hero h1 {margin: 0; font-size: 1.9rem; color: white;} .hero p {margin: .3rem 0 0; color: #e0f2fe;}
.card {background:#131a2e; border:1px solid #26304d; border-radius:14px; padding:1rem 1.2rem; margin-bottom:.8rem;}
.ssa {border-left: 5px solid #22d3ee;} .hho {border-left: 5px solid #fb923c;}
.metric {display:inline-block; background:#0b1020; border:1px solid #26304d; border-radius:10px; padding:.35rem .7rem; margin:.15rem .25rem .15rem 0; font-size:.85rem;}
.metric b {color:#e5e9f5;} .metric span {color:#94a3b8; font-size:.72rem; display:block;}
.tag {display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.75rem; font-weight:600;}
.tag-ssa {background:#164e63; color:#67e8f9;} .tag-hho {background:#7c2d12; color:#fdba74;}
</style>
"""


def show_plot(fig, key=None, container=None):
    target = container if container is not None else st
    try:
        target.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        target.plotly_chart(fig, use_container_width=True, key=key)


def get_cfg() -> ExperimentConfig:
    if "cfg" not in st.session_state:
        st.session_state["cfg"] = ExperimentConfig()
    return st.session_state["cfg"]


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def card(html, cls=""):
    st.markdown(f'<div class="card {cls}">{html}</div>', unsafe_allow_html=True)


def need_results():
    """Return the ExperimentResult or show a hint and return None."""
    res = st.session_state.get("result")
    if res is None:
        st.info("No experiment has been run yet. Go to **F. Performance Evaluation** and press **Run experiment**.")
        return None
    if res.cfg != get_cfg():
        st.warning("The configuration was changed after these results were produced. Displayed results belong to the "
                   "settings used at run time – re-run the experiment to update them.")
    return res
