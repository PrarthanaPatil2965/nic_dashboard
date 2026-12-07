import streamlit as st
from core.benchmarks import FUNCTION_NAMES
from core.config import ExperimentConfig, DEFAULT_SSA, DEFAULT_HHO
from .helpers import hero, get_cfg, card

HHO_MODES = ["all", "soft besiege", "hard besiege", "soft besiege + rapid dives", "hard besiege + rapid dives"]


def render():
    hero("Parameter Configuration", "Common settings are applied identically to SSA and HHO")
    cfg = get_cfg()
    if st.button("↺ Reset all to defaults"):
        st.session_state["cfg"] = ExperimentConfig()
        st.rerun()
    st.markdown("### Common experimental settings")
    c1, c2, c3 = st.columns(3)
    cfg.pop_size = c1.slider("Population size N", 6, 200, cfg.pop_size, 2)
    cfg.max_iter = c2.slider("Maximum iterations T", 10, 1000, cfg.max_iter, 10)
    cfg.dim = c3.slider("Problem dimensions D", 2, 100, cfg.dim)
    c4, c5, c6 = st.columns(3)
    cfg.n_runs = c4.slider("Independent runs (≥30 recommended)", 3, 100, cfg.n_runs)
    cfg.seed = int(c5.number_input("Random seed", 0, 10**6, cfg.seed))
    cfg.success_threshold = c6.select_slider("Success threshold ε (|f−f*| ≤ ε)", [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
                                              cfg.success_threshold if cfg.success_threshold in [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0] else 1e-3,
                                              format_func=lambda v: f"{v:g}")
    cfg.functions = st.multiselect("Benchmark functions to include in the experiment", FUNCTION_NAMES, cfg.functions) or list(FUNCTION_NAMES)
    cfg.use_default_bounds = st.checkbox("Use each function's standard search bounds", cfg.use_default_bounds)
    if not cfg.use_default_bounds:
        b1, b2 = st.columns(2)
        cfg.custom_lb = b1.number_input("Lower bound (all variables)", value=float(cfg.custom_lb))
        cfg.custom_ub = b2.number_input("Upper bound (all variables)", value=float(cfg.custom_ub))
        if cfg.custom_ub <= cfg.custom_lb:
            st.error("Upper bound must be larger than lower bound."); cfg.custom_ub = cfg.custom_lb + 1
    cfg.schedule_basis = st.radio("Control-schedule basis (c1 for SSA, E for HHO)", ["evaluations", "iterations"],
                                  index=["evaluations", "iterations"].index(cfg.schedule_basis), horizontal=True,
                                  help="'evaluations': progress = evaluations used / budget (default, budget-aligned). 'iterations': progress = t/T exactly as written in the papers; HHO may then end before E reaches 0 because dives consume extra evaluations.")
    card(f"<b>Shared evaluation budget</b> = N × T = <b>{cfg.max_evals:,}</b> objective evaluations for each algorithm and run. "
         f"Both algorithms start every run from the <b>same initial population</b> and use seeds derived from the base seed.")

    st.markdown("### Algorithm-specific parameters")
    a, b = st.columns(2)
    with a:
        st.markdown('<span class="tag tag-ssa">SSA</span>', unsafe_allow_html=True)
        s = cfg.ssa
        s["c1_max"] = st.slider("c1 amplitude (original 2)", 0.5, 4.0, float(s["c1_max"]), 0.1,
                                help="c1 = amplitude · exp(-(4l/L)²)")
        s["leader_fraction"] = st.slider("Population configuration: leader fraction (reference code 0.5)", 0.02, 1.0, float(s["leader_fraction"]), 0.02,
                                         help="Share of the chain that acts as leaders; the rest are followers.")
        s["food_init"] = st.selectbox("Food source initial position", ["best", "random"], index=["best", "random"].index(s["food_init"]),
                                      format_func=lambda v: "Best initial salp (original)" if v == "best" else "Random point (modification)")
    with b:
        st.markdown('<span class="tag tag-hho">HHO</span>', unsafe_allow_html=True)
        h = cfg.hho
        h["e1_init"] = st.slider("Initial escape-energy factor (original 2)", 0.5, 4.0, float(h["e1_init"]), 0.1, help="E = factor · E0 · (1 − t/T)")
        h["e0_max"] = st.slider("Range of E0 ∈ U(−x, x) (original 1)", 0.2, 1.5, float(h["e0_max"]), 0.1)
        h["energy_decay"] = st.selectbox("Energy decay", ["linear", "quadratic", "exponential"], index=["linear", "quadratic", "exponential"].index(h["energy_decay"]),
                                         format_func=lambda v: v + (" (original)" if v == "linear" else " (modification)"))
        h["jump_scale"] = st.slider("Jump-strength scale J = scale·(1−r5) (original 2)", 0.5, 4.0, float(h["jump_scale"]), 0.1)
        h["levy_beta"] = st.slider("Lévy exponent β (original 1.5)", 1.1, 1.9, float(h["levy_beta"]), 0.1)
        h["strategy_mode"] = st.selectbox("Hunting-strategy selection", HHO_MODES, index=HHO_MODES.index(h["strategy_mode"]),
                                          format_func=lambda v: "All four, chosen by r and |E| (original)" if v == "all" else f"Force: {v} (study mode)")
    mods = cfg.modifications()
    if mods:
        st.info("**Differences from the original papers in the current configuration** (reported in the PDF too):\n\n" + "\n".join(f"- {m}" for m in mods))
    st.session_state["cfg"] = cfg
