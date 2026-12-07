import streamlit as st
from core.analysis import summarize, final_comparison, overall_verdict, function_discussion
from .helpers import hero, need_results


def render():
    hero("Final Comparison & Results", "Winners are computed automatically from the experiment – nothing is predetermined")
    res = need_results()
    if res is None:
        return
    comp = final_comparison(res)
    summ = summarize(res.runs).set_index(["function", "algorithm"])
    st.markdown(f"### {overall_verdict(comp)}")
    st.caption(f"Conditions: D = {res.dim}, N = {res.cfg.pop_size}, budget = {res.cfg.max_evals:,} evaluations, {res.cfg.n_runs} paired runs, seed {res.cfg.seed}.")
    show = comp[["function", "Better fitness (mean)", "Faster convergence", "More consistent (std)", "Less execution time", "SSA_wins", "HHO_wins", "Overall",
                 "fitness_significant", "wilcoxon_p"]]
    st.dataframe(show, hide_index=True)
    st.caption("Overall = the algorithm that wins more of the four criteria (fitness, convergence, consistency, time). 'Tie' means equal accuracy (|Δ| ≤ 1e-12) or equal wins. "
               "Faster convergence uses the common-target metric (evaluations needed to reach the worse final error of each paired run).")
    st.markdown("### Per-function discussion")
    for _, r in comp.iterrows():
        with st.expander(f"{r['function']} → overall: {r['Overall']}", expanded=True):
            st.markdown(function_discussion(r["function"], r, summ))
            st.write(f"Evaluations to common target (mean): SSA = {r['mean_fe_SSA']:.0f}, HHO = {r['mean_fe_HHO']:.0f}.")
    st.markdown("### Why can an algorithm win on one function and lose on another?")
    st.markdown(
        "- **Landscape shape** decides which behaviour is rewarded: smooth unimodal bowls (Sphere) reward fast exploitation; "
        "rippled multimodal surfaces (Rastrigin, Ackley) reward diversity and escape moves; narrow curved valleys (Rosenbrock) reward directed, fine moves.\n"
        "- **Search mechanics:** SSA contracts the swarm around the food source through a single schedule (c1) and followers inherit positions from their predecessor – quick and cheap, but diversity drops fast. "
        "HHO switches between exploration and four besiege strategies according to the random escape energy and uses Lévy dives with greedy acceptance, which can keep the search alive longer but costs extra evaluations.\n"
        "- **Dimension, population and budget** change the balance: the same algorithm can rank differently when D, N or the budget change (see the sensitivity page).\n"
        "- These are plausible explanations consistent with the algorithms' equations; the *measured* results above are the evidence, and conclusions apply only to the tested settings.")
