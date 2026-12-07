import streamlit as st
from .helpers import hero, card


def render():
    hero("SSA vs HHO – Nature-Inspired Optimization Dashboard",
         "Comparative Performance Analysis of Salp Swarm Algorithm and Harris Hawks Optimization for Numerical Optimization Problems")
    st.markdown("### What is Nature-Inspired Computing?")
    st.write("Nature-inspired computing (NIC) designs algorithms by imitating processes found in nature – swarms, flocks, evolution, "
             "immune systems. For optimisation problems where gradients are unavailable, the landscape is rugged, or many local optima exist, "
             "NIC **metaheuristics** use a population of candidate solutions that cooperate, move through the search space and gradually "
             "concentrate on promising regions.")
    c1, c2 = st.columns(2)
    with c1:
        card("<span class='tag tag-ssa'>SSA</span> <b>Salp Swarm Algorithm</b> (Mirjalili et al., 2017)<br><br>"
             "Salps are barrel-shaped sea animals that form long chains. The salp at the front is the <b>leader</b>, the others are "
             "<b>followers</b> that move by following the salp in front. In the algorithm the chain moves towards a <b>food source</b> "
             "(the best solution found so far). The leader explores around the food source with a shrinking step; followers average "
             "their position with the salp ahead of them.", "ssa")
    with c2:
        card("<span class='tag tag-hho'>HHO</span> <b>Harris Hawks Optimization</b> (Heidari et al., 2019)<br><br>"
             "Harris hawks hunt in teams (the 'surprise pounce'). They first search for the rabbit (<b>exploration</b>), then "
             "encircle it with one of <b>four besiege strategies</b>, depending on the rabbit's remaining <b>escape energy</b> and its "
             "chance to escape. Rapid dives follow Lévy-flight patterns to cut off the escape.", "hho")
    st.markdown("### Objective of this project")
    st.write("Implement both algorithms from their original formulations, run them under **identical experimental conditions** "
             "(population, dimensions, evaluation budget, paired initial populations, many independent runs) and decide – from "
             "measured data only – which algorithm performs better on each benchmark function and why.")
    st.markdown("### Exploration vs exploitation")
    a, b = st.columns(2)
    a.markdown("**Exploration** = searching widely (large steps, high diversity) to discover the region of the global optimum and avoid local optima.")
    b.markdown("**Exploitation** = searching locally (small steps, low diversity) around good solutions to refine accuracy.")
    st.write("Good optimisers start with mostly exploration and shift gradually to exploitation. In SSA this shift is driven by the "
             "parameter **c1**; in HHO by the **escape energy E**. The dashboard measures it with a population-diversity index.")
    st.markdown("### How to use this dashboard")
    st.markdown("1. **Algorithm Theory / Benchmarks** – learn the algorithms and functions.\n"
                "2. **Parameter Configuration** – choose population, budget, runs, seed and algorithm parameters.\n"
                "3. **Live Simulation** – watch both populations move side by side.\n"
                "4. **Performance Evaluation** – run the multi-run experiment (≥ 30 runs), then explore graphs, statistics, sensitivity, final comparison and the PDF report.")
    st.caption("Every number and graph in the analysis pages is computed from actual simulation runs; nothing is hard-coded.")
