import streamlit as st
from .helpers import hero, card

SSA_DOT = """digraph G { rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#164e63", fontcolor=white, color="#22d3ee"];
 start [shape=oval, label="Start"]; init [label="Initialise N salps randomly in [lb, ub]\\nEvaluate fitness"]; food [label="F = best salp (food source)"];
 loop [shape=diamond, fillcolor="#0e7490", label="Budget / l < L ?"]; c1 [label="Update c1 = 2·exp(-(4l/L)²)"];
 lead [label="Leaders: x = F ± c1((ub-lb)c2+lb)"]; fol [label="Followers: x_i = ½(x_i + x_(i-1))"];
 clip [label="Clip to bounds\\nEvaluate fitness"]; upd [label="Update F if better salp found"]; stop [shape=oval, label="Return F"];
 start->init->food->loop; loop->c1 [label="yes"]; c1->lead->fol->clip->upd->loop; loop->stop [label="no"]; }"""

HHO_DOT = """digraph G { rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#7c2d12", fontcolor=white, color="#fb923c"];
 start [shape=oval, label="Start"]; init [label="Initialise N hawks\\nEvaluate; rabbit = best"]; loop [shape=diamond, fillcolor="#9a3412", label="Budget / t < T ?"];
 E [label="E = 2·E0·(1 - t/T)"]; d1 [shape=diamond, fillcolor="#9a3412", label="|E| >= 1 ?"]; expl [label="EXPLORATION\\n(random-hawk / rabbit-mean perch)"];
 d2 [shape=diamond, fillcolor="#9a3412", label="r >= 0.5 ?"]; d3 [shape=diamond, fillcolor="#9a3412", label="|E| >= 0.5 ?"]; d4 [shape=diamond, fillcolor="#9a3412", label="|E| >= 0.5 ?"];
 s1 [label="Soft besiege"]; s2 [label="Hard besiege"]; s3 [label="Soft besiege\\n+ rapid dives (Levy)"]; s4 [label="Hard besiege\\n+ rapid dives (Levy)"];
 upd [label="Evaluate; update rabbit"]; stop [shape=oval, label="Return rabbit"];
 start->init->loop; loop->E [label="yes"]; E->d1; d1->expl [label="yes"]; d1->d2 [label="no"]; d2->d3 [label="yes"]; d2->d4 [label="no"];
 d3->s1 [label="yes"]; d3->s2 [label="no"]; d4->s3 [label="yes"]; d4->s4 [label="no"]; expl->upd; s1->upd; s2->upd; s3->upd; s4->upd; upd->loop; loop->stop [label="no"]; }"""


def render():
    hero("Algorithm Theory", "Biological inspiration, equations, step-by-step working and flowcharts")
    tab1, tab2 = st.tabs(["🟦 Salp Swarm Algorithm", "🟧 Harris Hawks Optimization"])
    with tab1:
        st.markdown("#### Biological inspiration")
        st.write("Salps live in oceans and move in **salp chains** by pumping water through their bodies. Chaining is believed to improve locomotion and foraging.")
        c1, c2 = st.columns(2)
        with c1:
            card("<b>Leader</b> – the front of the chain (in the reference code the first half of the population). It is the only part that "
                 "<i>explores</i>: it moves around the food source with a step size controlled by <b>c1</b>.", "ssa")
        with c2:
            card("<b>Followers</b> – each follower moves to the midpoint between itself and the salp in front of it, so information "
                 "flows down the chain. The <b>food source</b> F is the best solution found so far.", "ssa")
        st.markdown("#### Mathematical equations")
        st.latex(r"c_1 = 2\,e^{-\left(\frac{4l}{L}\right)^2}")
        st.write("**c1** is the only main control parameter: it starts near 2 (large steps → exploration) and decays smoothly to ≈ 0 (small steps → exploitation). *l* = current iteration, *L* = maximum.")
        st.latex(r"x_j^1=\begin{cases}F_j+c_1\big((ub_j-lb_j)c_2+lb_j\big)& c_3\ge 0.5\\[2pt] F_j-c_1\big((ub_j-lb_j)c_2+lb_j\big)& c_3<0.5\end{cases}")
        st.write("Leader update: it jumps to either side of the food source F. c2, c3 are random numbers in [0, 1]; the term (ub−lb)c2+lb is a random point inside the search range scaled by c1.")
        st.latex(r"x_j^i=\tfrac12\left(x_j^i+x_j^{i-1}\right),\qquad i\ge 2")
        st.write("Follower update (from Newton's law of motion x = ½at² + v₀t with v₀ = 0 and t = 1): move half-way towards the salp in front.")
        st.markdown("#### Step-by-step working")
        st.markdown("1. Create N salps randomly in the bounds and evaluate them.\n2. Set the food source F to the best salp.\n3. Each iteration: update c1.\n"
                    "4. Move leaders around F (Eq. 2). 5. Move each follower to the midpoint with its predecessor (Eq. 3).\n"
                    "6. Clip positions to the bounds, evaluate, and replace F if a better salp exists.\n7. Repeat until the evaluation budget is used; return F.")
        st.graphviz_chart(SSA_DOT)
        a, b = st.columns(2)
        a.success("**Advantages**\n\n- Very simple, one main parameter\n- Cheap: exactly N evaluations per iteration\n- Smooth, automatic exploration → exploitation transition")
        b.warning("**Limitations**\n\n- Followers only inherit from the predecessor → fast loss of diversity\n- Can stagnate on multimodal landscapes\n- Sensitive to the c1 schedule")
    with tab2:
        st.markdown("#### Biological inspiration")
        st.write("Harris hawks hunt a rabbit cooperatively in a tactic called the **surprise pounce**. Depending on how much energy the rabbit has left "
                 "and how it tries to escape, the hawks change strategy dynamically.")
        st.markdown("#### Escape energy")
        st.latex(r"E = 2E_0\left(1-\frac{t}{T}\right),\qquad E_0\sim U(-1,1)")
        st.write("The rabbit's energy shrinks as the hunt proceeds. **|E| ≥ 1 → exploration**, **|E| < 1 → exploitation**. Because E0 is random every iteration, the algorithm can still explore late in the run (when |E0|·2(1−t/T) is large enough).")
        st.markdown("#### Exploration phase  (|E| ≥ 1)")
        st.latex(r"X(t+1)=\begin{cases}X_{rand}-r_1\,|X_{rand}-2r_2X(t)| & q\ge 0.5\\ (X_{rabbit}-X_m)-r_3\big(LB+r_4(UB-LB)\big) & q<0.5\end{cases}")
        st.write("Hawks perch either relative to a random other hawk, or relative to the rabbit and the population mean X_m.")
        st.markdown("#### Exploitation phase  (|E| < 1) – four hunting strategies")
        c1, c2 = st.columns(2)
        with c1:
            card("<b>1 Soft besiege</b> (r ≥ 0.5, |E| ≥ 0.5)<br>The rabbit still has energy; hawks encircle softly and tire it.", "hho")
            st.latex(r"X(t+1)=\Delta X-E\,|J X_{rabbit}-X(t)|,\quad J=2(1-r_5)")
            card("<b>2 Hard besiege</b> (r ≥ 0.5, |E| < 0.5)<br>Rabbit is exhausted; hawks pounce directly.", "hho")
            st.latex(r"X(t+1)=X_{rabbit}-E\,|\Delta X|")
        with c2:
            card("<b>3 Soft besiege + progressive rapid dives</b> (r < 0.5, |E| ≥ 0.5)<br>Rabbit can still escape; hawks make zig-zag Lévy dives.", "hho")
            st.latex(r"Y=X_{rabbit}-E|J X_{rabbit}-X|,\quad Z=Y+S\times LF(D)")
            card("<b>4 Hard besiege + progressive rapid dives</b> (r < 0.5, |E| < 0.5)<br>Same dives, but relative to the population mean.", "hho")
            st.latex(r"Y=X_{rabbit}-E|J X_{rabbit}-X_m|,\quad Z=Y+S\times LF(D)")
        st.write("In strategies 3 and 4 the hawk moves to Y if F(Y) < F(X), else to Z if F(Z) < F(X), else stays. The Lévy flight is")
        st.latex(r"LF(x)=0.01\,\frac{u\,\sigma}{|v|^{1/\beta}},\quad \sigma=\left(\frac{\Gamma(1+\beta)\sin(\pi\beta/2)}{\Gamma(\frac{1+\beta}{2})\,\beta\,2^{\frac{\beta-1}{2}}}\right)^{1/\beta},\ \beta=1.5")
        st.markdown("#### Step-by-step working")
        st.markdown("1. Initialise N hawks; rabbit = best hawk.\n2. Each iteration compute the escape energy E for every hawk.\n3. If |E| ≥ 1 explore; otherwise draw r and choose one of the four besiege strategies from r and |E|.\n"
                    "4. Evaluate new positions (dives use greedy selection between X, Y and Z).\n5. Update the rabbit if a better position is found; repeat until the budget is used.")
        st.graphviz_chart(HHO_DOT)
        a, b = st.columns(2)
        a.success("**Advantages**\n\n- Adaptive exploration→exploitation with 4 strategies\n- Lévy dives help escape local optima\n- Greedy selection in dives protects good hawks")
        b.warning("**Limitations**\n\n- More operators/parameters than SSA\n- Dive strategies cost extra evaluations\n- Performance depends on the energy schedule")
    st.markdown("---")
    st.markdown("#### Understanding the mathematics in plain language")
    st.markdown("- **Random numbers (r, q, c2, c3 …)** inject unpredictability so the swarm does not get stuck.\n"
                "- **|x − y| terms** measure how far a hawk is from the rabbit; multiplying by E scales the step: big E → big jumps, small E → fine moves.\n"
                "- **Lévy flight** = mostly small steps with occasional very long jumps, a pattern seen in animal foraging.\n"
                "- **Clipping** keeps every agent inside the search boundaries.")
