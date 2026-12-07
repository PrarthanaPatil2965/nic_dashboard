import pandas as pd
import streamlit as st
from core.analysis import summarize, wilcoxon_table
from .helpers import hero, need_results


def render():
    hero("Statistical Analysis", "Descriptive statistics and the paired Wilcoxon signed-rank test")
    res = need_results()
    if res is None:
        return
    if res.cfg.n_runs < 30:
        st.warning(f"Only {res.cfg.n_runs} runs – at least 30 independent runs are required for this analysis.")
    s = summarize(res.runs)
    st.markdown("### Descriptive statistics of the final fitness")
    st.dataframe(s[["function", "algorithm", "mean", "median", "best", "worst", "std", "runs"]].rename(
        columns={"best": "minimum", "worst": "maximum"}), hide_index=True)
    st.markdown("### Wilcoxon signed-rank test (paired, two-sided, α = 0.05)")
    st.write("Run k of SSA and run k of HHO share the same initial population, so values are *paired*. "
             "H₀: the median of the paired differences (SSA − HHO) is zero.")
    metric = st.radio("Compare", ["Final fitness", "Execution time"], horizontal=True)
    w = wilcoxon_table(res, "best_fitness" if metric == "Final fitness" else "time_s")
    st.dataframe(w.drop(columns=["metric", "interpretation"]).rename(columns={
        "statistic": "test statistic W", "p_value": "p-value", "significant": "significant (p<0.05)", "better": "better algorithm", "effect_r": "rank-biserial r"}),
        hide_index=True)
    st.markdown("### Interpretation")
    for t in w["interpretation"]:
        st.markdown("- " + t)
    st.caption("W = smaller of the positive/negative rank sums. A tiny p-value means the paired difference is unlikely to be chance. "
               "Statistical significance does not by itself measure practical importance – check the effect size r (−1…+1) and the box plots.")
