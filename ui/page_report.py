import streamlit as st
from core.report import build_pdf
from core.analysis import final_comparison, wilcoxon_table, summarize
from .helpers import hero, need_results


def render():
    hero("Report Generation", "Download a detailed PDF with the measured results, graphs and statistics")
    res = need_results()
    if res is None:
        return
    st.write("The PDF contains: title page, abstract, introduction, problem statement, objectives, background, SSA & HHO explanations, "
             "mathematical formulations, methodology, experimental setup, parameter configuration, benchmark functions, simulation results, "
             "graphs, statistical analysis, comparative discussion, advantages/limitations, conclusion and references.")
    extras = {}
    if st.session_state.get("scal") is not None:
        sc = st.session_state["scal"]
        extras["Scalability study (measured)"] = sc[["function", "algorithm", "dim", "mean", "std", "mean_time_s", "success_rate_pct"]]
    if extras:
        st.caption("The scalability results found in this session will be included.")
    if st.button("📄 Generate PDF report", type="primary"):
        with st.spinner("Building report (rendering graphs) …"):
            st.session_state["pdf"] = build_pdf(res, final_comparison(res), wilcoxon_table(res), extras)
    if st.session_state.get("pdf"):
        st.download_button("⬇ Download PDF report", st.session_state["pdf"], "NIC_AAT_SSA_vs_HHO_report.pdf", "application/pdf")
    st.download_button("⬇ Download experimental results (CSV)", res.runs.to_csv(index=False).encode(), "ssa_hho_runs.csv", "text/csv")
    st.download_button("⬇ Download summary statistics (CSV)", summarize(res.runs).to_csv(index=False).encode(), "ssa_hho_summary.csv", "text/csv")
