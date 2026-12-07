import streamlit as st
import pandas as pd
from core.experiment import run_experiment
from core.analysis import summarize, common_target_convergence
from .helpers import hero, get_cfg, need_results


def render():
    hero("Performance Evaluation", "Multiple independent paired runs – every metric is computed from actual results")
    cfg = get_cfg()
    n_total = len(cfg.functions) * cfg.n_runs * 2
    st.write(f"Planned experiment: **{len(cfg.functions)} function(s) × {cfg.n_runs} runs × 2 algorithms = {n_total} optimisation runs**, "
             f"D = {cfg.dim}, N = {cfg.pop_size}, budget = {cfg.max_evals:,} evaluations per run.")
    if cfg.n_runs < 30:
        st.warning("Fewer than 30 independent runs are configured. The assignment requires at least 30 for the statistical analysis.")
    if st.button("🚀 Run experiment", type="primary"):
        bar, txt = st.progress(0.0), st.empty()
        def cb(p, msg):
            bar.progress(min(p, 1.0)); txt.caption(msg)
        st.session_state["result"] = run_experiment(cfg, progress_cb=cb)
        bar.empty(); txt.empty()
        st.success(f"Experiment finished in {st.session_state['result'].total_time:.1f} s.")
    res = need_results()
    if res is None:
        return
    runs, summ = res.runs, summarize(res.runs)
    conv = common_target_convergence(res).groupby("function")[["SSA", "HHO"]].mean()
    st.markdown("### Summary metrics (D = %d, %d runs)" % (res.dim, res.cfg.n_runs))
    fsel = st.selectbox("Function", res.cfg.functions)
    d = summ[summ.function == fsel].set_index("algorithm")
    rows = {
        "1. Best fitness": d["best"], "2. Average fitness": d["mean"], "3. Worst fitness": d["worst"], "4. Median fitness": d["median"],
        "5. Standard deviation": d["std"], "6. Execution time (s, mean)": d["mean_time_s"],
        "7a. Convergence: evaluations to reach common target": pd.Series({"SSA": conv.loc[fsel, "SSA"], "HHO": conv.loc[fsel, "HHO"]}),
        "7b. Convergence: mean log10 error along the curve (lower = faster)": d["mean_auc_log"],
        "8. Objective evaluations (mean)": d["mean_evals"], "8b. Iterations completed (mean)": d["mean_iterations"],
        "9. Success rate (%)": d["success_rate_pct"]}
    tbl = pd.DataFrame(rows).T[["SSA", "HHO"]]
    st.dataframe(tbl)
    st.caption(f"Success = final error ≤ {res.cfg.success_threshold:g}.  Common target = the worse of the two final errors in each paired run (fair convergence-speed metric). "
               "HHO may complete fewer iterations than SSA within the same evaluation budget because rapid-dive hawks use extra evaluations.")
    st.markdown("### All functions")
    show = summ.drop(columns=["runs"]).copy()
    st.dataframe(show, hide_index=True)
    st.markdown("### Validation against known global minima")
    v = summ[["function", "algorithm", "best", "mean"]].copy()
    v["known f*"] = 0.0
    v["best error |f−f*|"] = v["best"]
    st.dataframe(v[["function", "algorithm", "known f*", "best error |f−f*|"]], hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download all runs (CSV)", runs.to_csv(index=False).encode(), "ssa_hho_runs.csv", "text/csv")
    c2.download_button("⬇ Download summary (CSV)", summ.to_csv(index=False).encode(), "ssa_hho_summary.csv", "text/csv")
