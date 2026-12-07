"""
MODULE 8 - Statistical analysis & automatic comparison
Everything here is computed from ExperimentResult (measured data only).
"""
import numpy as np
import pandas as pd
from scipy import stats

from .benchmarks import BENCHMARKS

TIE_ATOL = 1e-12


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["function", "algorithm"])
    s = g.agg(mean=("best_fitness", "mean"), median=("best_fitness", "median"),
              best=("best_fitness", "min"), worst=("best_fitness", "max"),
              std=("best_fitness", "std"), mean_time_s=("time_s", "mean"),
              mean_evals=("evals", "mean"), mean_iterations=("iterations", "mean"),
              success_rate_pct=("success", lambda x: 100 * x.mean()),
              mean_fe_to_target=("fe_to_target", "mean"), mean_auc_log=("auc_log", "mean"),
              mean_improvement_pct=("improvement_pct", "mean"), runs=("run", "count")).reset_index()
    s["std"] = s["std"].fillna(0.0)
    return s


def wilcoxon_paired(a, b, alpha=0.05):
    """Paired Wilcoxon signed-rank test, a = SSA values, b = HHO values (lower is better)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    nz = d[d != 0]
    out = dict(n=len(d), n_nonzero=len(nz), alpha=alpha)
    if len(nz) == 0:
        out.update(statistic=0.0, p_value=1.0, w_plus=0.0, w_minus=0.0, effect_r=0.0)
    else:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        ranks = stats.rankdata(np.abs(nz))
        wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        out.update(statistic=float(res.statistic), p_value=float(res.pvalue), w_plus=float(wp),
                   w_minus=float(wm), effect_r=float((wp - wm) / (wp + wm)))
    out["significant"] = bool(out["p_value"] < alpha)
    out["median_diff"] = float(np.median(d))
    # d = SSA - HHO ; positive => SSA has the larger (worse) value
    if not out["significant"]:
        out["better"] = "No significant difference"
    else:
        out["better"] = "HHO" if out["w_plus"] > out["w_minus"] else "SSA"
    return out


def interpret_wilcoxon(func, w, metric="fitness"):
    if w["n_nonzero"] == 0:
        return (f"On {func}, SSA and HHO produced identical {metric} in every paired run, so no difference can be tested (p = 1).")
    if w["significant"]:
        return (f"On {func}, the Wilcoxon test gives W = {w['statistic']:.1f}, p = {w['p_value']:.2e} < {w['alpha']}: "
                f"the difference in {metric} is statistically significant and {w['better']} has the lower (better) values "
                f"in the paired comparison (rank-biserial r = {w['effect_r']:+.2f}).")
    return (f"On {func}, W = {w['statistic']:.1f}, p = {w['p_value']:.3f} >= {w['alpha']}: there is no statistically "
            f"significant difference in {metric} between SSA and HHO at this sample size (n = {w['n']}).")


def wilcoxon_table(result, metric="best_fitness"):
    rows = []
    for f in result.cfg.functions:
        a, b = result.metric(f, "SSA", metric), result.metric(f, "HHO", metric)
        w = wilcoxon_paired(a, b)
        rows.append(dict(function=f, metric=metric, statistic=w["statistic"], p_value=w["p_value"],
                         significant=w["significant"], better=w["better"], effect_r=w["effect_r"],
                         interpretation=interpret_wilcoxon(f, w, "execution time" if metric == "time_s" else "final fitness")))
    return pd.DataFrame(rows)


def common_target_convergence(result):
    """
    Fair convergence-speed metric: in every paired run the TARGET is the worse of the two
    final errors; we then count how many evaluations each algorithm needed to reach it.
    """
    rows = []
    for f in result.cfg.functions:
        fmin = BENCHMARKS[f].f_min
        for k in range(result.cfg.n_runs):
            ra, rh = result.raw[(f, "SSA")][k], result.raw[(f, "HHO")][k]
            ea, eh = ra["best"] - fmin, rh["best"] - fmin
            target = max(ea[-1], eh[-1])
            fa = ra["evals"][np.flatnonzero(ea <= target)[0]]
            fh = rh["evals"][np.flatnonzero(eh <= target)[0]]
            rows.append(dict(function=f, run=k, SSA=fa, HHO=fh))
    return pd.DataFrame(rows)


def _cmp(a, b, lower_better=True, atol=TIE_ATOL):
    if abs(a - b) <= atol:
        return "Tie"
    return "SSA" if ((a < b) == lower_better) else "HHO"


def final_comparison(result):
    s = summarize(result.runs).set_index(["function", "algorithm"])
    conv = common_target_convergence(result).groupby("function")[["SSA", "HHO"]].mean()
    rows = []
    for f in result.cfg.functions:
        a, h = s.loc[(f, "SSA")], s.loc[(f, "HHO")]
        w = wilcoxon_paired(result.metric(f, "SSA", "best_fitness"), result.metric(f, "HHO", "best_fitness"))
        crit = {"Better fitness (mean)": _cmp(a["mean"], h["mean"]),
                "Faster convergence": _cmp(conv.loc[f, "SSA"], conv.loc[f, "HHO"], atol=0.5),
                "More consistent (std)": _cmp(a["std"], h["std"]),
                "Less execution time": _cmp(a["mean_time_s"], h["mean_time_s"], atol=0.0)}
        sc = {k: sum(v == k for v in crit.values()) for k in ("SSA", "HHO")}
        overall = "Tie" if sc["SSA"] == sc["HHO"] else ("SSA" if sc["SSA"] > sc["HHO"] else "HHO")
        rows.append(dict(function=f, **crit, SSA_wins=sc["SSA"], HHO_wins=sc["HHO"], Overall=overall,
                         fitness_significant=w["significant"], wilcoxon_p=w["p_value"],
                         mean_fe_SSA=conv.loc[f, "SSA"], mean_fe_HHO=conv.loc[f, "HHO"]))
    return pd.DataFrame(rows)


def overall_verdict(comp):
    sa, hh = int((comp.Overall == "SSA").sum()), int((comp.Overall == "HHO").sum())
    n = len(comp)
    if sa == hh:
        return f"Across {n} benchmark function(s) the two algorithms are tied overall (SSA {sa} – HHO {hh})."
    w = "SSA" if sa > hh else "HHO"
    return (f"Under these experimental conditions {w} performed better overall: it won {max(sa, hh)} of {n} "
            f"benchmark function(s) (SSA {sa} – HHO {hh}).")


def function_discussion(func, row, summ):
    """Evidence-based text. Mechanisms are stated as possible explanations, not proven facts."""
    b = BENCHMARKS[func]
    a, h = summ.loc[(func, "SSA")], summ.loc[(func, "HHO")]
    txt = (f"**{func}** ({b.modality}; {b.properties.lower()}). Measured mean fitness: SSA = {a['mean']:.3e}, "
           f"HHO = {h['mean']:.3e}; success rate SSA = {a['success_rate_pct']:.0f}%, HHO = {h['success_rate_pct']:.0f}%. "
           f"Winner on fitness: **{row['Better fitness (mean)']}**.")
    if row["Better fitness (mean)"] == "HHO":
        why = ("Possible reasons: HHO's energy-driven switch gives a long exploration phase followed by besieging, and its "
               "Lévy-flight rapid dives with greedy acceptance can escape poor regions; every hawk keeps its own position "
               "unless an improvement is found in the dive strategies.")
    elif row["Better fitness (mean)"] == "SSA":
        why = ("Possible reasons: SSA's single decaying parameter c1 and the chain of followers that average with their "
               "predecessors contract the swarm smoothly around the food source, which suits landscapes where a steady "
               "contraction towards the best solution is enough.")
    else:
        why = "Both algorithms reached practically the same accuracy, so the function does not separate them."
    if "multimodal" in b.modality.lower():
        why += " Because this function is multimodal, differences are mostly explained by how well each method keeps diversity early and escapes local optima."
    elif "Unimodal" in b.modality:
        why += " Because this function has a single basin, differences are mostly explained by exploitation speed and precision."
    return txt + " " + why
