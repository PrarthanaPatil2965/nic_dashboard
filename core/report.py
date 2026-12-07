"""
MODULE 10 - PDF report generator (ReportLab + Matplotlib).
All numbers, tables and figures are taken from the ExperimentResult of the current session.
"""
import io
import datetime as dt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether)
from PIL import Image as PILImage

from .benchmarks import BENCHMARKS
from .analysis import summarize, wilcoxon_table, final_comparison, overall_verdict, function_discussion
from viz import mpl_plots as mp

REFERENCES = [
    "Mirjalili, S., Gandomi, A.H., Mirjalili, S.Z., Saremi, S., Faris, H., Mirjalili, S.M. (2017). Salp Swarm Algorithm: A bio-inspired optimizer for engineering design problems. Advances in Engineering Software, 114, 163-191.",
    "Heidari, A.A., Mirjalili, S., Faris, H., Aljarah, I., Mafarja, M., Chen, H. (2019). Harris hawks optimization: Algorithm and applications. Future Generation Computer Systems, 97, 849-872.",
    "Yang, X.-S. (2010). Nature-Inspired Metaheuristic Algorithms (2nd ed.). Luniver Press.",
    "Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics Bulletin, 1(6), 80-83.",
    "Derrac, J., Garcia, S., Molina, D., Herrera, F. (2011). A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms. Swarm and Evolutionary Computation, 1(1), 3-18.",
    "Jamil, M., Yang, X.-S. (2013). A literature survey of benchmark functions for global optimisation problems. Int. J. Mathematical Modelling and Numerical Optimisation, 4(2), 150-194.",
    "Hussain, K., Salleh, M.N.M., Cheng, S., Shi, Y. (2019). On the exploration and exploitation in popular swarm-based metaheuristic algorithms. Neural Computing and Applications, 31, 7665-7683.",
]

SSA_EQS = [r"c_1 = 2\,e^{-(4l/L)^2}",
           r"x_j^1 = F_j + c_1\left((ub_j - lb_j)\,c_2 + lb_j\right),\; c_3 \geq 0.5",
           r"x_j^1 = F_j - c_1\left((ub_j - lb_j)\,c_2 + lb_j\right),\; c_3 < 0.5",
           r"x_j^i = \frac{1}{2}\left(x_j^i + x_j^{i-1}\right),\; i \geq 2 \;\;(followers)"]
HHO_EQS = [r"E = 2E_0\left(1 - \frac{t}{T}\right),\; E_0 \sim U(-1,1)",
           r"|E| \geq 1:\; X(t+1) = X_{rand} - r_1\,|X_{rand} - 2 r_2 X(t)|\;\;(q \geq 0.5)",
           r"|E| \geq 1:\; X(t+1) = (X_{rabbit} - X_m) - r_3\left(LB + r_4(UB-LB)\right)\;\;(q < 0.5)",
           r"Soft\; besiege:\; X(t+1) = \Delta X - E\,|J X_{rabbit} - X(t)|,\; J = 2(1-r_5)",
           r"Hard\; besiege:\; X(t+1) = X_{rabbit} - E\,|\Delta X|",
           r"Rapid\; dives:\; Y = X_{rabbit} - E|J X_{rabbit} - X|,\; Z = Y + S \times LF(D)",
           r"LF(x) = 0.01\,\frac{u\,\sigma}{|v|^{1/\beta}}"]


def _img(buf, width):
    im = PILImage.open(buf); w, h = im.size; buf.seek(0)
    return Image(buf, width=width, height=width * h / w)


def _eq(latex):
    buf = mp.eq_png(latex)
    im = PILImage.open(buf); w, h = im.size; buf.seek(0)
    k = 72.0 / 200 * 1.15
    scale = min(1.0, (16 * cm) / (w * k))
    return Image(buf, width=w * k * scale, height=h * k * scale)


def build_pdf(result, comp=None, wil=None, extras=None) -> bytes:
    cfg = result.cfg
    summ = summarize(result.runs)
    comp = comp if comp is not None else final_comparison(result)
    wil = wil if wil is not None else wilcoxon_table(result)
    sset = summ.set_index(["function", "algorithm"])
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=colors.HexColor("#0e7490"), spaceBefore=10)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#334155"))
    B = ParagraphStyle("B", parent=ss["BodyText"], leading=14, alignment=4)
    SM = ParagraphStyle("SM", parent=B, fontSize=8, leading=10, alignment=0)
    T = ParagraphStyle("T", parent=ss["Title"], fontSize=24, leading=30, textColor=colors.HexColor("#0e7490"))
    story, W = [], 16.5 * cm

    def P(t, s=B):
        story.append(Paragraph(t, s))

    def table(data, colw=None, fs=7.5):
        t = Table(data, colWidths=colw, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e7490")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), fs), ("GRID", (0, 0), (-1, -1), .3, colors.grey),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(t); story.append(Spacer(1, 8))

    # 1 Title page
    story += [Spacer(1, 4 * cm), Paragraph("Comparative Performance Analysis of Salp Swarm Algorithm and Harris Hawks Optimization for Numerical Optimization Problems", T),
              Spacer(1, 1 * cm), Paragraph("Nature-Inspired Computing – Academic Assessment Task (AAT)", ParagraphStyle("c", parent=B, alignment=1, fontSize=13)),
              Spacer(1, 1 * cm), Paragraph(f"Generated on {dt.datetime.now():%d %B %Y, %H:%M} from measured simulation data", ParagraphStyle("c2", parent=B, alignment=1)),
              Paragraph(f"Experiment: {cfg.n_runs} independent runs × {len(cfg.functions)} functions × 2 algorithms, D = {result.dim}, "
                        f"population = {cfg.pop_size}, budget = {cfg.max_evals} evaluations, base seed = {cfg.seed}", ParagraphStyle("c3", parent=B, alignment=1)),
              PageBreak()]

    # 2 Abstract (auto)
    P("1. Abstract", H1)
    P(f"This report compares the Salp Swarm Algorithm (SSA) and Harris Hawks Optimization (HHO) on {len(cfg.functions)} benchmark functions "
      f"({', '.join(cfg.functions)}) using {cfg.n_runs} independent paired runs, an identical population of {cfg.pop_size} agents in {result.dim} dimensions and an identical "
      f"budget of {cfg.max_evals} objective-function evaluations. Performance was assessed with best/mean/worst/median fitness, standard deviation, execution time, "
      f"convergence speed, success rate and the Wilcoxon signed-rank test. {overall_verdict(comp)} All conclusions are derived exclusively from the recorded results.")

    P("2. Introduction", H1)
    P("Nature-inspired computing (NIC) solves difficult optimisation problems by imitating collective behaviour found in nature. Population-based "
      "metaheuristics balance <b>exploration</b> (searching new regions to avoid local optima) and <b>exploitation</b> (refining promising regions). "
      "SSA imitates the chain-like swarming of salps in the ocean, while HHO imitates the cooperative hunting tactics of Harris hawks chasing a rabbit.")
    P("3. Problem statement", H1)
    P("Given an objective f: R<super>D</super> → R and box bounds [lb, ub]<super>D</super>, find x* that minimises f(x). The task is to determine, under equal experimental "
      "conditions, which of SSA and HHO finds better solutions, converges faster, is more consistent and is cheaper to run on benchmark functions with known optima.")
    P("4. Objectives", H1)
    for t in ["Implement SSA and HHO from their original mathematical formulations.", "Evaluate both on Sphere, Rastrigin, Rosenbrock and Ackley functions.",
              "Compare accuracy, convergence, robustness, time and scalability using at least 30 independent runs.", "Test differences with the Wilcoxon signed-rank test and report conclusions from measured data only."]:
        P("• " + t)
    P("5. Literature / background overview", H1)
    P("SSA (Mirjalili et al., 2017) is a swarm optimiser with a single main control parameter c1 and a leader–follower chain. HHO (Heidari et al., 2019) is a "
      "population-based, gradient-free optimiser with an energy-driven transition from exploration to four besiege strategies and Lévy-flight rapid dives. "
      "Both belong to the family of swarm-intelligence algorithms; fair comparison requires equal budgets, repeated runs and non-parametric statistics (Derrac et al., 2011).")

    P("6. Salp Swarm Algorithm", H1)
    P("<b>Inspiration:</b> salps form chains in the ocean; the front salp (leader) is guided by a food source F, and the remaining salps (followers) follow each other. "
      "<b>Leader</b> moves around the food source with an amplitude controlled by c1 (large early = exploration, small late = exploitation). <b>Followers</b> "
      "move to the midpoint between themselves and the salp in front. The food source is the best solution found so far. "
      "<b>Limitations:</b> a single control parameter, followers only move towards their predecessor and contraction may cause premature convergence on multimodal landscapes.")
    P("7. Harris Hawks Optimization", H1)
    P("<b>Inspiration:</b> Harris hawks hunt cooperatively (the 'surprise pounce') and switch tactics according to the escape energy E of the prey. "
      "When |E| ≥ 1 hawks explore; when |E| &lt; 1 they exploit using soft besiege, hard besiege, soft besiege with progressive rapid dives or hard besiege with "
      "progressive rapid dives, depending on |E| and the escape chance r. <b>Limitations:</b> more parameters/branches, extra evaluations in dive strategies and sensitivity to the energy schedule.")
    P("8. Mathematical formulations", H1)
    P("SSA", H2)
    for e in SSA_EQS:
        story.append(_eq(e)); story.append(Spacer(1, 4))
    P("HHO", H2)
    for e in HHO_EQS:
        story.append(_eq(e)); story.append(Spacer(1, 4))

    P("9. Methodology", H1)
    P("For every function and run index k, SSA and HHO start from the <b>same random initial population</b> (paired design) and are given the same evaluation budget. "
      "Each algorithm uses its own seeded random stream derived from (base seed, run, function, dimension, algorithm). Positions are clipped to the bounds. "
      "Execution time measures only the time spent inside the algorithm. Success means |f(x_best) − f*| ≤ ε. Convergence speed is measured as the number of evaluations needed "
      "to reach, in each paired run, the worse of the two final errors (a common target), plus the area under the log-error curve. Statistical comparison uses the two-sided Wilcoxon signed-rank test (α = 0.05) on paired final fitness values.")
    P("10. Experimental setup", H1)
    table([["Setting", "Value"], ["Population size", cfg.pop_size], ["Max iterations (nominal)", cfg.max_iter], ["Evaluation budget (both)", cfg.max_evals],
           ["Dimensions", result.dim], ["Independent runs", cfg.n_runs], ["Base random seed", cfg.seed], ["Success threshold ε", f"{cfg.success_threshold:g}"],
           ["Control-schedule basis", cfg.schedule_basis]], [6 * cm, 6 * cm], 8)
    P("11. Parameter configurations", H1)
    table([["SSA parameter", "Value", "HHO parameter", "Value"]] +
          [[a, str(b), c, str(d)] for (a, b), (c, d) in zip(list(cfg.ssa.items()) + [("", "")] * 3, list(cfg.hho.items()))][:6], [4 * cm, 3.5 * cm, 4.5 * cm, 4 * cm], 8)
    mods = cfg.modifications()
    P("<b>Deviations from the original papers (explicitly identified):</b>")
    for m_ in mods or ["None."]:
        P("• " + m_, SM)

    P("12. Benchmark functions", H1)
    table([["Function", "Bounds", "Global minimum", "Type"]] + [[f, f"[{BENCHMARKS[f].lb}, {BENCHMARKS[f].ub}]",
           f"f = 0 at x = {BENCHMARKS[f].opt_coord}", BENCHMARKS[f].modality] for f in cfg.functions], [3 * cm, 3.5 * cm, 4 * cm, 6 * cm], 8)
    for f in cfg.functions:
        story.append(KeepTogether([Paragraph(f"<b>{f}.</b> {BENCHMARKS[f].description}", SM), _img(mp.landscape_png(BENCHMARKS[f]), 12 * cm), Spacer(1, 6)]))

    P("13. Simulation results", H1)
    rows = [["Function", "Alg.", "Best", "Mean", "Worst", "Median", "Std", "Time (s)", "Evals", "Success %"]]
    for _, r in summ.iterrows():
        rows.append([r["function"], r["algorithm"], f"{r['best']:.2e}", f"{r['mean']:.2e}", f"{r['worst']:.2e}", f"{r['median']:.2e}",
                     f"{r['std']:.2e}", f"{r['mean_time_s']:.4f}", f"{r['mean_evals']:.0f}", f"{r['success_rate_pct']:.0f}"])
    table(rows, None, 7)
    P("14. Graphs and visualisations", H1)
    for f in cfg.functions:
        story.append(KeepTogether([_img(mp.convergence_png(result, f), 11.5 * cm), _img(mp.box_png(result, f), 8 * cm)]))
    story.append(_img(mp.bars_png(summ, "mean_time_s", "Mean execution time", "Seconds"), 11.5 * cm))
    story.append(_img(mp.bars_png(summ, "mean", "Mean final fitness", "Fitness (log)", True), 11.5 * cm))
    story.append(_img(mp.bars_png(summ, "std", "Standard deviation of final fitness", "Std (log)", True), 11.5 * cm))
    story.append(_img(mp.explore_png(result, cfg.functions[0]), 11.5 * cm))

    P("15. Statistical analysis", H1)
    rows = [["Function", "W statistic", "p-value", "Significant (α=0.05)", "Better"]]
    for _, r in wil.iterrows():
        rows.append([r["function"], f"{r['statistic']:.1f}", f"{r['p_value']:.2e}", "Yes" if r["significant"] else "No", r["better"]])
    table(rows, None, 8)
    for _, r in wil.iterrows():
        P("• " + r["interpretation"], SM)

    P("16. Comparative discussion", H1)
    rows = [["Function", "Fitness", "Convergence", "Consistency", "Time", "Overall"]] + [[r["function"], r["Better fitness (mean)"], r["Faster convergence"],
            r["More consistent (std)"], r["Less execution time"], r["Overall"]] for _, r in comp.iterrows()]
    table(rows, None, 8)
    P(overall_verdict(comp))
    for _, r in comp.iterrows():
        P(function_discussion(r["function"], r, sset).replace("**", ""), SM)
    if extras:
        for title, df in extras.items():
            P(title, H2)
            table([list(df.columns)] + [[f"{v:.3g}" if isinstance(v, float) else str(v) for v in row] for row in df.values[:40]], None, 7)

    P("17. Advantages and limitations", H1)
    table([["", "Advantages", "Limitations"],
           ["SSA", "Very simple; one main parameter; low cost per iteration; smooth contraction.", "Premature convergence risk; followers only inherit information from predecessors."],
           ["HHO", "Adaptive exploration→exploitation switching; multiple besiege strategies; Lévy-flight escape from local optima.", "More complex; extra evaluations in rapid dives; behaviour depends on energy schedule."]],
          [2 * cm, 7.2 * cm, 7.2 * cm], 8)
    P("18. Conclusion", H1)
    P(overall_verdict(comp) + " These conclusions hold for the stated settings (dimension, population, budget, seeds) and should not be generalised without further experiments. "
      "The exploration/exploitation curves, convergence plots and Wilcoxon results above provide the supporting evidence.")
    P("19. References", H1)
    for i, r in enumerate(REFERENCES, 1):
        P(f"[{i}] {r}", SM)

    buf = io.BytesIO()
    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
        c.drawString(2 * cm, 1.2 * cm, "NIC AAT – SSA vs HHO"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title="SSA vs HHO comparison").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
