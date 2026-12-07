# SSA vs HHO – Nature-Inspired Computing Dashboard (NIC AAT)

Interactive Streamlit dashboard that implements **Salp Swarm Algorithm (SSA)** and **Harris Hawks Optimization (HHO)**
from their original papers, animates both populations side by side, runs paired multi-run experiments on four
benchmark functions, performs Wilcoxon tests, sensitivity / scalability studies and exports CSV + a detailed PDF report.
No result is hard-coded – every number comes from an actual run.

## Folder structure
```
nic_dashboard/
├── app.py                     # Module 7  – Streamlit entry point (sidebar navigation)
├── requirements.txt
├── .streamlit/config.toml     # dark theme
├── core/                      # pure Python (no Streamlit) – can be used in notebooks
│   ├── benchmarks.py          # Module 3  – Sphere, Rastrigin, Rosenbrock, Ackley
│   ├── base.py                # shared optimiser base: evaluation counting, timing, history, snapshots
│   ├── ssa.py                 # Module 1  – Salp Swarm Algorithm
│   ├── hho.py                 # Module 2  – Harris Hawks Optimization
│   ├── config.py              # experiment configuration + list of deviations from the papers
│   ├── experiment.py          # Module 4  – paired multi-run comparison engine
│   ├── analysis.py            # Module 8  – statistics, Wilcoxon, automatic winners
│   ├── sensitivity.py         # Module 9  – parameter grids & scalability
│   └── report.py              # Module 10 – PDF report (ReportLab)
├── viz/
│   ├── animation.py           # Module 5  – movement visualisation from real snapshots
│   ├── charts.py              # Module 6  – interactive Plotly graphs
│   ├── landscape.py           # contour / 3-D surfaces
│   ├── mpl_plots.py           # Matplotlib figures for the PDF
│   └── colors.py              # SSA = cyan, HHO = orange
├── ui/                        # one file per dashboard page (A–K)
└── tests/test_core.py         # Module 10 – automated validation
```

## Installation
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10+ is recommended.

## Run
```bash
streamlit run app.py
```
The app opens at http://localhost:8501.

## Suggested workflow
1. **C. Parameter Configuration** – defaults: N = 30, T = 200, D = 10, 30 runs, seed 42.
2. **E. Live Simulation** – press *Start*; use Pause/Resume/Step/Reset, speed and projection controls.
3. **F. Performance Evaluation** – *Run experiment* (≈ 10 s with the defaults).
4. **G–J** – graphs, statistics, sensitivity/scalability studies, automatic final comparison.
5. **K. Report** – generate the PDF; download CSV files.

## Scientific design (what makes the comparison fair)
* Same N, D, bounds and **evaluation budget (N × T)** for both algorithms; run *k* starts from the **same initial population**.
* Seeds derive from (base seed, run, function, dimension, algorithm) → fully reproducible.
* SSA: Eq. 3.1/3.2/3.4 of Mirjalili et al. (2017); first half of the chain are leaders as in the authors' code.
* HHO: all equations of Heidari et al. (2019) incl. four besiege strategies and Lévy flight (β = 1.5).
* HHO's rapid dives cost 1–2 evaluations per hawk, so HHO may complete fewer *iterations* than SSA in the same budget (shown in the results).
* Default control schedule uses progress = evaluations / budget (identical to *l/L* for SSA); switch to *iterations* on the configuration page for the literal *t/T*. Every non-original setting is listed in the dashboard and the PDF.
* Winners (fitness, convergence, consistency, time, overall) and conclusions are computed from the data; ties are reported as ties.

## Testing
```bash
pytest -q
```
Checks known global minima, bounds, evaluation budget, monotone best-so-far, convergence on Sphere, reproducibility,
paired initial populations, HHO strategy usage, Wilcoxon test and the full pipeline.

## Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and run `pip install -r requirements.txt` |
| Flowcharts do not show | They render client-side; check the browser is not blocking scripts/CDN |
| Animation is slow | Lower the population size, use *Iterations per frame* > 1, or disable movement vectors |
| Experiment takes long | Reduce runs, dimension or iterations (the app runs in pure Python) |
| PDF button does nothing | Run the experiment first (page F), then generate the PDF |
| `use_container_width` warnings | Harmless; the app uses `width="stretch"` with a fallback for older Streamlit |
| Port in use | `streamlit run app.py --server.port 8502` |
