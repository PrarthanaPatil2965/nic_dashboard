"""
MODULE 4 - Experimental comparison engine
-----------------------------------------
Runs SSA and HHO on the same functions with
  * the same population size, dimension, bounds and evaluation budget,
  * the same random initial population for run k (paired design -> Wilcoxon),
  * reproducible seeds derived from (base seed, run, function, dimension).
Everything reported later is computed from the raw records stored here.
"""
import time
from dataclasses import replace
import copy
import numpy as np
import pandas as pd

from .benchmarks import BENCHMARKS
from .ssa import SSA
from .hho import HHO
from .config import ExperimentConfig

ALGOS = ["SSA", "HHO"]
_CLS = {"SSA": SSA, "HHO": HHO}
LOG_FLOOR = 1e-16


def paired_init(cfg, fidx, dim, run, fobj):
    ss = np.random.SeedSequence([cfg.seed, run, fidx, dim, 0])
    lb, ub = cfg.bounds_for(fobj, dim)
    return np.random.default_rng(ss).uniform(lb, ub, (cfg.pop_size, dim))


def build_optimizer(algo, cfg, fname, dim, run, record_trajectory=False):
    fobj = BENCHMARKS[fname]
    fidx = list(BENCHMARKS).index(fname)
    lb, ub = cfg.bounds_for(fobj, dim)
    seed = np.random.SeedSequence([cfg.seed, run, fidx, dim, 1 + ALGOS.index(algo)])
    return _CLS[algo](func=fobj, dim=dim, lb=lb, ub=ub, pop_size=cfg.pop_size, max_evals=cfg.max_evals,
                      seed=seed, init_positions=paired_init(cfg, fidx, dim, run, fobj),
                      max_iter=cfg.max_iter, schedule_basis=cfg.schedule_basis,
                      record_trajectory=record_trajectory,
                      params=cfg.ssa if algo == "SSA" else cfg.hho)


def step_curve_on_grid(evals, vals, grid):
    idx = np.clip(np.searchsorted(np.asarray(evals), grid, side="right") - 1, 0, None)
    return np.asarray(vals)[idx]


class ExperimentResult:
    def __init__(self, cfg, runs, raw, grid, total_time, dim):
        self.cfg, self.runs, self.raw, self.grid = cfg, runs, raw, grid
        self.total_time, self.dim = total_time, dim

    def curves(self, func, algo, key="best"):
        """(runs x grid) array of best-so-far *error* (key='best') or diversity (key='div')."""
        fmin = BENCHMARKS[func].f_min
        out = []
        for rec in self.raw[(func, algo)]:
            v = np.asarray(rec[key], float)
            if key == "best":
                v = np.maximum(v - fmin, 0.0)
            out.append(step_curve_on_grid(rec["evals"], v, self.grid))
        return np.array(out)

    def metric(self, func, algo, col):
        d = self.runs
        return d[(d.function == func) & (d.algorithm == algo)].sort_values("run")[col].to_numpy()


def run_experiment(cfg: ExperimentConfig, dim=None, progress_cb=None):
    dim = dim or cfg.dim
    t0 = time.perf_counter()
    grid = np.unique(np.linspace(cfg.pop_size, cfg.max_evals, 200).astype(int))
    raw, rows = {}, []
    total = len(cfg.functions) * cfg.n_runs
    done = 0
    for fname in cfg.functions:
        fobj = BENCHMARKS[fname]
        for algo in ALGOS:
            raw[(fname, algo)] = []
        for run in range(cfg.n_runs):
            for algo in ALGOS:
                opt = build_optimizer(algo, cfg, fname, dim, run).run()
                rec = dict(evals=np.array(opt.hist_evals), best=np.array(opt.hist_best),
                           div=np.array(opt.hist_div))
                raw[(fname, algo)].append(rec)
                err = max(opt.best_fit - fobj.f_min, 0.0)
                hit = np.flatnonzero(rec["best"] - fobj.f_min <= cfg.success_threshold)
                curve = step_curve_on_grid(rec["evals"], np.maximum(rec["best"] - fobj.f_min, LOG_FLOOR), grid)
                f0 = rec["best"][0]
                rows.append(dict(
                    function=fname, algorithm=algo, run=run, dim=dim, best_fitness=opt.best_fit, error=err,
                    time_s=opt.elapsed, evals=opt.evals, iterations=opt.iteration,
                    success=bool(err <= cfg.success_threshold),
                    fe_to_target=float(rec["evals"][hit[0]]) if hit.size else np.nan,
                    auc_log=float(np.mean(np.log10(curve))),
                    initial_best=f0,
                    improvement_pct=float(100 * (f0 - opt.best_fit) / abs(f0)) if f0 != 0 else 0.0,
                    final_diversity=rec["div"][-1]))
            done += 1
            if progress_cb:
                progress_cb(done / total, f"{fname}: run {run + 1}/{cfg.n_runs}")
    return ExperimentResult(cfg, pd.DataFrame(rows), raw, grid, time.perf_counter() - t0, dim)
