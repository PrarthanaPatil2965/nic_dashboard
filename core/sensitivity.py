"""
MODULE 9 - Parameter-sensitivity & scalability studies (heat-maps need grids of runs).
"""
import copy
import numpy as np
import pandas as pd
from .experiment import run_experiment
from .analysis import summarize

PARAMS = {
    "Population size": ("pop_size", "int"), "Max iterations": ("max_iter", "int"),
    "Dimensions": ("dim", "int"),
    "SSA c1 amplitude": ("ssa.c1_max", "float"), "SSA leader fraction": ("ssa.leader_fraction", "float"),
    "HHO initial energy factor": ("hho.e1_init", "float"), "HHO Lévy beta": ("hho.levy_beta", "float"),
    "HHO jump strength scale": ("hho.jump_scale", "float"),
}


def apply_param(cfg, key, value):
    c = copy.deepcopy(cfg)
    if key.startswith("ssa."):
        c.ssa[key[4:]] = value
    elif key.startswith("hho."):
        c.hho[key[4:]] = value
    else:
        setattr(c, key, int(value) if key in ("pop_size", "max_iter", "dim") else value)
    return c


def run_grid(cfg, func, x_key, x_vals, y_key, y_vals, n_runs=5, progress_cb=None):
    rows, total, k = [], len(x_vals) * len(y_vals), 0
    for yv in y_vals:
        for xv in x_vals:
            c = apply_param(apply_param(cfg, x_key, xv), y_key, yv)
            c.functions, c.n_runs = [func], n_runs
            c.dim = max(c.dim, 2)
            res = run_experiment(c)
            s = summarize(res.runs)
            for _, r in s.iterrows():
                rows.append(dict(x=xv, y=yv, algorithm=r["algorithm"], mean=r["mean"], std=r["std"],
                                 time_s=r["mean_time_s"], success=r["success_rate_pct"],
                                 auc_log=r["mean_auc_log"]))
            k += 1
            if progress_cb:
                progress_cb(k / total, f"{x_key}={xv}, {y_key}={yv}")
    return pd.DataFrame(rows)


def run_scalability(cfg, dims, n_runs=10, progress_cb=None):
    frames = []
    for i, d in enumerate(dims):
        c = copy.deepcopy(cfg)
        c.n_runs = n_runs
        res = run_experiment(c, dim=d)
        s = summarize(res.runs)
        s["dim"] = d
        frames.append(s)
        if progress_cb:
            progress_cb((i + 1) / len(dims), f"D = {d}")
    return pd.concat(frames, ignore_index=True)
