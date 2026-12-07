"""
Experiment configuration shared by every module (one object = one experiment).
"""
from dataclasses import dataclass, field
import numpy as np
from .benchmarks import FUNCTION_NAMES

DEFAULT_SSA = dict(c1_max=2.0, leader_fraction=0.5, food_init="best")
DEFAULT_HHO = dict(e1_init=2.0, e0_max=1.0, energy_decay="linear",
                   jump_scale=2.0, levy_beta=1.5, strategy_mode="all")


@dataclass
class ExperimentConfig:
    pop_size: int = 30
    max_iter: int = 200
    dim: int = 10
    functions: list = field(default_factory=lambda: list(FUNCTION_NAMES))
    n_runs: int = 30
    seed: int = 42
    use_default_bounds: bool = True
    custom_lb: float = -10.0
    custom_ub: float = 10.0
    success_threshold: float = 1e-3
    schedule_basis: str = "evaluations"      # "evaluations" or "iterations"
    ssa: dict = field(default_factory=lambda: dict(DEFAULT_SSA))
    hho: dict = field(default_factory=lambda: dict(DEFAULT_HHO))

    @property
    def max_evals(self):
        """Equal objective-function-evaluation budget for BOTH algorithms."""
        return int(self.pop_size * self.max_iter)

    def bounds_for(self, fobj, dim=None):
        dim = dim or self.dim
        if self.use_default_bounds:
            lo, hi = fobj.lb, fobj.ub
        else:
            lo, hi = self.custom_lb, self.custom_ub
        return np.full(dim, float(lo)), np.full(dim, float(hi))

    def modifications(self):
        """Human-readable list of every setting that departs from the ORIGINAL papers."""
        m = []
        if self.schedule_basis == "evaluations":
            m.append("Control schedules (c1 for SSA, E for HHO) use progress = evaluations used / budget "
                     "(equals l/L for SSA; keeps HHO's decay aligned with the shared evaluation budget).")
        s, h = self.ssa, self.hho
        if s["leader_fraction"] != 0.5:
            m.append(f"SSA leader fraction = {s['leader_fraction']} (reference code uses 0.5; the paper's text uses 1 leader).")
        if s["c1_max"] != 2.0:
            m.append(f"SSA c1 amplitude = {s['c1_max']} (original: 2).")
        if s["food_init"] != "best":
            m.append("SSA food source starts at a random point (original: best initial salp).")
        if h["energy_decay"] != "linear":
            m.append(f"HHO energy decay = {h['energy_decay']} (original: linear).")
        if h["strategy_mode"] != "all":
            m.append(f"HHO exploitation forced to '{h['strategy_mode']}' (original: chosen by r and |E|).")
        if h["e1_init"] != 2.0 or h["e0_max"] != 1.0:
            m.append(f"HHO energy: E = {h['e1_init']}*E0*(1-t/T), E0 in U(-{h['e0_max']},{h['e0_max']}) (original 2 and 1).")
        if h["jump_scale"] != 2.0:
            m.append(f"HHO jump strength J = {h['jump_scale']}(1-r5) (original 2).")
        if h["levy_beta"] != 1.5:
            m.append(f"HHO Levy beta = {h['levy_beta']} (original 1.5).")
        if not self.use_default_bounds:
            m.append("Custom search bounds are used for all functions.")
        return m
