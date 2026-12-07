"""
Shared base class for SSA and HHO.

* Counts every objective-function evaluation (the fair-comparison budget).
* Measures the time spent INSIDE the algorithm (not in the GUI).
* Records the convergence curve, population diversity and (optionally) full
  position snapshots - these snapshots are what the dashboard animates, so every
  animated movement is a REAL position update.
"""
import time
import numpy as np


class BaseOptimizer:
    name = "Base"
    DEFAULTS = {}

    def __init__(self, func, dim, lb, ub, pop_size, max_evals, seed=0, init_positions=None,
                 max_iter=None, schedule_basis="evaluations", record_trajectory=False, params=None):
        self.func = func
        self.dim = int(dim)
        self.lb = np.broadcast_to(np.asarray(lb, float), (self.dim,)).copy()
        self.ub = np.broadcast_to(np.asarray(ub, float), (self.dim,)).copy()
        self.N = int(pop_size)
        self.max_evals = int(max_evals)
        self.max_iter = int(max_iter) if max_iter else max(1, self.max_evals // self.N)
        self.rng = np.random.default_rng(seed)
        self.init_positions = init_positions
        self.schedule_basis = schedule_basis
        self.record_trajectory = record_trajectory
        self.params = {**self.DEFAULTS, **(params or {})}
        self.evals = 0
        self.iteration = 0
        self.elapsed = 0.0
        self.best_fit = np.inf
        self.best_pos = None
        self.hist_best, self.hist_evals, self.hist_div, self.hist_best_pos = [], [], [], []
        self.snapshots = []
        self._finished = False
        self.initialized = False

    # ---------------- helpers ----------------
    def _evaluate(self, X):
        X = np.atleast_2d(X)
        self.evals += len(X)
        return np.asarray(self.func(X), dtype=float)

    def _clip(self, X):
        return np.clip(X, self.lb, self.ub)

    def _update_best(self, X, f):
        j = int(np.argmin(f))
        if f[j] < self.best_fit:
            self.best_fit = float(f[j])
            self.best_pos = X[j].copy()

    def _diversity(self):
        """Mean absolute deviation from the median position, relative to the search range."""
        return float(np.mean(np.abs(np.median(self.pos, axis=0) - self.pos)) / np.mean(self.ub - self.lb))

    def _progress(self):
        raise NotImplementedError

    def _extra_snapshot(self):
        return {}

    @property
    def done(self):
        return self._finished or self.evals >= self.max_evals

    # ---------------- life cycle ----------------
    def initialize(self):
        t0 = time.perf_counter()
        if self.init_positions is not None:
            self.pos = self._clip(np.array(self.init_positions, float))
        else:
            self.pos = self.rng.uniform(self.lb, self.ub, (self.N, self.dim))
        self.prev_pos = self.pos.copy()
        self.fit = self._evaluate(self.pos)
        self._update_best(self.pos, self.fit)
        self._init_state()
        self.elapsed += time.perf_counter() - t0
        self.initialized = True
        self._record()

    def _init_state(self):
        pass

    def step(self):
        if not self.initialized:
            self.initialize()
            return
        if self.done:
            return
        t0 = time.perf_counter()
        self.prev_pos = self.pos.copy()
        self._step()
        self.iteration += 1
        self.elapsed += time.perf_counter() - t0
        self._record()

    def _record(self):
        self.hist_best.append(self.best_fit)
        self.hist_evals.append(self.evals)
        self.hist_div.append(self._diversity())
        self.hist_best_pos.append(self.best_pos.copy())
        if self.record_trajectory:
            snap = dict(iteration=self.iteration, evals=self.evals, positions=self.pos.copy(),
                        prev_positions=self.prev_pos.copy(), fitness=self.fit.copy(),
                        best_pos=self.best_pos.copy(), best_fit=self.best_fit)
            snap.update(self._extra_snapshot())
            self.snapshots.append(snap)

    def run(self):
        self.initialize()
        while not self.done:
            self.step()
        return self
