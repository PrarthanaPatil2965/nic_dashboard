"""
MODULE 1 - Salp Swarm Algorithm (Mirjalili et al., 2017, Advances in Engineering Software 114:163-191)

Equations implemented
  c1 = c1_max * exp(-(4 l / L)^2)                                  (Eq. 3.2, c1_max = 2)
  Leader:   x_j = F_j + c1((ub_j - lb_j) c2 + lb_j)   if c3 >= 0.5  (Eq. 3.1)
            x_j = F_j - c1((ub_j - lb_j) c2 + lb_j)   if c3 <  0.5
  Follower: x_i = 0.5 (x_i + x_{i-1})                               (Eq. 3.4)
  F = best solution found so far (food source).
As in the authors' reference code the first half of the chain are leaders, the rest
followers (leader_fraction = 0.5). Positions are clipped to [lb, ub].
"""
import numpy as np
from .base import BaseOptimizer


class SSA(BaseOptimizer):
    name = "SSA"
    DEFAULTS = dict(c1_max=2.0, leader_fraction=0.5, food_init="best")

    def _init_state(self):
        p = self.params
        self.n_leaders = int(np.clip(round(p["leader_fraction"] * self.N), 1, self.N))
        if p["food_init"] == "random":           # documented deviation (optional)
            self.food = self.rng.uniform(self.lb, self.ub)
            self.food_fit = float(self._evaluate(self.food)[0])
            if self.food_fit < self.best_fit:
                self.best_fit, self.best_pos = self.food_fit, self.food.copy()
        else:
            j = int(np.argmin(self.fit))
            self.food, self.food_fit = self.pos[j].copy(), float(self.fit[j])
        self.c1 = np.nan

    def _progress(self):
        if self.schedule_basis == "evaluations":
            return min(1.0, self.evals / self.max_evals)
        return min(1.0, (self.iteration + 1) / self.max_iter)

    def _step(self):
        N, D, rng = self.N, self.dim, self.rng
        m = min(N, self.max_evals - self.evals)          # respect the evaluation budget exactly
        if m < 1:
            self._finished = True
            return
        self.c1 = self.params["c1_max"] * np.exp(-(4.0 * self._progress()) ** 2)
        nl = min(self.n_leaders, m)
        c2 = rng.random((nl, D))
        c3 = rng.random((nl, D))
        move = self.c1 * ((self.ub - self.lb) * c2 + self.lb)
        self.pos[:nl] = np.where(c3 >= 0.5, self.food + move, self.food - move)
        for i in range(self.n_leaders, m):               # followers chain to predecessor
            self.pos[i] = 0.5 * (self.pos[i] + self.pos[i - 1])
        self.pos[:m] = self._clip(self.pos[:m])
        self.fit[:m] = self._evaluate(self.pos[:m])
        self._update_best(self.pos[:m], self.fit[:m])
        j = int(np.argmin(self.fit[:m]))
        if self.fit[j] < self.food_fit:                  # food source = best so far
            self.food, self.food_fit = self.pos[j].copy(), float(self.fit[j])

    def _extra_snapshot(self):
        return dict(n_leaders=self.n_leaders, food=self.food.copy(), c1=self.c1)
