"""
MODULE 2 - Harris Hawks Optimization (Heidari et al., 2019, Future Generation Computer Systems 97:849-872)

E = 2 E0 (1 - t/T),  E0 ~ U(-1, 1)        escape energy of the rabbit
|E| >= 1 -> EXPLORATION
   q >= 0.5 : X = X_rand - r1 |X_rand - 2 r2 X|
   q <  0.5 : X = (X_rabbit - X_mean) - r3 (LB + r4 (UB - LB))
|E| <  1 -> EXPLOITATION (r = chance of escape, J = 2(1 - r5) jump strength)
   r >= 0.5, |E| >= 0.5 : soft besiege   X = dX - E |J X_rabbit - X|
   r >= 0.5, |E| <  0.5 : hard besiege   X = X_rabbit - E |dX|
   r <  0.5, |E| >= 0.5 : soft besiege + progressive rapid dives
                          Y = X_rabbit - E|J X_rabbit - X|,  Z = Y + S*LF(D)
   r <  0.5, |E| <  0.5 : hard besiege + progressive rapid dives
                          Y = X_rabbit - E|J X_rabbit - X_mean|, Z = Y + S*LF(D)
   (move to Y if F(Y)<F(X), else to Z if F(Z)<F(X), else stay)
LF(x) = 0.01 u sigma / |v|^(1/beta), sigma from Gamma functions (Levy flight, beta = 1.5).

Implementation notes (not changes to the maths):
 * The population is updated synchronously (vectorised) using the rabbit and the
   population mean from the start of the iteration.
 * Z is only evaluated when Y fails, so the evaluation count is exact.
 * Rapid-dive hawks cost 1-2 evaluations, so HHO may complete fewer iterations than
   SSA within the same evaluation budget - this is reported, not hidden.
"""
import math
import numpy as np
from .base import BaseOptimizer

STRATEGIES = {0: "Exploration (random hawk)", 1: "Exploration (rabbit & mean)", 2: "Soft besiege",
              3: "Hard besiege", 4: "Soft besiege + rapid dives", 5: "Hard besiege + rapid dives"}
_FORCED = {"soft besiege": 2, "hard besiege": 3, "soft besiege + rapid dives": 4, "hard besiege + rapid dives": 5}


class HHO(BaseOptimizer):
    name = "HHO"
    DEFAULTS = dict(e1_init=2.0, e0_max=1.0, energy_decay="linear", jump_scale=2.0,
                    levy_beta=1.5, strategy_mode="all")

    def _init_state(self):
        self.last_strategy = np.full(self.N, -1)
        self.last_E = np.zeros(self.N)
        self.strategy_counts = np.zeros(6, int)
        self.total_strategy_counts = np.zeros(6, int)

    def _progress(self):
        if self.schedule_basis == "evaluations":
            return min(1.0, self.evals / self.max_evals)
        return min(1.0, self.iteration / self.max_iter)

    def _energy_factor(self, p):
        e1, mode = self.params["e1_init"], self.params["energy_decay"]
        if mode == "quadratic":
            return e1 * (1 - p) ** 2
        if mode == "exponential":
            return e1 * math.exp(-4.0 * p)
        return e1 * (1 - p)                              # original (linear)

    def _levy(self, n):
        beta = self.params["levy_beta"]
        sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
                 (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
        u = self.rng.normal(0, sigma, (n, self.dim))
        v = self.rng.normal(0, 1, (n, self.dim))
        return 0.01 * u / np.abs(v) ** (1 / beta)

    def _step(self):
        N, D, rng, p = self.N, self.dim, self.rng, self.params
        R = self.max_evals - self.evals
        m = min(N, R // 2)                    # worst case 2 evaluations per hawk
        if m < 1:
            self._finished = True
            return
        X, fX = self.pos[:m].copy(), self.fit[:m].copy()
        rabbit, Xm = self.best_pos.copy(), self.pos.mean(axis=0)
        E = self._energy_factor(self._progress()) * rng.uniform(-p["e0_max"], p["e0_max"], m)
        q, r, r1, r2, r3, r4, r5 = (rng.random(m) for _ in range(7))
        aE = np.abs(E)

        strat = np.select([(r >= .5) & (aE >= .5), (r >= .5) & (aE < .5),
                           (r < .5) & (aE >= .5), (r < .5) & (aE < .5)], [2, 3, 4, 5])
        if p["strategy_mode"] in _FORCED:     # optional study mode (documented deviation)
            strat = np.full(m, _FORCED[p["strategy_mode"]])
        expl = aE >= 1
        strat[expl] = np.where(q[expl] >= .5, 0, 1)

        Ec, J = E[:, None], p["jump_scale"] * (1 - r5)[:, None]
        dX = rabbit - X
        new, newfit = X.copy(), fX.copy()
        Xrand = self.pos[rng.integers(0, N, m)]

        a = strat == 0
        new[a] = Xrand[a] - r1[a, None] * np.abs(Xrand[a] - 2 * r2[a, None] * X[a])
        b = strat == 1
        new[b] = (rabbit - Xm) - r3[b, None] * (self.lb + r4[b, None] * (self.ub - self.lb))
        c = strat == 2
        new[c] = dX[c] - Ec[c] * np.abs(J[c] * rabbit - X[c])
        d = strat == 3
        new[d] = rabbit - Ec[d] * np.abs(dX[d])
        new = self._clip(new)

        plain = np.flatnonzero(a | b | c | d)           # moves without greedy selection
        if plain.size:
            newfit[plain] = self._evaluate(new[plain])

        ie = np.flatnonzero((strat == 4) | (strat == 5))  # progressive rapid dives
        if ie.size:
            base = np.where((strat[ie] == 4)[:, None], X[ie], Xm)
            Y = self._clip(rabbit - Ec[ie] * np.abs(J[ie] * rabbit - base))
            fY = self._evaluate(Y)
            ok = fY < fX[ie]
            new[ie[ok]], newfit[ie[ok]] = Y[ok], fY[ok]
            bad = ie[~ok]
            new[bad], newfit[bad] = X[bad], fX[bad]
            if bad.size:
                Z = self._clip(Y[~ok] + rng.random((bad.size, D)) * self._levy(bad.size))
                fZ = self._evaluate(Z)
                okz = fZ < fX[bad]
                new[bad[okz]], newfit[bad[okz]] = Z[okz], fZ[okz]

        self.pos[:m], self.fit[:m] = new, newfit
        self._update_best(new, newfit)
        self.last_strategy = np.full(N, -1)
        self.last_strategy[:m] = strat
        self.last_E = np.zeros(N)
        self.last_E[:m] = E
        self.strategy_counts = np.bincount(strat, minlength=6)
        self.total_strategy_counts += self.strategy_counts

    def _extra_snapshot(self):
        return dict(strategy=self.last_strategy.copy(), counts=self.strategy_counts.copy(),
                    E=self.last_E.copy(), rabbit=self.best_pos.copy())
