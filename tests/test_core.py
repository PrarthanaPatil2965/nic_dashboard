"""Run with:  pytest -q"""
import numpy as np
import pytest
from core.benchmarks import BENCHMARKS
from core.config import ExperimentConfig
from core.experiment import build_optimizer, run_experiment, paired_init
from core.analysis import wilcoxon_paired, summarize, final_comparison


@pytest.mark.parametrize("name", list(BENCHMARKS))
@pytest.mark.parametrize("dim", [2, 10])
def test_known_global_minimum(name, dim):
    b = BENCHMARKS[name]
    assert b(b.optimum(dim))[0] == pytest.approx(b.f_min, abs=1e-12)
    rng = np.random.default_rng(0)
    assert np.all(b(rng.uniform(b.lb, b.ub, (50, dim))) > b.f_min)


@pytest.mark.parametrize("algo", ["SSA", "HHO"])
def test_budget_bounds_and_monotone(algo):
    cfg = ExperimentConfig(pop_size=20, max_iter=40, dim=5)
    o = build_optimizer(algo, cfg, "Rastrigin", 5, 0).run()
    assert o.evals <= cfg.max_evals and o.evals >= cfg.max_evals - 1
    assert np.all(np.diff(o.hist_best) <= 0)                       # best-so-far never worsens
    assert np.all(o.pos >= o.lb) and np.all(o.pos <= o.ub)         # bounds respected


@pytest.mark.parametrize("algo", ["SSA", "HHO"])
def test_converges_on_sphere(algo):
    cfg = ExperimentConfig(pop_size=30, max_iter=200, dim=10)
    o = build_optimizer(algo, cfg, "Sphere", 10, 0).run()
    assert o.best_fit < 1e-3                                       # validation vs known minimum 0


def test_reproducible_and_paired():
    cfg = ExperimentConfig(max_iter=30, dim=4)
    a = build_optimizer("HHO", cfg, "Ackley", 4, 3).run().best_fit
    b = build_optimizer("HHO", cfg, "Ackley", 4, 3).run().best_fit
    assert a == b
    s = build_optimizer("SSA", cfg, "Ackley", 4, 3); h = build_optimizer("HHO", cfg, "Ackley", 4, 3)
    assert np.allclose(s.init_positions, h.init_positions)         # identical start for both algorithms


def test_hho_strategies_cover_population():
    cfg = ExperimentConfig(max_iter=30, dim=3)
    o = build_optimizer("HHO", cfg, "Sphere", 3, 0, record_trajectory=True).run()
    assert o.total_strategy_counts.sum() > 0
    assert o.total_strategy_counts[:2].sum() > 0 and o.total_strategy_counts[2:].sum() > 0


def test_wilcoxon():
    rng = np.random.default_rng(1)
    a = rng.normal(5, 1, 30); b = a - 1 - rng.random(30)
    assert wilcoxon_paired(a, b)["significant"] and wilcoxon_paired(a, b)["better"] == "HHO"
    assert wilcoxon_paired(a, a)["p_value"] == 1.0


def test_experiment_pipeline():
    cfg = ExperimentConfig(max_iter=30, dim=3, n_runs=5, functions=["Sphere", "Rastrigin"])
    r = run_experiment(cfg)
    assert len(r.runs) == 2 * 5 * 2
    comp = final_comparison(r)
    assert set(comp.Overall) <= {"SSA", "HHO", "Tie"}
    assert (summarize(r.runs)["runs"] == 5).all()
