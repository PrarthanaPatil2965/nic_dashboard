"""
MODULE 3 - Benchmark functions
------------------------------
Four classic continuous test functions. All of them are VECTORISED: they accept an
array of shape (N, D) (N candidate solutions, D dimensions) and return N fitness
values. All have a known global minimum f* = 0, which lets us validate the
algorithms and compute "error = f(x) - f*".
"""
from dataclasses import dataclass
import numpy as np


def sphere(X):
    X = np.atleast_2d(X)
    return np.sum(X ** 2, axis=1)


def rastrigin(X):
    X = np.atleast_2d(X)
    return 10.0 * X.shape[1] + np.sum(X ** 2 - 10.0 * np.cos(2 * np.pi * X), axis=1)


def rosenbrock(X):
    X = np.atleast_2d(X)
    if X.shape[1] < 2:
        raise ValueError("Rosenbrock needs at least 2 dimensions")
    return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (X[:, :-1] - 1.0) ** 2, axis=1)


def ackley(X):
    X = np.atleast_2d(X)
    d = X.shape[1]
    t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=1) / d))
    t2 = -np.exp(np.sum(np.cos(2 * np.pi * X), axis=1) / d)
    return t1 + t2 + 20.0 + np.e


@dataclass
class Benchmark:
    name: str
    func: callable
    lb: float
    ub: float
    opt_coord: float          # every coordinate of the global minimiser
    f_min: float
    latex: str
    description: str
    modality: str
    properties: str

    def __call__(self, X):
        return self.func(X)

    def optimum(self, dim):
        return np.full(dim, self.opt_coord)


BENCHMARKS = {
    "Sphere": Benchmark(
        "Sphere", sphere, -100.0, 100.0, 0.0, 0.0,
        r"f(\mathbf{x})=\sum_{i=1}^{D} x_i^2",
        "A smooth, convex, bowl-shaped function. It has one minimum and no local traps, "
        "so it mainly tests exploitation (how fast and precisely an algorithm converges).",
        "Unimodal, separable", "Smooth, convex, single basin"),
    "Rastrigin": Benchmark(
        "Rastrigin", rastrigin, -5.12, 5.12, 0.0, 0.0,
        r"f(\mathbf{x})=10D+\sum_{i=1}^{D}\left[x_i^2-10\cos(2\pi x_i)\right]",
        "A sphere with a cosine ripple added. It contains a huge number of regularly "
        "spaced local minima, so it tests the ability to escape local optima (exploration).",
        "Highly multimodal, separable", "Many regular local minima"),
    "Rosenbrock": Benchmark(
        "Rosenbrock", rosenbrock, -30.0, 30.0, 1.0, 0.0,
        r"f(\mathbf{x})=\sum_{i=1}^{D-1}\left[100\,(x_{i+1}-x_i^2)^2+(x_i-1)^2\right]",
        "The 'banana valley'. Finding the valley is easy but moving along its almost flat, "
        "curved floor to the minimum is hard, so it tests fine, directed exploitation.",
        "Unimodal (D<=3), non-separable", "Narrow curved valley, strong variable coupling"),
    "Ackley": Benchmark(
        "Ackley", ackley, -32.0, 32.0, 0.0, 0.0,
        r"f(\mathbf{x})=-20\,e^{-0.2\sqrt{\frac{1}{D}\sum x_i^2}}-e^{\frac{1}{D}\sum\cos(2\pi x_i)}+20+e",
        "A nearly flat outer region with many small ripples and one deep hole at the origin. "
        "It rewards global exploration first and accurate exploitation at the end.",
        "Multimodal, non-separable", "Flat plateau + deep central funnel"),
}
FUNCTION_NAMES = list(BENCHMARKS.keys())
