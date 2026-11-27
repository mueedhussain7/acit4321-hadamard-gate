import numpy as np
import pytest

from hadamard.optimize import central_gradient, gradient_descent


def quad(a, b):
    return (a - 1.0) ** 2 + 3.0 * (b + 2.0) ** 2


def test_central_gradient_exact_for_quadratic():
    g = central_gradient(quad, np.array([0.5, 0.0]), h=1e-3)
    assert np.allclose(g, [2 * (0.5 - 1), 6 * (0 + 2)], atol=1e-8)


def test_central_gradient_second_order():
    f = lambda a, b: np.sin(a) * np.cos(b)
    x = np.array([0.3, 0.7])
    exact = np.cos(0.3) * np.cos(0.7)
    e1 = abs(central_gradient(f, x, 1e-2)[0] - exact)
    e2 = abs(central_gradient(f, x, 5e-3)[0] - exact)
    assert e1 / e2 == pytest.approx(4.0, rel=0.05)   # halving h -> error / 4


def test_gd_finds_quadratic_minimum():
    r = gradient_descent([5.0, 5.0], f=quad, eta=0.1, tol_cost=1e-14)
    assert r.converged
    assert np.allclose(r.x, [1.0, -2.0], atol=1e-6)
    assert all(np.diff(r.costs) < 0)   # monotone decrease


@pytest.mark.slow
def test_gd_reaches_hadamard():
    r = gradient_descent([0.25, 0.25])
    assert r.cost < 1e-8
