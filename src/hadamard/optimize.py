"""Gradient descent on C(eps, Omega) with midpoint-rule (central) derivatives.

Update rule:   x_{k+1} = x_k - eta_k * grad C(x_k),   x = (eps, Omega)

The partial derivatives are estimated with the midpoint rule
    dC/dx_i ~ [C(x + h e_i) - C(x - h e_i)] / (2h),
whose truncation error is O(h^2).

The learning rate is adapted with a simple accept/reject scheme: if a step
lowers the cost it is accepted and eta is increased slightly; otherwise the
step is rejected and eta is halved. eta is capped at eta_max so the
iterate cannot jump across the landscape into a distant basin. This keeps plain gradient descent stable
without having to hand-tune eta for each starting point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .cost import cost as default_cost


def central_gradient(f: Callable[[float, float], float], x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Midpoint-rule estimate of the gradient of f at x (2 parameters)."""
    g = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        dx = np.zeros_like(x, dtype=float)
        dx[i] = h
        g[i] = (f(*(x + dx)) - f(*(x - dx))) / (2 * h)
    return g


@dataclass
class GDResult:
    x: np.ndarray                  # optimal (eps, Omega)
    cost: float                    # C at the optimum
    n_iter: int                    # accepted steps
    converged: bool
    path: list = field(default_factory=list)      # (eps, Omega) after each accepted step
    costs: list = field(default_factory=list)     # C after each accepted step
    grad_norms: list = field(default_factory=list)


def gradient_descent(
    x0,
    f: Callable[[float, float], float] = default_cost,
    eta: float = 1.0,
    h: float = 1e-4,
    tol_cost: float = 1e-10,
    tol_grad: float = 1e-8,
    max_iter: int = 2000,
    eta_grow: float = 1.2,
    eta_shrink: float = 0.5,
    eta_min: float = 1e-12,
    eta_max: float = 2.0,
    verbose: bool = False,
) -> GDResult:
    """Minimise f(eps, Omega) from x0 by gradient descent."""
    x = np.asarray(x0, dtype=float)
    c = f(*x)
    res = GDResult(x=x.copy(), cost=c, n_iter=0, converged=False,
                   path=[x.copy()], costs=[c], grad_norms=[])

    for k in range(max_iter):
        g = central_gradient(f, x, h)
        gnorm = float(np.linalg.norm(g))
        res.grad_norms.append(gnorm)
        if c < tol_cost or gnorm < tol_grad:
            res.converged = True
            break

        # try a step, shrinking eta until the cost decreases
        while eta > eta_min:
            x_new = x - eta * g
            c_new = f(*x_new)
            if c_new < c:
                break
            eta *= eta_shrink
        else:
            break  # eta collapsed: cannot make progress

        x, c = x_new, c_new
        eta = min(eta * eta_grow, eta_max)
        res.path.append(x.copy())
        res.costs.append(c)
        res.n_iter = k + 1
        if verbose and k % 10 == 0:
            print(f"iter {k:4d}  C = {c:.3e}  |grad| = {gnorm:.2e}  eta = {eta:.2e}  x = {x}")

    res.x, res.cost = x, c
    res.converged = res.converged or c < tol_cost
    return res
