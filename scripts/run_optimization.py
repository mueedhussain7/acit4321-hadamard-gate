"""Run gradient descent on C(eps, Omega) from several starting points.

Usage:  python scripts/run_optimization.py
Saves results to results/optimization.npz
"""

from pathlib import Path

import numpy as np

from hadamard.cost import U_HAD
from hadamard.dynamics import gate
from hadamard.optimize import gradient_descent

STARTS = [(0.25, 0.25), (1.0, 1.0), (2.0, 1.5), (0.75, 2.0), (-1.0, 0.5), (0.5, 3.0)]


def main():
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    saved = {}
    print(f"{'start':>16} {'eps*':>12} {'Omega*':>12} {'C*':>10} {'iters':>6}")
    for i, x0 in enumerate(STARTS):
        r = gradient_descent(x0)
        print(f"{str(x0):>16} {r.x[0]:12.8f} {r.x[1]:12.8f} {r.cost:10.2e} {r.n_iter:6d}")
        saved[f"path_{i}"] = np.array(r.path)
        saved[f"costs_{i}"] = np.array(r.costs)
    saved["starts"] = np.array(STARTS)
    np.savez(out / "optimization.npz", **saved)

    best = min(range(len(STARTS)), key=lambda i: saved[f"costs_{i}"][-1])
    eps, Om = saved[f"path_{best}"][-1]
    U = gate(eps, Om)
    phase = np.angle(np.trace(U_HAD.conj().T @ U))
    np.set_printoptions(precision=6, suppress=True)
    print(f"\nBest: eps = {eps:.8f}, Omega = {Om:.8f}")
    print("U * exp(-i phase) =\n", U * np.exp(-1j * phase))


if __name__ == "__main__":
    main()
