"""Validate the optimised gate U(eps*, Omega*) against the Hadamard gate.

Usage:  python scripts/validate_gate.py
"""

import numpy as np

from hadamard.cost import U_HAD, cost, gate_infidelity
from hadamard.dynamics import gate
from hadamard.optimize import gradient_descent

np.set_printoptions(precision=8, suppress=True)
X0 = (0.25, 0.25)


def remove_global_phase(U, target=U_HAD):
    phase = np.angle(np.trace(target.conj().T @ U))
    return U * np.exp(-1j * phase), phase


def main():
    r = gradient_descent(X0)
    eps, Om = r.x
    U = gate(eps, Om)
    Uc, phase = remove_global_phase(U)

    print("=== 1. Optimised parameters ===")
    print(f"eps* = {eps:.10f}   Omega* = {Om:.10f}   C = {r.cost:.3e}")

    print("\n=== 2. Gate (global phase removed) ===")
    print(f"global phase = {phase:.6f} rad")
    print("U =\n", Uc)
    print(f"max |U - U_Had|       = {np.abs(Uc - U_HAD).max():.3e}")
    print(f"||U^dag U - I||       = {np.linalg.norm(U.conj().T @ U - np.eye(2)):.3e}")
    print(f"average gate fidelity = {(2 * (1 - r.cost) + 1) / 3:.12f}")

    print("\n=== 3. Action on basis states ===")
    s = 1 / np.sqrt(2)
    states = {"|0>": [1, 0], "|1>": [0, 1], "|+>": [s, s], "|->": [s, -s]}
    expect = {"|0>": "|+>", "|1>": "|->", "|+>": "|0>", "|->": "|1>"}
    for name, v in states.items():
        out = U @ np.array(v, complex)
        target = np.array(states[expect[name]], complex)
        F = abs(np.vdot(target, out)) ** 2
        print(f"U{name} -> {expect[name]}   fidelity = {F:.12f}")

    print("\n=== 4. Sensitivity to finite-difference step h ===")
    print(f"{'h':>8} {'eps*':>14} {'Omega*':>14} {'C':>10} {'iters':>6}")
    for h in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
        rh = gradient_descent(X0, h=h)
        print(f"{h:8.0e} {rh.x[0]:14.10f} {rh.x[1]:14.10f} {rh.cost:10.2e} {rh.n_iter:6d}")

    print("\n=== 5. Sensitivity to ODE solver tolerance (at fixed eps*, Omega*) ===")
    U_ref = gate(eps, Om, rtol=1e-13, atol=1e-14)
    print(f"{'rtol':>8} {'C':>12} {'max|U-U_ref|':>14}")
    for rtol in [1e-6, 1e-8, 1e-10, 1e-12]:
        Ut = gate(eps, Om, rtol=rtol, atol=rtol * 1e-2)
        print(f"{rtol:8.0e} {gate_infidelity(Ut):12.3e} {np.abs(Ut - U_ref).max():14.3e}")

    print("\n=== 6. Robustness: cost under small parameter errors ===")
    for d in [1e-4, 1e-3, 1e-2]:
        worst = max(cost(eps + a * d, Om + b * d) for a in (-1, 0, 1) for b in (-1, 0, 1))
        print(f"|delta| <= {d:.0e}:  worst C = {worst:.3e}")


if __name__ == "__main__":
    main()
