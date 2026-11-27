"""Cost function measuring how far U(eps, Omega) is from the Hadamard gate.

    C(eps, Omega) = 1 - | (1/2) Tr( U_Had^dagger U(eps, Omega) ) |^2

For 2x2 unitaries |Tr(V^dagger U)| <= 2, so C lies in [0, 1], and C = 0
exactly when U = e^{i phi} U_Had for some global phase phi.
"""

from __future__ import annotations

import numpy as np

from .dynamics import gate

U_HAD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def gate_infidelity(U: np.ndarray, target: np.ndarray = U_HAD) -> float:
    """1 - |Tr(target^dagger U) / d|^2, insensitive to global phase."""
    d = target.shape[0]
    overlap = np.trace(target.conj().T @ U) / d
    return float(1.0 - abs(overlap) ** 2)


def cost(eps: float, Omega: float, **kw) -> float:
    """C(eps, Omega) for the driven qubit. Extra kwargs go to ``gate``."""
    return gate_infidelity(gate(eps, Omega, **kw))
