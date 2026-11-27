"""Hamiltonian and time evolution for a spin-1/2 qubit in a magnetic field.

Units: hbar = 1. The Hamiltonian is

    H(t) = [[ -eps/2,              i*Omega*sin(omega*t) ],
            [ -i*Omega*sin(omega*t),  eps/2              ]]

i.e. a static field along z (strength eps) and an oscillating field along y
(strength Omega). The gate U(eps, Omega) is the propagator from t=0 to t=T;
its columns are the evolved |up> = (1,0)^T and |down> = (0,1)^T.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

OMEGA_FREQ = 1.0                    # angular frequency of the driving field
T_FINAL = 2 * 2 * np.pi / OMEGA_FREQ  # two optical cycles = 4*pi

RTOL = 1e-10
ATOL = 1e-12


def hamiltonian(t: float, eps: float, Omega: float, omega: float = OMEGA_FREQ) -> np.ndarray:
    """Return the 2x2 Hamiltonian H(t)."""
    c = 1j * Omega * np.sin(omega * t)
    return np.array([[-eps / 2, c], [-c, eps / 2]], dtype=complex)


def _rhs(t, y, eps, Omega, omega):
    """Schrödinger equation i dpsi/dt = H psi, applied to both columns at once.

    y holds the 2x2 propagator flattened (row-major) as a length-4 vector.
    """
    U = y.reshape(2, 2)
    return (-1j * hamiltonian(t, eps, Omega, omega) @ U).ravel()


def propagate(
    eps: float,
    Omega: float,
    T: float = T_FINAL,
    omega: float = OMEGA_FREQ,
    t_eval: np.ndarray | None = None,
    rtol: float = RTOL,
    atol: float = ATOL,
):
    """Solve the TDSE for U(t) with U(0) = identity.

    Returns the scipy OdeResult; ``res.y[:, k].reshape(2, 2)`` is U(t_k).
    """
    y0 = np.eye(2, dtype=complex).ravel()
    res = solve_ivp(
        _rhs, (0.0, T), y0, method="DOP853",
        args=(eps, Omega, omega), t_eval=t_eval, rtol=rtol, atol=atol,
    )
    if not res.success:
        raise RuntimeError(f"ODE solver failed: {res.message}")
    return res


def gate(eps: float, Omega: float, T: float = T_FINAL, omega: float = OMEGA_FREQ, **kw) -> np.ndarray:
    """Return the gate U(eps, Omega) = propagator from 0 to T (2x2 complex)."""
    res = propagate(eps, Omega, T=T, omega=omega, **kw)
    return res.y[:, -1].reshape(2, 2)
