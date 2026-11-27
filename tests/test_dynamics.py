import numpy as np
import pytest
from scipy.linalg import expm

from hadamard.dynamics import T_FINAL, gate, hamiltonian


def test_hamiltonian_is_hermitian():
    for t in np.linspace(0, T_FINAL, 7):
        H = hamiltonian(t, 0.7, 1.3)
        assert np.allclose(H, H.conj().T)


@pytest.mark.parametrize("eps,Omega", [(0.0, 0.0), (1.0, 0.5), (-2.3, 1.7), (0.4, -3.0)])
def test_gate_is_unitary(eps, Omega):
    U = gate(eps, Omega)
    assert np.allclose(U.conj().T @ U, np.eye(2), atol=1e-9)


def test_no_driving_matches_analytic():
    # Omega = 0: H = diag(-eps/2, eps/2) is static, U = exp(-i H T)
    eps = 0.83
    U = gate(eps, 0.0)
    expected = np.diag([np.exp(1j * eps * T_FINAL / 2), np.exp(-1j * eps * T_FINAL / 2)])
    assert np.allclose(U, expected, atol=1e-9)


def test_matches_time_ordered_product():
    # Independent check: product of short-time exponentials (midpoint rule)
    eps, Omega, N = 0.9, 0.6, 20000
    dt = T_FINAL / N
    U_ref = np.eye(2, dtype=complex)
    for k in range(N):
        U_ref = expm(-1j * hamiltonian((k + 0.5) * dt, eps, Omega) * dt) @ U_ref
    assert np.allclose(gate(eps, Omega), U_ref, atol=1e-7)
