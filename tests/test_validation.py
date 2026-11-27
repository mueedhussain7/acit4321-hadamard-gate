import numpy as np
import pytest

from hadamard.cost import U_HAD
from hadamard.dynamics import gate

# Optimum found by gradient descent from (0.25, 0.25)
EPS, OMEGA = 0.29020586, 0.36488897


@pytest.fixture(scope="module")
def U():
    G = gate(EPS, OMEGA)
    phase = np.angle(np.trace(U_HAD.conj().T @ G))
    return G * np.exp(-1j * phase)


def test_matches_hadamard(U):
    assert np.allclose(U, U_HAD, atol=1e-4)


def test_maps_computational_to_hadamard_basis(U):
    s = 1 / np.sqrt(2)
    assert abs(np.vdot([s, s], U @ [1, 0])) ** 2 == pytest.approx(1, abs=1e-8)
    assert abs(np.vdot([s, -s], U @ [0, 1])) ** 2 == pytest.approx(1, abs=1e-8)


def test_is_self_inverse(U):
    assert np.allclose(U @ U, np.eye(2), atol=1e-4)
