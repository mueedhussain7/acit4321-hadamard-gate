import numpy as np
import pytest
from scipy.stats import unitary_group

from hadamard.cost import U_HAD, cost, gate_infidelity


def test_hadamard_is_unitary_and_hermitian():
    assert np.allclose(U_HAD @ U_HAD, np.eye(2))
    assert np.allclose(U_HAD, U_HAD.conj().T)


@pytest.mark.parametrize("phi", [0.0, 0.3, np.pi / 2, np.pi, -2.1])
def test_zero_for_hadamard_up_to_global_phase(phi):
    assert gate_infidelity(np.exp(1j * phi) * U_HAD) == pytest.approx(0.0, abs=1e-14)


def test_known_values():
    # Tr(H^dag I) = 0 -> C = 1 ; Pauli Z: Tr(H Z)/2 = 1/sqrt2 -> C = 1/2
    assert gate_infidelity(np.eye(2)) == pytest.approx(1.0)
    assert gate_infidelity(np.diag([1, -1])) == pytest.approx(0.5)


def test_range_for_random_unitaries():
    rng = np.random.default_rng(0)
    for U in unitary_group.rvs(2, size=200, random_state=rng):
        assert -1e-12 <= gate_infidelity(U) <= 1 + 1e-12


@pytest.mark.parametrize("eps,Omega", [(0.0, 0.0), (1.0, 0.5), (-2.3, 1.7)])
def test_cost_of_physical_gate_in_range(eps, Omega):
    assert 0.0 <= cost(eps, Omega) <= 1.0
