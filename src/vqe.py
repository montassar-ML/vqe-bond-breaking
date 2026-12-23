"""The quantum part: qubit Hamiltonian, UCCSD-type circuit and VQE (PennyLane)."""
from dataclasses import dataclass

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from scipy.optimize import minimize

from molecules import BASIS

ANGSTROM_TO_BOHR = 1.8897261246


@dataclass
class VQEResult:
    energy: float
    parameters: np.ndarray
    iterations: int


def qubit_hamiltonian(molecule, distance):
    """Jordan-Wigner Hamiltonian: one qubit for each spin orbital."""
    coordinates = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, distance]]) * ANGSTROM_TO_BOHR
    hamiltonian, qubits = qml.qchem.molecular_hamiltonian(
        list(molecule.symbols), coordinates, basis=BASIS, method="pyscf",
        active_electrons=molecule.electrons, active_orbitals=molecule.orbitals)
    assert qubits == molecule.qubits
    return hamiltonian


def excitations(molecule):
    """Single and double excitations out of the Hartree-Fock state."""
    return qml.qchem.excitations(molecule.electrons, molecule.qubits)


def number_of_parameters(molecule):
    singles, doubles = excitations(molecule)
    return len(singles) + len(doubles)


def ansatz(parameters, molecule):
    """Start from Hartree-Fock, then apply one rotation for each excitation.

    With all parameters at zero the circuit gives the Hartree-Fock state.
    """
    singles, doubles = excitations(molecule)
    qml.BasisState(qml.qchem.hf_state(molecule.electrons, molecule.qubits),
                   wires=range(molecule.qubits))
    for angle, wires in zip(parameters, doubles):
        qml.DoubleExcitation(angle, wires=wires)
    for angle, wires in zip(parameters[len(doubles):], singles):
        qml.SingleExcitation(angle, wires=wires)


def run_vqe(molecule, hamiltonian, start=None):
    """Minimise the energy on a perfect simulator, with exact gradients."""
    device = qml.device("lightning.qubit", wires=molecule.qubits)

    @qml.qnode(device, diff_method="adjoint")
    def energy(parameters):
        ansatz(parameters, molecule)
        return qml.expval(hamiltonian)

    gradient = qml.grad(energy)
    if start is None:
        start = np.zeros(number_of_parameters(molecule))
    result = minimize(
        lambda x: float(energy(pnp.array(x, requires_grad=True))),
        start,
        jac=lambda x: np.array(gradient(pnp.array(x, requires_grad=True))),
        method="BFGS", options={"gtol": 1e-6, "maxiter": 200})
    return VQEResult(result.fun, result.x, result.nit)
