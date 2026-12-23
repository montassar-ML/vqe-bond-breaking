"""Run with: pytest"""
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molecules import H2, LIH, MILLI, reference_energies  # noqa: E402
from noise import (basic_circuit, energies_with_shots,  # noqa: E402
                   energy_with_gate_errors)
from vqe import (ansatz, number_of_parameters, qubit_hamiltonian,  # noqa: E402
                 run_vqe)


@pytest.mark.parametrize("distance", [0.74, 2.0])
def test_h2_vqe_matches_full_ci(distance):
    vqe = run_vqe(H2, qubit_hamiltonian(H2, distance))
    assert abs(vqe.energy - reference_energies(H2, distance)["fci"]) * MILLI < 0.01


def test_lih_vqe_matches_exact_active_space():
    vqe = run_vqe(LIH, qubit_hamiltonian(LIH, 2.5))
    assert abs(vqe.energy - reference_energies(LIH, 2.5)["active_exact"]) * MILLI < 0.01


@pytest.mark.parametrize("molecule", [H2, LIH])
def test_zero_parameters_give_hartree_fock(molecule):
    """This also checks that the two programs use the same units and orbitals."""
    hamiltonian = qubit_hamiltonian(molecule, 1.5)

    @qml.qnode(qml.device("lightning.qubit", wires=molecule.qubits))
    def energy():
        ansatz(np.zeros(number_of_parameters(molecule)), molecule)
        return qml.expval(hamiltonian)

    assert abs(energy() - reference_energies(molecule, 1.5)["hf"]) < 1e-6


def test_basic_gates_give_the_same_energy():
    hamiltonian = qubit_hamiltonian(H2, 0.74)
    vqe = run_vqe(H2, hamiltonian)

    @qml.qnode(qml.device("lightning.qubit", wires=H2.qubits))
    def energy():
        for op in basic_circuit(vqe.parameters, H2):
            qml.apply(op)
        return qml.expval(hamiltonian)

    assert abs(energy() - vqe.energy) < 1e-8
    assert abs(energy_with_gate_errors(vqe.parameters, H2, hamiltonian, 0.0)
               - vqe.energy) < 1e-8


@pytest.mark.parametrize("molecule", [H2, LIH])
def test_shot_average_is_the_exact_energy(molecule):
    hamiltonian = qubit_hamiltonian(molecule, 1.0)
    vqe = run_vqe(molecule, hamiltonian)
    energies = energies_with_shots(vqe.parameters, molecule, hamiltonian,
                                   shots=100_000, repeats=100)
    standard_error = energies.std(ddof=1) / np.sqrt(len(energies))
    assert abs(energies.mean() - vqe.energy) < 4 * standard_error
