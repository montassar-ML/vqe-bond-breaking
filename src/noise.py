"""Two reasons a real quantum computer is less exact than the perfect simulator."""
import numpy as np
import pennylane as qml

from vqe import ansatz

BASIC_GATES = {"CNOT", "RX", "RY", "RZ", "Hadamard", "S", "T", "PauliX", "PauliZ",
               "PhaseShift", "GlobalPhase", "Adjoint(S)", "Adjoint(T)"}


def basic_circuit(parameters, molecule):
    """The circuit written in CNOT and one-qubit gates, as hardware needs it."""
    tape = qml.tape.make_qscript(ansatz)(parameters, molecule)
    (tape,), _ = qml.transforms.decompose(tape, gate_set=BASIC_GATES)
    return tape.operations


def count_gates(parameters, molecule):
    gates = [op for op in basic_circuit(parameters, molecule) if op.name != "GlobalPhase"]
    return {"cnot": sum(op.name == "CNOT" for op in gates),
            "one_qubit": sum(len(op.wires) == 1 for op in gates)}


def measurement_settings(hamiltonian):
    """Groups of Pauli terms that one circuit setting can measure together."""
    coefficients, words = hamiltonian.terms()
    coefficients = [float(np.real(c)) for c in coefficients]
    return qml.pauli.group_observables(words, coefficients, grouping_type="qwc")


def energies_with_shots(parameters, molecule, hamiltonian, shots, repeats, seed=0):
    """Repeat the energy measurement, with `shots` shots for each setting."""
    groups, coefficients = measurement_settings(hamiltonian)
    device = qml.device("lightning.qubit", wires=molecule.qubits)

    @qml.qnode(device)
    def probabilities(group):
        ansatz(parameters, molecule)
        for gate in qml.pauli.diagonalize_qwc_pauli_words(group)[0]:
            qml.apply(gate)
        return qml.probs(wires=range(molecule.qubits))

    generator = np.random.default_rng(seed)
    energies = np.zeros(repeats)
    for group, weights in zip(groups, coefficients):
        # Energy contribution of every possible bitstring in this setting.
        values = np.zeros(2 ** molecule.qubits)
        bits = (np.arange(len(values))[:, None] >> np.arange(molecule.qubits)[::-1]) & 1
        for word, weight in zip(group, weights):
            acts_on = [] if isinstance(word, qml.Identity) else list(word.wires)
            values += weight * (-1.0) ** bits[:, acts_on].sum(axis=1)
        p = np.asarray(probabilities(group), dtype=float)
        counts = generator.multinomial(shots, p / p.sum(), size=repeats)
        energies += counts @ values / shots
    return energies


def energy_with_gate_errors(parameters, molecule, hamiltonian, error_rate):
    """Depolarising noise on both qubits after every CNOT, on top of a perfect circuit.

    This is a simple general model. It is not the noise of one named device.
    """
    device = qml.device("default.mixed", wires=molecule.qubits)

    @qml.qnode(device)
    def energy():
        for op in basic_circuit(parameters, molecule):
            qml.apply(op)
            if op.name == "CNOT":
                for wire in op.wires:
                    qml.DepolarizingChannel(error_rate, wires=wire)
        return qml.expval(hamiltonian)

    return float(energy())
