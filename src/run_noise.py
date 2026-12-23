"""Step 2: shot noise and gate errors near the equilibrium bond length.

Writes results/shot_noise.csv, results/gate_errors.csv and results/cost.csv.
The LiH gate-error points take about one to two minutes each.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from molecules import H2, LIH, MILLI
from noise import (count_gates, energies_with_shots, energy_with_gate_errors,
                   measurement_settings)
from run_curves import RESULTS
from vqe import number_of_parameters, qubit_hamiltonian, run_vqe

DISTANCE = {"H2": 0.74, "LiH": 1.6}            # angstrom
SHOTS = (100, 1_000, 10_000, 100_000, 1_000_000)
REPEATS = 200
ERROR_RATES = {"H2": (1e-5, 1e-4, 1e-3, 1e-2), "LiH": (1e-5, 1e-4, 1e-3, 1e-2)}


def gate_error_row(task):
    molecule, parameters, rate = task
    hamiltonian = qubit_hamiltonian(molecule, DISTANCE[molecule.name])
    return energy_with_gate_errors(parameters, molecule, hamiltonian, rate)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    cost, shot_rows, tasks, exact = [], [], [], {}
    for molecule in (H2, LIH):
        hamiltonian = qubit_hamiltonian(molecule, DISTANCE[molecule.name])
        vqe = run_vqe(molecule, hamiltonian)
        exact[molecule.name] = vqe.energy
        settings = len(measurement_settings(hamiltonian)[0])
        gates = count_gates(vqe.parameters, molecule)
        cost.append({"molecule": molecule.name, "distance_angstrom": DISTANCE[molecule.name],
                     "qubits": molecule.qubits, "parameters": number_of_parameters(molecule),
                     "cnot_gates": gates["cnot"], "one_qubit_gates": gates["one_qubit"],
                     "pauli_terms": len(hamiltonian.terms()[0]),
                     "measurement_settings": settings})
        for shots in SHOTS:
            errors = (energies_with_shots(vqe.parameters, molecule, hamiltonian, shots,
                                          REPEATS) - vqe.energy) * MILLI
            shot_rows.append({"molecule": molecule.name, "shots_per_setting": shots,
                              "total_shots": shots * settings, "repeats": REPEATS,
                              "mean_error_mHa": errors.mean(),
                              "typical_error_mHa": np.sqrt((errors ** 2).mean())})
        tasks += [(molecule, vqe.parameters, rate) for rate in ERROR_RATES[molecule.name]]

    pd.DataFrame(cost).to_csv(RESULTS / "cost.csv", index=False)
    pd.DataFrame(shot_rows).to_csv(RESULTS / "shot_noise.csv", index=False,
                                   float_format="%.6g")
    # "spawn" starts clean processes, which is safe with multithreaded libraries.
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        energies = list(pool.map(gate_error_row, tasks))
    pd.DataFrame([{"molecule": m.name, "error_per_cnot_qubit": rate,
                   "energy": energy, "error_mHa": (energy - exact[m.name]) * MILLI}
                  for (m, _, rate), energy in zip(tasks, energies)]
                 ).to_csv(RESULTS / "gate_errors.csv", index=False, float_format="%.10g")
    for name in ("cost", "shot_noise", "gate_errors"):
        print(f"\n{name}\n{pd.read_csv(RESULTS / f'{name}.csv').to_string(index=False)}")
