"""Step 1: bond curves. Writes results/curve_H2.csv and results/curve_LiH.csv."""
from pathlib import Path

import pandas as pd

from molecules import H2, LIH, MILLI, reference_energies
from vqe import qubit_hamiltonian, run_vqe

RESULTS = Path(__file__).resolve().parents[1] / "results"


def curve(molecule):
    rows = []
    for distance in molecule.distances:
        row = {"distance_angstrom": distance, **reference_energies(molecule, distance)}
        vqe = run_vqe(molecule, qubit_hamiltonian(molecule, distance))
        row["vqe"] = vqe.energy
        row["vqe_iterations"] = vqe.iterations
        for method in ("hf", "ccsd", "vqe"):
            row[f"{method}_error_mHa"] = (row[method] - row["fci"]) * MILLI
        rows.append(row)
        print(f"{molecule.name} {distance:.3f} A  HF {row['hf_error_mHa']:8.3f}  "
              f"CCSD {row['ccsd_error_mHa']:7.4f}  VQE {row['vqe_error_mHa']:7.4f} mHa")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    for molecule in (H2, LIH):
        curve(molecule).to_csv(RESULTS / f"curve_{molecule.name}.csv", index=False,
                               float_format="%.10f")
