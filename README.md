# Breaking the H₂ and LiH bonds with a quantum algorithm

**Question.** Hartree-Fock fails when a chemical bond breaks. Can a small quantum circuit fix this, and what does it cost?

**Answer.** Yes, on a perfect simulator. The variational quantum eigensolver (VQE) follows the exact curve for both molecules. It costs 4 qubits for H₂ and 10 for LiH. The harder part is noise: even small gate errors move the energy far from the exact value.

This project shows no quantum advantage. Both molecules are solved exactly on a laptop in less than a second, and that is why they are good for testing.

![Bond curves of H2 and LiH](results/bond_curves.png)

## Results

Errors are against full CI, the exact answer in this basis set. Chemical accuracy is 1.6 mHa (1 kcal/mol).

| | H₂ | LiH |
|---|---|---|
| Qubits | 4 | 10 |
| Circuit parameters | 3 | 24 |
| CNOT gates | 18 | 240 |
| Largest Hartree-Fock error | 278 mHa (3.0 Å) | 159 mHa (4.0 Å) |
| Largest VQE error, no noise | below 0.001 mHa | 0.44 mHa (1.0 Å) |
| Largest CCSD error | below 0.001 mHa | 0.12 mHa (4.0 Å) |

- **The LiH error of VQE comes from the frozen Li 1s electrons, not from the circuit.** VQE matches the exact energy of the same active space (2 electrons in 5 orbitals) to better than 0.01 mHa.
- **CCSD is better than VQE for LiH here**, because it also treats the 1s electrons. With only two bonding electrons, these molecules are easy for CCSD.

### What noise does

![Shot noise and gate errors](results/noise.png)

- **Shots.** A quantum computer estimates the energy from repeated measurements. The error falls as one over the square root of the number of shots. H₂ needs between 50,000 and 500,000 shots in total to reach chemical accuracy, and LiH between 640,000 and 6.4 million. That is for one energy, and VQE needs many.
- **Gate errors.** With an error of 0.001 per qubit after each CNOT, H₂ is wrong by 32 mHa and LiH by 176 mHa. LiH suffers more because its circuit has 13 times more CNOT gates.

## Method

1. PySCF gives the Hartree-Fock orbitals and the reference energies (STO-3G basis).
2. The Jordan-Wigner mapping turns the electronic Hamiltonian into a qubit Hamiltonian, with one qubit for each spin orbital.
3. The circuit starts from the Hartree-Fock state and applies one rotation for every single and double excitation. This is close to UCCSD, the unitary form of coupled cluster.
4. A classical optimizer (BFGS) changes the rotation angles until the energy is lowest.
5. The optimized circuit is then run with a limited number of shots, and separately with depolarizing noise after each CNOT.

## Limits

- STO-3G is a minimal basis. The curves are exact for this basis, not for the real molecules.
- The noise model is simple and general. It is not a model of a specific device, and no real quantum hardware was used.
- Noise is applied to a circuit that was already optimized without noise. Optimizing with noise would be harder.
- There is no error mitigation, and the circuits are not shortened. Both would lower the errors shown here.

## Run it

```bash
conda env create -f environment.yml
conda activate vqe-bonds
pytest                       # checks VQE against exact energies, a few seconds
cd src
python run_curves.py         # bond curves, under one minute
python run_noise.py          # noise study, a few minutes
python make_figures.py       # both figures
```

Start with [`notebooks/bond_breaking.ipynb`](notebooks/bond_breaking.ipynb), which explains each step for H₂.

| File | What it does |
|---|---|
| `src/molecules.py` | molecules and classical reference energies |
| `src/vqe.py` | qubit Hamiltonian, circuit and optimizer |
| `src/noise.py` | shot noise, gate errors, gate counts |
| `results/` | every number and figure on this page |

## References

- S. McArdle et al., Quantum computational chemistry, *Rev. Mod. Phys.* 92, 015003 (2020). [doi:10.1103/RevModPhys.92.015003](https://doi.org/10.1103/RevModPhys.92.015003)
- J. Tilly et al., The Variational Quantum Eigensolver: A review of methods and best practices, *Phys. Rep.* (2022). [doi:10.1016/j.physrep.2022.08.003](https://doi.org/10.1016/j.physrep.2022.08.003)
- PennyLane tutorial: [A brief overview of VQE](https://pennylane.ai/qml/demos/tutorial_vqe)

Montassar T. Bouzidi
