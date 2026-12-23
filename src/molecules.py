"""Molecules and their classical reference energies (PySCF). Energies in hartree."""
from dataclasses import dataclass

import numpy as np
from pyscf import cc, fci, gto, mcscf, scf

BASIS = "sto-3g"
MILLI = 1000.0                 # hartree -> millihartree (mHa)
CHEMICAL_ACCURACY = 1.6        # mHa, about 1 kcal/mol


@dataclass(frozen=True)
class Molecule:
    name: str
    symbols: tuple
    electrons: int             # electrons treated by the quantum circuit
    orbitals: int              # spatial orbitals treated by the quantum circuit
    distances: tuple           # bond lengths of the scan, in angstrom

    @property
    def qubits(self):
        return 2 * self.orbitals

    def atoms(self, distance):
        first, second = self.symbols
        return f"{first} 0 0 0; {second} 0 0 {distance}"


# H2: every electron and orbital is included.
# LiH: the two Li 1s electrons are frozen, because they do not take part in the bond.
H2 = Molecule("H2", ("H", "H"), 2, 2, tuple(np.round(np.arange(0.4, 3.01, 0.1), 2)))
LIH = Molecule("LiH", ("Li", "H"), 2, 5, tuple(np.round(np.arange(1.0, 4.01, 0.125), 3)))


def reference_energies(molecule, distance):
    """Hartree-Fock, CCSD, full CI, and the exact energy of the active space."""
    mol = gto.M(atom=molecule.atoms(distance), basis=BASIS, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    if not mf.converged:
        raise RuntimeError(f"Hartree-Fock did not converge at {distance} angstrom")
    ccsd = cc.CCSD(mf).run(conv_tol=1e-9)
    if not ccsd.converged:
        raise RuntimeError(f"CCSD did not converge at {distance} angstrom")
    active = mcscf.CASCI(mf, molecule.orbitals, molecule.electrons)
    return {
        "hf": mf.e_tot,
        "ccsd": ccsd.e_tot,
        "fci": fci.FCI(mf).kernel()[0],
        "active_exact": active.kernel()[0],
    }
