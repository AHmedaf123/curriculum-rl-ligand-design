"""Add and relax hydrogens on a receptor PDB with hydride.

hydride 1.2.3 crashes against biotite 1.8 because its relaxation step declares the
bond index buffer as int32 while the current BondList returns int64. The patch
below casts that one array, which restores the relaxation that the published
PoseCheck protocol relies on. Without it the only option is unrelaxed hydrogens,
which inflates clash counts for every rotatable OH and NH group.
"""
from __future__ import annotations

import sys

import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdb as pdb

_orig_get_all_bonds = struc.BondList.get_all_bonds


def _int32_bonds(self):
    bonds, types = _orig_get_all_bonds(self)
    return np.ascontiguousarray(bonds, dtype=np.int32), types


struc.BondList.get_all_bonds = _int32_bonds

import hydride  # noqa: E402  (must follow the patch)


def protonate(in_pdb: str, out_pdb: str, ph: float = 7.0) -> dict:
    f = pdb.PDBFile.read(in_pdb)
    atoms = f.get_structure(model=1, include_bonds=True)
    atoms = atoms[atoms.element != "H"]
    charges = hydride.estimate_amino_acid_charges(atoms, ph=ph)
    atoms.set_annotation("charge", charges)
    atoms, _ = hydride.add_hydrogen(atoms)
    n_added = int(np.count_nonzero(atoms.element == "H"))
    relaxed = True
    try:
        atoms.coord = hydride.relax_hydrogen(atoms)
    except Exception as exc:  # noqa: BLE001
        relaxed = False
        print(f"relaxation skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
    out = pdb.PDBFile()
    out.set_structure(atoms)
    out.write(out_pdb)
    return {"n_atoms": int(atoms.array_length()), "n_hydrogens": n_added,
            "relaxed": relaxed, "ph": ph}


if __name__ == "__main__":
    print(protonate(sys.argv[1], sys.argv[2]))
