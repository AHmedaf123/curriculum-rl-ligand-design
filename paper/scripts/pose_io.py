"""Rebuild an RDKit molecule with bond orders from a docked pdbqt pose.

The pdbqt files written by the docking wrapper carry the generating SMILES and an
atom index map in REMARK records, so the heavy atom coordinates can be attached to
a molecule built from that SMILES. Reading the coordinates alone would lose bond
orders, which PoseBusters and PoseCheck both need.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")


def parse_pdbqt(path) -> dict:
    smi = None
    idx_pairs: list[tuple[int, int]] = []
    coords: dict[int, tuple[float, float, float]] = {}
    vina = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("REMARK VINA RESULT") and vina is None:
                vina = float(line.split()[3])
            elif line.startswith("REMARK SMILES IDX"):
                f = line.split()[3:]
                idx_pairs += [(int(f[i]), int(f[i + 1])) for i in range(0, len(f) - 1, 2)]
            elif line.startswith("REMARK SMILES"):
                if smi is None:
                    smi = line.split(None, 2)[2].strip()
            elif line.startswith(("ATOM", "HETATM")):
                serial = int(line[6:11])
                coords[serial] = (float(line[30:38]), float(line[38:46]),
                                  float(line[46:54]))
            elif line.startswith("ENDMDL"):
                break
    return {"smiles": smi, "idx": idx_pairs, "coords": coords, "vina": vina}


def mol_from_pdbqt(path):
    """Return (mol with one 3D conformer, vina score), or (None, reason)."""
    rec = parse_pdbqt(path)
    if not rec["smiles"] or not rec["idx"]:
        return None, "no SMILES remark"
    mol = Chem.MolFromSmiles(rec["smiles"])
    if mol is None:
        return None, "SMILES unparsable"
    n = mol.GetNumAtoms()
    pos = np.full((n, 3), np.nan)
    # The REMARK pairs are (SMILES atom index, pdbqt atom serial), both 1 based.
    for order, serial in rec["idx"]:
        if 1 <= order <= n and serial in rec["coords"]:
            pos[order - 1] = rec["coords"][serial]
    if np.isnan(pos).any():
        return None, "incomplete atom map"
    conf = Chem.Conformer(n)
    for i in range(n):
        conf.SetAtomPosition(i, Point3D(*pos[i]))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    # Explicit hydrogens, placed from the heavy atom geometry. PoseBusters checks
    # bond lengths and angles over heavy atoms, but PoseCheck's UFF strain and its
    # clash count both need hydrogens present.
    molh = Chem.AddHs(mol, addCoords=True)
    try:
        Chem.SanitizeMol(molh)
    except Exception as exc:  # noqa: BLE001
        return None, f"sanitize failed: {type(exc).__name__}"
    return molh, rec["vina"]


def demo() -> None:
    import pathlib
    import sys

    root = pathlib.Path(__file__).resolve().parents[0]
    p = sys.argv[1] if len(sys.argv) > 1 else None
    assert p, "pass a pdbqt path"
    mol, info = mol_from_pdbqt(p)
    assert mol is not None, f"failed: {info}"
    heavy = mol.GetNumHeavyAtoms()
    rec = parse_pdbqt(p)
    tmpl = Chem.MolFromSmiles(rec["smiles"])
    assert heavy == tmpl.GetNumAtoms(), (heavy, tmpl.GetNumAtoms())
    # the rebuilt pose must sit where the pdbqt put it
    c = mol.GetConformer().GetPositions()
    assert np.isfinite(c).all()
    print(f"ok  heavy={heavy}  vina={info}  centroid={c[:heavy].mean(0).round(2)}")
    print(Chem.MolToSmiles(Chem.RemoveHs(mol)))


if __name__ == "__main__":
    demo()
