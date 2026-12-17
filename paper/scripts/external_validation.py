"""External validation of the saved poses and molecules.

Every physical number in the main analysis comes from a quantity that also appears
in the reward, so the reward grades its own homework. This script adds four
measurements that the reward never saw:

  posebusters   PoseBusters 0.6.5, the dock profile, on the saved poses
  posecheck     PoseCheck 1.3.1 steric clashes, UFF strain energy, interactions
  hypervolume   dominated hypervolume of the six objective vector, and of the
                docking, QED, SA projection, against the frozen prior bounds
  novelty       maximum Tanimoto similarity to the backbone's ligand
                pretraining corpus

Usage, from the repository root:

    python paper/scripts/external_validation.py --stage hypervolume,novelty
    python paper/scripts/external_validation.py --stage posebusters,posecheck

Results accumulate in paper/external_numbers.json, so the stages can run in any
order and on separate days. The LaTeX tables are rewritten from that file on
every run, for whichever stages it already holds.

Requirements beyond the main analysis: posebusters, posecheck, prolif,
MDAnalysis, hydride, lmdb. The receptor structures and the pretraining corpus sit
outside this repository; pass their locations with --receptor-root and
--train-lmdb, which default to the paths used for the reported numbers.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ligandgpt_analysis import (  # noqa: E402
    ARMS, ARM_LABEL, OUT, ROOT, TARGETS, TARGET_LABEL, WARMUP, WINDOW, fmt, run_dir,
)

# The three CrossDocked test pockets, in the order the manuscript uses them.
POCKET_DIR = {
    0: "BSD_ASPTE_1_130_0/2z3h_A_rec.pdb",
    1: "GLMU_STRPN_2_459_0/4aaw_A_rec.pdb",
    2: "GRK4_HUMAN_1_578_0/4yhj_A_rec.pdb",
}
DEFAULT_RECEPTOR_ROOT = "data/test_set"
DEFAULT_TRAIN_LMDB = "data/crossdocked.lmdb/ligands/train.lmdb"

# The six objectives, in the order the reward uses them.
OBJ = ["docking", "bioactivity", "qed", "sa", "energy", "torsion"]
# The projection that matches the multi objective molecular design literature.
OBJ3 = ["docking", "qed", "sa"]

NUMBERS = OUT / "external_numbers.json"
# Python 3.14 starts worker processes with forkserver, which does not inherit the
# parent's globals. The novelty stage fingerprints the whole pretraining corpus once
# and relies on that inheritance, so ask for fork explicitly.
CTX = mp.get_context("fork")
CACHE = OUT / "cache"
RNG_SEED = 20261206
# Poses are saved for the three best docking molecules of each step, so the pose
# set is a fixed top three slice of every batch rather than a random draw.
POSE_RANKS = 3
NOVELTY_SAMPLE = 500      # molecules per cell, seeded draw from the final window
NOVELTY_HIT = 0.4         # the Saturn convention for a novel molecule
HV_MC_SAMPLES = 2_000_000  # Monte Carlo samples for the six objective hypervolume


# --------------------------------------------------------------------------
# which poses and which molecules
# --------------------------------------------------------------------------
def pose_dir(arm: str, target: int) -> pathlib.Path:
    return run_dir(arm, target) / "poses"


def last_step(arm: str, target: int) -> int:
    steps = [int(p.name[4:].split("_")[0]) for p in pose_dir(arm, target).glob("step*_rank0.pdbqt")]
    return max(steps)


def pose_paths(arm: str, target: int, window: str) -> list[pathlib.Path]:
    """Pose files for one cell. window is "final" or "warmup"."""
    d = pose_dir(arm, target)
    if window == "final":
        lo = last_step(arm, target) - WINDOW + 1
        keep = lambda s: s >= lo  # noqa: E731
    else:
        # The warmup window the yield table uses: the first 15 steps, during which
        # the reward contains only the validity and size terms.
        keep = lambda s: s < 15  # noqa: E731
    out = []
    for rank in range(POSE_RANKS):
        for p in d.glob(f"step*_rank{rank}.pdbqt"):
            if keep(int(p.name[4:].split("_")[0])):
                out.append(p)
    return sorted(out)


def pose_cells() -> dict[tuple[str, int], list[pathlib.Path]]:
    """Every cell that gets a row in the pose tables.

    The prior rows use the warmup poses of one run per pocket, which is the same
    near prior policy the yield table uses. The four arms share the seed and the
    warmup reward, so their warmup poses are byte identical and pooling them would
    count the same poses four times.
    """
    cells: dict[tuple[str, int], list[pathlib.Path]] = {}
    for t in TARGETS:
        cells[("prior", t)] = pose_paths(ARMS[0], t, "warmup")
        for a in ARMS:
            cells[(a, t)] = pose_paths(a, t, "final")
    return cells


def load_cell_mols(paths: list[pathlib.Path]) -> tuple[list, dict]:
    from pose_io import mol_from_pdbqt

    mols, fails = [], {}
    for p in paths:
        mol, info = mol_from_pdbqt(p)
        if mol is None:
            fails[info] = fails.get(info, 0) + 1
        else:
            mols.append(mol)
    return mols, fails


# --------------------------------------------------------------------------
# stage: PoseBusters
# --------------------------------------------------------------------------
PB_CHECKS = [
    "sanitization", "all_atoms_connected", "bond_lengths", "bond_angles",
    "internal_steric_clash", "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness", "double_bond_flatness", "internal_energy",
    "protein-ligand_maximum_distance", "minimum_distance_to_protein",
    "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors", "minimum_distance_to_waters",
    "volume_overlap_with_protein", "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors", "volume_overlap_with_waters",
]


def _posebusters_cell(job) -> tuple[str, dict]:
    key, paths, receptor = job
    from rdkit import Chem
    from posebusters import PoseBusters

    mols, fails = load_cell_mols([pathlib.Path(p) for p in paths])
    if not mols:
        return key, {"n": 0, "unparsable": fails}
    sdf = CACHE / f"pb_{key.replace('|', '_')}.sdf"
    w = Chem.SDWriter(str(sdf))
    for m in mols:
        w.write(m)
    w.close()
    df = PoseBusters(config="dock").bust([sdf], None, pathlib.Path(receptor),
                                         full_report=False)
    checks = [c for c in PB_CHECKS if c in df.columns]
    passes = df[checks].all(axis=1)
    out = {
        "n": int(len(df)),
        "pb_valid": float(passes.mean()),
        "n_valid": int(passes.sum()),
        "checks": {c: float(df[c].mean()) for c in checks},
        "unparsable": fails,
    }
    sdf.unlink(missing_ok=True)
    return key, out


def stage_posebusters(receptor_root: pathlib.Path, procs: int) -> dict:
    cells = pose_cells()
    jobs = [(f"{a}|{t}", [str(p) for p in paths], str(receptor_root / POCKET_DIR[t]))
            for (a, t), paths in cells.items()]
    with CTX.Pool(procs) as pool:
        results = pool.map(_posebusters_cell, jobs)
    return dict(results)


# --------------------------------------------------------------------------
# stage: PoseCheck
# --------------------------------------------------------------------------
def protonated_receptor(receptor_root: pathlib.Path, target: int) -> pathlib.Path:
    """Protonate a receptor once and cache it. PoseCheck needs explicit hydrogens
    on the protein for both the clash count and the interaction fingerprint."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"receptor_t{target}_H.pdb"
    if not out.exists():
        from posecheck.utils.loading import remove_connect_lines
        from protonate import protonate

        meta = protonate(str(receptor_root / POCKET_DIR[target]), str(out))
        remove_connect_lines(str(out))
        (CACHE / f"receptor_t{target}_H.json").write_text(json.dumps(meta))
    return out


def _posecheck_protein(prot_pdb: str):
    """The protonated receptor as a plain RDKit molecule.

    PoseCheck's own loader wraps the receptor in a ProLIF molecule, which it needs
    only for the interaction fingerprint. We do not report that fingerprint, and
    the wrapper does not survive these receptors: ProLIF rebuilds bonds by
    proximity and then rejects every residue of a four chain receptor as
    fragmented. The two quantities we do report need no bonds at all. The clash
    count reads positions and atomic numbers off the protein, and the strain
    energy never touches the protein. So the receptor is read directly, with
    proximity bonding off because nothing downstream asks for a bond.
    """
    from rdkit import Chem

    mol = Chem.MolFromPDBFile(prot_pdb, removeHs=False, sanitize=False,
                              proximityBonding=False)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"could not read receptor with coordinates: {prot_pdb}")
    return mol


def _posecheck_cell(job) -> tuple[str, dict]:
    key, paths, prot_pdb = job
    from posecheck import PoseCheck

    mols, fails = load_cell_mols([pathlib.Path(p) for p in paths])
    if not mols:
        return key, {"n": 0, "unparsable": fails}
    pc = PoseCheck()
    pc.protein = _posecheck_protein(prot_pdb)
    pc.load_ligands_from_mols(mols)
    clashes = np.asarray(pc.calculate_clashes(), dtype=float)
    strain = np.asarray(pc.calculate_strain_energy(), dtype=float)
    ok = np.isfinite(strain)

    def pct(a, q):
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        return float(np.percentile(a, q)) if a.size else float("nan")

    return key, {
        "n": len(mols),
        "n_strain": int(ok.sum()),
        "clash_median": pct(clashes, 50), "clash_mean": float(np.nanmean(clashes)),
        "clash_p25": pct(clashes, 25), "clash_p75": pct(clashes, 75),
        "strain_p25": pct(strain, 25), "strain_median": pct(strain, 50),
        "strain_p75": pct(strain, 75),
        "unparsable": fails,
    }


def stage_posecheck(receptor_root: pathlib.Path, procs: int) -> dict:
    prot = {t: str(protonated_receptor(receptor_root, t)) for t in TARGETS}
    cells = pose_cells()
    jobs = [(f"{a}|{t}", [str(p) for p in paths], prot[t])
            for (a, t), paths in cells.items()]
    with CTX.Pool(procs) as pool:
        results = pool.map(_posecheck_cell, jobs)
    out = dict(results)
    out["_receptor_protonation"] = {
        str(t): json.loads((CACHE / f"receptor_t{t}_H.json").read_text())
        for t in TARGETS
    }
    return out


# --------------------------------------------------------------------------
# stage: hypervolume
# --------------------------------------------------------------------------
def pareto_front(points: np.ndarray) -> np.ndarray:
    """Rows of points that nothing else weakly dominates. Maximisation."""
    # Sorted by descending coordinate sum, a point can only be dominated by one that
    # comes before it, so a single forward sweep suffices.
    pts = points[np.argsort(-points.sum(axis=1))]
    sel = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        if not sel[i]:
            continue
        rest = pts[i + 1:]
        sel[i + 1:][np.all(rest <= pts[i], axis=1)] = False
    return pts[sel]


def hv_2d(pts: np.ndarray) -> float:
    """Exact dominated area against the origin, maximisation."""
    if len(pts) == 0:
        return 0.0
    p = pts[np.argsort(-pts[:, 0])]
    area, ymax, xprev = 0.0, 0.0, None
    for x, y in p:
        if xprev is not None:
            area += (xprev - x) * ymax
        ymax = max(ymax, y)
        xprev = x
    return area + xprev * ymax


def hv_3d(pts: np.ndarray) -> float:
    """Exact dominated volume against the origin, maximisation, by slicing on the
    third axis and accumulating the exact two dimensional area of each slab."""
    if len(pts) == 0:
        return 0.0
    p = pts[np.argsort(-pts[:, 2])]
    vol = 0.0
    for i in range(len(p)):
        z_hi = p[i, 2]
        z_lo = p[i + 1, 2] if i + 1 < len(p) else 0.0
        if z_hi > z_lo:
            vol += (z_hi - z_lo) * hv_2d(p[: i + 1, :2])
    return vol


def hv_mc(pts: np.ndarray, n: int, rng) -> tuple[float, float]:
    """Monte Carlo dominated volume against the origin, with its standard error.

    Samples fill the bounding box of the front rather than the unit cube, so the
    estimate is correct whether or not the coordinates are capped at one.
    """
    if len(pts) == 0:
        return 0.0, 0.0
    ub = pts.max(axis=0)
    box = float(np.prod(ub))
    if box <= 0:
        return 0.0, 0.0
    hits, done, block = 0, 0, 200_000
    while done < n:
        m = min(block, n - done)
        u = rng.random((m, pts.shape[1])) * ub
        inside = np.zeros(m, dtype=bool)
        for p in pts:
            inside |= np.all(u <= p, axis=1)
        hits += int(inside.sum())
        done += m
    f = hits / n
    return box * f, box * float(np.sqrt(max(f * (1 - f), 0.0) / n))


def frozen_bounds(target: int) -> dict:
    """The prior percentile calibration that the reward used, read from the file the
    run was launched with."""
    path = ROOT / f"runs/baseline_v2/calibrated_bounds_target{target}.json"
    return json.loads(path.read_text())["bounds"]


def objective_matrix(arm: str, target: int, window: str,
                     cap: bool = True) -> np.ndarray:
    """Normalised objective vectors of the molecules that carry all six scores.

    With cap, this reproduces the reward's own normalisation, which clips at the
    frozen prior bounds, so every coordinate lies in [0, 1]. Without it the same
    bounds set the scale but a molecule past the upper bound keeps its margin;
    coordinates are still floored at zero, since a point worse than the reference
    point contributes nothing to the hypervolume either way.
    """
    from ligandgpt_analysis import load_detail

    rows = load_detail(arm, target)
    if window == "final":
        last = max(r["step"] for r in rows)
        rows = [r for r in rows if r["step"] >= last - WINDOW + 1]
    else:
        rows = [r for r in rows if r["step"] < 15]
    bounds = None if cap else frozen_bounds(target)
    mat = []
    for r in rows:
        if not r.get("valid") or r.get("docking") is None:
            continue
        if cap:
            v = [r.get(o + "_norm") for o in OBJ]
        else:
            v = []
            for o in OBJ:
                x, b = r.get(o), bounds[o]
                if x is None:
                    v.append(None)
                    continue
                n = (x - b["lo"]) / (b["hi"] - b["lo"])
                v.append(max(0.0, 1.0 - n if b["minimize"] else n))
        if any(x is None for x in v):
            continue
        mat.append(v)
    return np.asarray(mat, dtype=float)


def stage_hypervolume() -> dict:
    rng = np.random.default_rng(RNG_SEED)
    out: dict = {"mc_samples": HV_MC_SAMPLES, "reference_point": "all zeros corner",
                 "cells": {}}
    i3 = [OBJ.index(o) for o in OBJ3]

    def matrix(arm, t, cap):
        if arm == "prior":
            mats = [objective_matrix(a, t, "warmup", cap) for a in ARMS]
            return np.vstack([m for m in mats if len(m)])
        return objective_matrix(arm, t, "final", cap)

    for t in TARGETS:
        for arm in ["prior"] + ARMS:
            cell = {}
            for cap, tag in [(True, ""), (False, "u")]:
                mat = matrix(arm, t, cap)
                if not len(mat):
                    continue
                front6 = pareto_front(mat)
                front3 = pareto_front(mat[:, i3])
                hv6, se6 = hv_mc(front6, HV_MC_SAMPLES, rng)
                cell.update({
                    "n_scored": int(len(mat)),
                    f"front6{tag}": int(len(front6)),
                    f"front3{tag}": int(len(front3)),
                    f"hv6{tag}": hv6, f"hv6{tag}_se": se6,
                    f"hv3{tag}": hv_3d(front3),
                })
            out["cells"][f"{arm}|{t}"] = cell
    return out


# --------------------------------------------------------------------------
# stage: novelty
# --------------------------------------------------------------------------
def reference_smiles(train_lmdb: str) -> list[str]:
    import lmdb
    import pickle

    env = lmdb.open(train_lmdb, subdir=True, readonly=True, lock=False,
                    readahead=False, meminit=False, max_readers=16)
    txn = env.begin()
    smis = []
    for _, raw in txn.cursor():
        smis.append(pickle.loads(raw)["smi"])
    return smis


def _fps(smis, radius=2, nbits=2048):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out.append(gen.GetFingerprint(m))
    return out


_REF_FPS: list = []  # built once in the parent, inherited by the pool on fork


def _novelty_cell(job):
    from rdkit import DataStructs

    key, smis = job
    qf = _fps(smis)
    if not qf or not _REF_FPS:
        return key, {"n": 0, "n_reference": len(_REF_FPS)}
    mx = np.array([max(DataStructs.BulkTanimotoSimilarity(f, _REF_FPS)) for f in qf])
    return key, {
        "n": int(len(mx)),
        "max_sim_median": float(np.median(mx)),
        "max_sim_p90": float(np.percentile(mx, 90)),
        "max_sim_mean": float(mx.mean()),
        "novel_fraction": float((mx <= NOVELTY_HIT).mean()),
    }


def cell_smiles(arm: str, target: int, window: str, n: int, rng) -> list[str]:
    from ligandgpt_analysis import load_detail

    rows = load_detail(arm, target)
    if window == "final":
        last = max(r["step"] for r in rows)
        rows = [r for r in rows if r["step"] >= last - WINDOW + 1]
    else:
        rows = [r for r in rows if r["step"] < 15]
    smis = sorted({r["smiles"] for r in rows if r.get("valid") and r.get("smiles")})
    if len(smis) > n:
        smis = [smis[i] for i in rng.choice(len(smis), n, replace=False)]
    return smis


def stage_novelty(train_lmdb: str, procs: int) -> dict:
    global _REF_FPS
    rng = np.random.default_rng(RNG_SEED)
    ref = reference_smiles(train_lmdb)
    # Fingerprint the corpus once here; the pool inherits it on fork, which avoids
    # repeating 133 thousand parses in every worker.
    _REF_FPS = _fps(ref)
    jobs = []
    for t in TARGETS:
        per_arm = max(1, NOVELTY_SAMPLE // len(ARMS))
        prior = sorted({s for a in ARMS
                        for s in cell_smiles(a, t, "warmup", per_arm, rng)})
        jobs.append((f"prior|{t}", prior))
        for a in ARMS:
            jobs.append((f"{a}|{t}",
                         cell_smiles(a, t, "final", NOVELTY_SAMPLE, rng)))
    with CTX.Pool(procs) as pool:
        results = pool.map(_novelty_cell, jobs)
    return {"reference_set": "backbone ligand pretraining corpus",
            "reference_n": len(ref), "fingerprint": "Morgan radius 2, 2048 bits",
            "novel_threshold": NOVELTY_HIT, "sample_per_cell": NOVELTY_SAMPLE,
            "cells": dict(results)}


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
ROW_LABEL = {"prior": "pretrained prior", **ARM_LABEL}
ROWS = ["prior"] + ARMS


def _rows(cells, keyfmt, target, cols):
    out = []
    for arm in ROWS:
        c = cells.get(keyfmt.format(arm=arm, t=target))
        if not c or not c.get("n"):
            continue
        out.append((ROW_LABEL[arm], [f(c) for f in cols]))
    return out


def table_posebusters(pb: dict) -> str:
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{PoseBusters 0.6.5 on the saved poses, the \texttt{dock} profile, "
        r"which applies all eighteen checks including the three that need the "
        r"receptor. A pose is PB valid only if every check passes. The poses are the "
        r"three best docking molecules of each step, so these rates describe the top "
        r"of each batch rather than a random draw from it; the same slice is taken "
        r"for the prior and for all four schedules, so the comparison down a column "
        r"is internal and fair, while the absolute level is optimistic. The prior "
        r"rows use the warmup poses of one run per pocket, the four arms having "
        r"an identical warmup. None of these "
        r"checks appears in the reward.}",
        r"\label{tab:posebusters}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Pocket & Policy & Poses & PB valid & Rate (\%) \\",
        r"\midrule",
    ]
    for t in TARGETS:
        first = True
        for arm in ROWS:
            c = pb.get(f"{arm}|{t}")
            if not c or not c.get("n"):
                continue
            lines.append(" & ".join([
                TARGET_LABEL[t] if first else "", ROW_LABEL[arm], str(c["n"]),
                str(c["n_valid"]), fmt(100 * c["pb_valid"], 1)]) + r" \\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_pb_checks(pb: dict) -> str:
    """The checks that ever fail, pooled over pockets, prior against trained."""
    pooled = {}
    for grp, keys in [("prior", [f"prior|{t}" for t in TARGETS]),
                      ("trained", [f"{a}|{t}" for a in ARMS for t in TARGETS])]:
        tot = 0
        acc: dict[str, float] = {}
        for k in keys:
            c = pb.get(k)
            if not c or not c.get("n"):
                continue
            tot += c["n"]
            for name, rate in c["checks"].items():
                acc[name] = acc.get(name, 0.0) + rate * c["n"]
        pooled[grp] = ({k: v / tot for k, v in acc.items()}, tot)
    names = [n for n in PB_CHECKS
             if min(pooled["prior"][0].get(n, 1.0), pooled["trained"][0].get(n, 1.0)) < 0.999]
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{The PoseBusters checks that any pose fails, pooled over the three "
        r"pockets. Every other check in the \texttt{dock} profile passes on every "
        r"pose in both groups and is left out. The prior column pools the warmup "
        r"poses of all twelve runs (%d poses); the trained column pools the final "
        r"window poses of all twelve runs (%d poses). Pass rates are per check, so "
        r"they are higher than the PB valid rate of Table~\ref{tab:posebusters}, "
        r"which requires every check at once.}"
        % (pooled["prior"][1], pooled["trained"][1]),
        r"\label{tab:pbchecks}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"PoseBusters check & Prior (\%) & Trained (\%) \\",
        r"\midrule",
    ]
    for n in names:
        lines.append(" & ".join([
            n.replace("_", " ").replace("-", " "),
            fmt(100 * pooled["prior"][0].get(n, float("nan")), 1),
            fmt(100 * pooled["trained"][0].get(n, float("nan")), 1)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_posecheck(pc: dict) -> str:
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{PoseCheck 1.3.1 on the same poses. Strain energy is the UFF "
        r"energy of the pose minus the energy of the same molecule after a position "
        r"constrained relaxation, in kcal/mol; its distribution is heavy tailed, so "
        r"the table reports quartiles and never a mean, which is also why the "
        r"published values it is set beside are medians. Clashes are protein ligand "
        r"atom pairs closer than the sum of their van der Waals radii less "
        r"0.5~\AA. The receptors were protonated once with hydride at pH~7 and the "
        r"hydrogens relaxed. Neither quantity, as PoseCheck defines it, is "
        r"rewarded. The reward's internal energy term is the UFF energy of the "
        r"pose and not a difference against a relaxed pose, and the steric clash "
        r"count the pipeline logs is never rewarded and uses our own cutoff "
        r"rather than PoseCheck's.}",
        r"\label{tab:posecheck}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{Strain energy (kcal/mol)} "
        r"& \multicolumn{3}{c}{Clashes} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
        r"Pocket & Policy & Poses & P25 & median & P75 & P25 & median & P75 \\",
        r"\midrule",
    ]
    for t in TARGETS:
        first = True
        for arm in ROWS:
            c = pc.get(f"{arm}|{t}")
            if not c or not c.get("n"):
                continue
            lines.append(" & ".join([
                TARGET_LABEL[t] if first else "", ROW_LABEL[arm], str(c["n"]),
                fmt(c["strain_p25"], 1), fmt(c["strain_median"], 1),
                fmt(c["strain_p75"], 1), fmt(c["clash_p25"], 1),
                fmt(c["clash_median"], 1), fmt(c["clash_p75"], 1)]) + r" \\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_hypervolume(hv: dict) -> str:
    cells = hv["cells"]
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{Dominated hypervolume of the normalised objective vector over the "
        r"final window, against the all zeros corner as the reference point. The "
        r"scale is the frozen prior percentile calibration of "
        r"Table~\ref{tab:calibration}, fixed before training, so every arm of a "
        r"pocket is measured on the same axes. The capped columns use the reward's "
        r"own normalisation, which clips at those bounds, so the volume is a "
        r"fraction of the unit hypercube; the uncapped columns keep the same bounds "
        r"as the scale but let a molecule past the upper bound keep its margin, "
        r"which is why they exceed one. $HV_6$ covers all six objectives and is a "
        r"Monte Carlo estimate from %s samples; $HV_3$ covers the docking, QED and "
        r"SA projection and is exact. Hypervolume is not comparable across pockets, "
        r"because each pocket has its own calibration.}"
        % f"{hv['mc_samples']:,}".replace(",", r"\,"),
        r"\label{tab:hypervolume}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Capped} & \multicolumn{2}{c}{Uncapped} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Pocket & Policy & Scored & $HV_6$ & $HV_3$ & $HV_6$ & $HV_3$ \\",
        r"\midrule",
    ]
    for t in TARGETS:
        first = True
        for arm in ROWS:
            c = cells.get(f"{arm}|{t}")
            if not c or not c.get("n_scored"):
                continue
            lines.append(" & ".join([
                TARGET_LABEL[t] if first else "", ROW_LABEL[arm],
                str(c["n_scored"]),
                fmt(c["hv6"], 3), fmt(c["hv3"], 3),
                fmt(c["hv6u"], 3), fmt(c["hv3u"], 3)]) + r" \\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_novelty(nv: dict) -> str:
    cells = nv["cells"]
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{Novelty against the corpus the backbone was pretrained on, which "
        r"is %s CrossDocked ligands with SMILES. For each generated molecule the "
        r"table takes the maximum Tanimoto similarity to that corpus over Morgan "
        r"fingerprints, radius 2, 2048 bits, and reports the distribution of that "
        r"maximum. Novel is the fraction at or below %.1f, which is the threshold "
        r"the Saturn protocol uses. Molecules are a seeded draw of at most %d unique "
        r"valid SMILES per cell from the final window, and the prior rows draw the "
        r"same number from the warmup window of the four runs of a pocket. This is "
        r"similarity to the training corpus, not to any approved drug set.}"
        % (f"{nv['reference_n']:,}".replace(",", r"\,"), nv["novel_threshold"],
           nv["sample_per_cell"]),
        r"\label{tab:novelty}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Max Tanimoto} & Novel \\",
        r"\cmidrule(lr){4-5}",
        r"Pocket & Policy & Molecules & median & P90 & (\%) \\",
        r"\midrule",
    ]
    for t in TARGETS:
        first = True
        for arm in ROWS:
            c = cells.get(f"{arm}|{t}")
            if not c or not c.get("n"):
                continue
            lines.append(" & ".join([
                TARGET_LABEL[t] if first else "", ROW_LABEL[arm], str(c["n"]),
                fmt(c["max_sim_median"], 3), fmt(c["max_sim_p90"], 3),
                fmt(100 * c["novel_fraction"], 1)]) + r" \\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def write_tables(numbers: dict) -> list[str]:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    written = []
    builders = [
        ("posebusters", "table_posebusters.tex", table_posebusters),
        ("posebusters", "table_pbchecks.tex", table_pb_checks),
        ("posecheck", "table_posecheck.tex", table_posecheck),
        ("hypervolume", "table_hypervolume.tex", table_hypervolume),
        ("novelty", "table_novelty.tex", table_novelty),
    ]
    for stage, name, fn in builders:
        if stage in numbers:
            (OUT / "tables" / name).write_text(fn(numbers[stage]) + "\n")
            written.append(name)
    return written


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all",
                    help="comma separated: posebusters, posecheck, hypervolume, "
                         "novelty, or all")
    ap.add_argument("--receptor-root", default=DEFAULT_RECEPTOR_ROOT)
    ap.add_argument("--train-lmdb", default=DEFAULT_TRAIN_LMDB)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    stages = (["posebusters", "posecheck", "hypervolume", "novelty"]
              if args.stage == "all" else
              [s.strip() for s in args.stage.split(",") if s.strip()])

    numbers = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else {}
    CACHE.mkdir(parents=True, exist_ok=True)
    rroot = pathlib.Path(args.receptor_root)

    for s in stages:
        print(f"=== {s} ===", flush=True)
        if s == "posebusters":
            numbers[s] = stage_posebusters(rroot, args.procs)
        elif s == "posecheck":
            numbers[s] = stage_posecheck(rroot, args.procs)
        elif s == "hypervolume":
            numbers[s] = stage_hypervolume()
        elif s == "novelty":
            numbers[s] = stage_novelty(args.train_lmdb, args.procs)
        else:
            raise SystemExit(f"unknown stage {s}")
        NUMBERS.write_text(json.dumps(numbers, indent=1, default=float))
        print(json.dumps(numbers[s], indent=1, default=float)[:2000], flush=True)

    print("tables written:", ", ".join(write_tables(numbers)))


if __name__ == "__main__":
    main()
