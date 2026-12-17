"""Analysis pipeline for the LigandGPT reward scheduling study.

Reads the raw per molecule logs in runs/final/, computes every number reported in
the manuscript, and writes them to paper/numbers.json together with the LaTeX
source of Tables 1 to 4.

Usage (from the repository root):
    python paper/scripts/ligandgpt_analysis.py

Requires: numpy, rdkit. No network access, no GPU.
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

import numpy as np

try:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
except ImportError:  # ring statistics are skipped without RDKit
    Chem = None

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "paper"

ARMS = ["no_curriculum", "curriculum_weights", "curriculum_pairs", "adaptive"]
ARM_LABEL = {
    "no_curriculum": "A1 flat",
    "curriculum_weights": "A2 staged weights",
    "curriculum_pairs": "A3 staged pairs",
    "adaptive": "A4 adaptive",
}
# One colour per arm, used in every figure of the paper.
ARM_COLOUR = {
    "no_curriculum": "#595959",
    "curriculum_weights": "#1f6fb4",
    "curriculum_pairs": "#e07b1a",
    "adaptive": "#2a8a48",
}
ARM_STYLE = {
    "no_curriculum": "-",
    "curriculum_weights": "--",
    "curriculum_pairs": "-.",
    "adaptive": ":",
}
TARGETS = [0, 1, 2]
TARGET_LABEL = {0: "P0 (BSD\\_ASPTE)", 1: "P1 (GLMU\\_STRPN)", 2: "P2 (GRK4\\_HUMAN)"}
WINDOW = 75  # final analysis window, in post warmup steps
WARMUP = 75
RNG = np.random.default_rng(20261204)

# Composite success criterion.
SUCC_DOCK, SUCC_QED, SUCC_SA = -7.0, 0.5, 5.0

# Objective weights, copied from generation_finetuning.py so the figures show the
# schedules that were actually run.
STAGE_W = {
    1: {"docking": 0.60, "bioactivity": 0.06, "qed": 0.07, "sa": 0.07, "energy": 0.14,
        "torsion": 0.06},
    2: {"docking": 0.40, "bioactivity": 0.14, "qed": 0.13, "sa": 0.13, "energy": 0.14,
        "torsion": 0.06},
    3: {"docking": 0.35, "bioactivity": 0.09, "qed": 0.08, "sa": 0.08, "energy": 0.28,
        "torsion": 0.12},
}
FIXED_W = {"docking": 0.450, "bioactivity": 0.097, "qed": 0.093, "sa": 0.093,
           "energy": 0.187, "torsion": 0.080}
PAIRS_STAGES = {
    1: ["docking", "bioactivity"],
    2: ["docking", "bioactivity", "qed", "sa"],
    3: ["docking", "bioactivity", "qed", "sa", "torsion", "energy"],
}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def run_dir(arm: str, target: int) -> pathlib.Path:
    return ROOT / f"runs/final/exp_{arm}_t{target}_s5/target{target}"


def load_detail(arm: str, target: int) -> list[dict]:
    """Per molecule rows, with duplicated log rows dropped.

    The A3 run on P2 restarted at step 432 and wrote that step six times, so a
    row is kept only the first time its (step, idx) pair is seen."""
    rows, seen = [], set()
    with open(run_dir(arm, target) / "detail.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            key = (r["step"], r["idx"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
    return rows


def final_window(rows: list[dict]) -> list[dict]:
    last = max(r["step"] for r in rows)
    return [r for r in rows if r["step"] >= last - WINDOW + 1]


def load_metrics(arm: str, target: int) -> dict[str, np.ndarray]:
    """metrics.csv as a column dictionary; non numeric fields become NaN."""
    path = run_dir(arm, target) / "metrics.csv"
    with open(path) as fh:
        header = fh.readline().strip().split(",")
        cols: list[list] = [[] for _ in header]
        step_col = header.index("step")
        seen_steps: set[str] = set()
        for line in fh:
            fields = line.rstrip("\n").split(",")
            # the A3 run on P2 restarted and wrote step 432 six times
            if fields[step_col] in seen_steps:
                continue
            seen_steps.add(fields[step_col])
            for i, field in enumerate(fields[: len(header)]):
                try:
                    cols[i].append(float(field))
                except ValueError:
                    cols[i].append(field if i == 1 else np.nan)
    out = {}
    for h, c in zip(header, cols):
        out[h] = np.array(c) if h == "phase" else np.array(
            [v if isinstance(v, float) else np.nan for v in c], dtype=float
        )
    return out


# --------------------------------------------------------------------------
# small statistics helpers
# --------------------------------------------------------------------------
def boot_ci(values: np.ndarray, stat=np.mean, n: int = 2000, alpha: float = 0.05):
    """Percentile bootstrap interval over molecules within one run."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, values.size, size=(n, values.size))
    draws = stat(values[idx], axis=1)
    return tuple(np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def boot_diff_ci(a: np.ndarray, b: np.ndarray, n: int = 2000, alpha: float = 0.05):
    """Interval for mean(a) minus mean(b), resampling both groups."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = RNG.integers(0, a.size, size=(n, a.size))
    ib = RNG.integers(0, b.size, size=(n, b.size))
    draws = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return tuple(np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def eta_squared(groups: list[np.ndarray]) -> float:
    """Proportion of variance in a pooled sample explained by group membership."""
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_between = sum(g.size * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((allv - grand) ** 2).sum()
    return float(ss_between / ss_total)


def ols(x: np.ndarray, y: np.ndarray):
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    return float(slope), float(intercept), r


def ring_sizes(smiles: str):
    if Chem is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return [len(r) for r in mol.GetRingInfo().AtomRings()]


# --------------------------------------------------------------------------
# per cell summaries
# --------------------------------------------------------------------------
def cell_summary(arm: str, target: int) -> dict:
    rows = final_window(load_detail(arm, target))
    valid = [r for r in rows if r.get("valid")]
    docked = [r for r in valid if r.get("docking") is not None]

    d = np.array([r["docking"] for r in docked])
    h = np.array([r["n_heavy"] for r in docked], dtype=float)
    qed = np.array([r["qed"] for r in docked])
    sa = np.array([r["sa"] for r in docked])
    tors = np.array([r["torsion"] for r in docked if r.get("torsion") is not None])
    ster = np.array([r["steric"] for r in docked if r.get("steric") is not None])
    le = d / h
    succ = (d < SUCC_DOCK) & (qed > SUCC_QED) & (sa < SUCC_SA)
    canon = {r["smiles"] for r in valid}

    return {
        "arm": arm,
        "target": target,
        "steps": sorted({r["step"] for r in rows}),
        "n_generated": len(rows),
        "n_valid": len(valid),
        "n_docked": len(docked),
        "validity": len(valid) / len(rows),
        "uniqueness": len(canon) / max(1, len(valid)),
        "dock_rate": len(docked) / max(1, len(valid)),
        "dock_mean": float(d.mean()),
        "dock_median": float(np.median(d)),
        "dock_p10": float(np.percentile(d, 10)),
        "dock_best": float(d.min()),
        "heavy_mean": float(h.mean()),
        "heavy_sd": float(h.std(ddof=1)),
        "le_mean": float(le.mean()),
        "qed_mean": float(qed.mean()),
        "sa_mean": float(sa.mean()),
        "sa_norm_mean": float(((10.0 - sa) / 9.0).mean()),
        "torsion_mean": float(tors.mean()),
        "steric_mean": float(ster.mean()),
        "succ_rate": 100.0 * succ.mean(),
        "succ_ci": [float(v) for v in boot_ci(succ.astype(float))],
        "dock_ci": [float(v) for v in boot_ci(d)],
        "le_ci": [float(v) for v in boot_ci(le)],
        # raw vectors are kept in memory only, for the pooled fits below
        "_d": d,
        "_h": h,
        "_qed": qed,
        "_sa": sa,
        "_tors": tors,
        # aligned with _h, for the size regressions; _tors above drops missing values
        # and so cannot be regressed against heavy atom count
        "_torsion": np.array(
            [r["torsion"] if r.get("torsion") is not None else np.nan for r in docked],
            dtype=float,
        ),
        "_energy": np.array(
            [r["energy"] if r.get("energy") is not None else np.nan for r in docked],
            dtype=float,
        ),
        "_le": le,
        "_succ": succ.astype(float),
    }


def size_correction(cells: dict) -> dict:
    """Per pocket regression of docking score on heavy atom count, pooled over arms."""
    out = {}
    for t in TARGETS:
        d = np.concatenate([cells[(a, t)]["_d"] for a in ARMS])
        h = np.concatenate([cells[(a, t)]["_h"] for a in ARMS])
        slope, intercept, r = ols(h, d)
        raw_groups = [cells[(a, t)]["_d"] for a in ARMS]
        res_groups = [
            cells[(a, t)]["_d"] - (intercept + slope * cells[(a, t)]["_h"]) for a in ARMS
        ]
        for a, res in zip(ARMS, res_groups):
            cells[(a, t)]["_res"] = res
            cells[(a, t)]["res_mean"] = float(res.mean())
            cells[(a, t)]["res_ci"] = [float(v) for v in boot_ci(res)]
        out[t] = {
            "slope": slope,
            "intercept": intercept,
            "r": r,
            "n": int(d.size),
            "eta2_raw": eta_squared(raw_groups),
            "eta2_residual": eta_squared(res_groups),
            "eta2_reduction": eta_squared(raw_groups) / eta_squared(res_groups),
            "residual_spread": float(
                max(x.mean() for x in res_groups) - min(x.mean() for x in res_groups)
            ),
            "raw_spread": float(
                max(x.mean() for x in raw_groups) - min(x.mean() for x in raw_groups)
            ),
        }
    return out


# Properties that are a sum over atoms or bonds, or that track molecular size, and
# so can move simply because the molecules got smaller. Docking is handled above.
SIZE_PROPS = ("_torsion", "_energy", "_qed", "_sa")
SIZE_PROP_NAMES = {"_torsion": "torsion", "_energy": "energy",
                   "_qed": "qed", "_sa": "sa"}


def _ols_residuals(h, y):
    """Fit y on h over the finite pairs and return slope, intercept, r and a
    residual array that carries NaN wherever the input did."""
    ok = np.isfinite(h) & np.isfinite(y)
    slope, intercept, r = ols(h[ok], y[ok])
    res = y - (intercept + slope * h)
    return slope, intercept, r, res


def size_correction_arms(cells: dict) -> dict:
    """The §4.6 subtraction applied to the other four properties, per arm.

    Internal energy sums over atoms and torsion strain sums over bonds, so a
    smaller molecule scores better on both whatever its geometry. QED and SA also
    move with size. The schedules do not generate equally sized molecules, so the
    ranking between them could be a size ranking wearing schedule labels. For each
    pocket the property is regressed on heavy atom count over the pooled arms and
    the arms are then compared on the residual, exactly as docking score is.
    """
    out = {}
    for t in TARGETS:
        h_all = np.concatenate([cells[(a, t)]["_h"] for a in ARMS])
        cell: dict = {}
        for key in SIZE_PROPS:
            y_all = np.concatenate([cells[(a, t)][key] for a in ARMS])
            slope, intercept, r, _ = _ols_residuals(h_all, y_all)
            raw_groups, res_groups = [], []
            per_arm = {}
            for a in ARMS:
                y, h = cells[(a, t)][key], cells[(a, t)]["_h"]
                res = y - (intercept + slope * h)
                y, res = y[np.isfinite(y)], res[np.isfinite(res)]
                raw_groups.append(y)
                res_groups.append(res)
                per_arm[a] = {
                    "raw_mean": float(y.mean()),
                    "res_mean": float(res.mean()),
                    "res_ci": [float(v) for v in boot_ci(res)],
                }
            e_raw, e_res = eta_squared(raw_groups), eta_squared(res_groups)
            cell[SIZE_PROP_NAMES[key]] = {
                "slope": slope, "intercept": intercept, "r": r,
                "eta2_raw": e_raw, "eta2_residual": e_res,
                "eta2_reduction": e_raw / e_res if e_res else float("inf"),
                "raw_spread": float(max(x.mean() for x in raw_groups)
                                    - min(x.mean() for x in raw_groups)),
                "residual_spread": float(max(x.mean() for x in res_groups)
                                         - min(x.mean() for x in res_groups)),
                "arms": per_arm,
            }
        out[str(t)] = cell
    return out


def size_correction_prior(cells: dict) -> dict:
    """How much of the prior to trained change survives holding size fixed.

    The molecules shrank from 31.4, 24.8 and 47.8 heavy atoms to about 24, so a
    drop in a quantity that sums over atoms or bonds is partly shrinkage. Prior and
    trained rows are pooled per pocket, the property is regressed on heavy atom
    count over that pool, and the two sides are then compared on the residual. The
    raw change is reported beside it so the size share is visible.
    """
    out = {}
    for t in TARGETS:
        pre = [r for r in prior_rows(t, PRIOR_PROP_STEPS)
               if r.get("valid") and r.get("docking") is not None]
        post = []
        for arm in ARMS:
            rows = load_detail(arm, t)
            last = max(r["step"] for r in rows)
            post += [r for r in rows if r["step"] >= last - FINAL_PROP_STEPS + 1
                     and r.get("valid") and r.get("docking") is not None]
        cell: dict = {"n_prior": len(pre), "n_final": len(post),
                      "heavy_prior": float(np.mean([r["n_heavy"] for r in pre])),
                      "heavy_final": float(np.mean([r["n_heavy"] for r in post]))}
        for key in ("torsion", "energy", "qed", "sa", "docking"):
            def arr(rows, f):
                return np.array([r[f] if r.get(f) is not None else np.nan
                                 for r in rows], dtype=float)
            ya, yb = arr(pre, key), arr(post, key)
            ha, hb = arr(pre, "n_heavy"), arr(post, "n_heavy")
            slope, intercept, r_, _ = _ols_residuals(
                np.concatenate([ha, hb]), np.concatenate([ya, yb]))
            ra = (ya - (intercept + slope * ha))
            rb = (yb - (intercept + slope * hb))
            ra, rb = ra[np.isfinite(ra)], rb[np.isfinite(rb)]
            ya, yb = ya[np.isfinite(ya)], yb[np.isfinite(yb)]
            raw_drop = 100.0 * (ya.mean() - yb.mean()) / ya.mean() if ya.mean() else float("nan")
            cell[key] = {
                "slope": slope, "r": r_,
                "raw_prior": float(ya.mean()), "raw_final": float(yb.mean()),
                "raw_drop_pct": float(raw_drop),
                "res_prior": float(ra.mean()), "res_final": float(rb.mean()),
                "res_change": float(rb.mean() - ra.mean()),
                "share_of_raw_change_explained_by_size": (
                    float(100.0 * (1.0 - abs(rb.mean() - ra.mean())
                                   / abs(yb.mean() - ya.mean())))
                    if abs(yb.mean() - ya.mean()) > 1e-12 else float("nan")
                ),
            }
        out[str(t)] = cell
    return out


# --------------------------------------------------------------------------
# yield: what filtering costs, and what learning the constraints buys
# --------------------------------------------------------------------------
# The joint bar. A molecule passes only if it is valid, docks, and clears every
# one of the six thresholds at once.
BAR_DOCK, BAR_QED, BAR_SA, BAR_TORSION, BAR_ENERGY = -7.0, 0.5, 5.0, 1.5, 150.0
PRIOR_STEPS = 14   # warmup steps 0..14, pooled over arms, as the prior proxy
PRIOR_PROP_STEPS = 9   # warmup steps 0..9 for the property comparison
FINAL_PROP_STEPS = 30  # last 30 steps for the property comparison


def passes_bar(r: dict) -> bool:
    return bool(
        r.get("valid")
        and r.get("docking") is not None
        and r["docking"] < BAR_DOCK
        and r.get("qed") is not None
        and r["qed"] > BAR_QED
        and r.get("sa") is not None
        and r["sa"] < BAR_SA
        and r.get("torsion") is not None
        and r["torsion"] < BAR_TORSION
        and r.get("energy") is not None
        and r["energy"] < BAR_ENERGY
    )


def prior_rows(target: int, max_step: int) -> list[dict]:
    """Near prior policy: the first warmup steps of one run.

    The four arms of a pocket share the seed, the starting weights and the
    warmup reward, so their warmup molecules are identical. Pooling them would
    count the same sample four times, so one arm is taken."""
    return [r for r in load_detail(ARMS[0], target) if r["step"] <= max_step]


def _yield_block(rows: list[dict]) -> dict:
    n = len(rows)
    valid = [r for r in rows if r.get("valid")]
    docked = [r for r in rows if r.get("docking") is not None]
    hits = [r for r in rows if passes_bar(r)]
    return {
        "n_generated": n,
        "n_valid": len(valid),
        "n_docked": len(docked),
        "n_pass": len(hits),
        "validity": 100.0 * len(valid) / n if n else 0.0,
        "yield_pct": 100.0 * len(hits) / n if n else 0.0,
        "per_hit": (n / len(hits)) if hits else None,
        "pass_rate_docked": 100.0 * len(hits) / len(docked) if docked else 0.0,
    }


def yield_analysis() -> dict:
    out = {"bar": {"docking": BAR_DOCK, "qed": BAR_QED, "sa": BAR_SA,
                   "torsion": BAR_TORSION, "energy": BAR_ENERGY},
           "prior": {}, "arms": {}, "totals": {}}
    tot = {"generated": 0, "valid": 0, "docked": 0}
    for t in TARGETS:
        pr = prior_rows(t, PRIOR_STEPS)
        out["prior"][str(t)] = _yield_block(pr)
        for arm in ARMS:
            rows = final_window(load_detail(arm, t))
            out["arms"][f"{arm}|{t}"] = _yield_block(rows)
        for arm in ARMS:
            allrows = load_detail(arm, t)
            tot["generated"] += len(allrows)
            tot["valid"] += sum(1 for r in allrows if r.get("valid"))
            tot["docked"] += sum(1 for r in allrows if r.get("docking") is not None)
    out["totals"] = tot
    return out


# --------------------------------------------------------------------------
# prior against trained policy, every objective at once
# --------------------------------------------------------------------------
PROPS = [
    ("validity", "Validity", None),
    ("torsion", "Torsion strain", "lower"),
    ("energy", "UFF internal energy (kcal/mol)", "lower"),
    ("steric", "Steric clash", "lower"),
    ("qed", "QED", "higher"),
    ("sa", "SA (raw)", "lower"),
    ("docking", "Vina (kcal/mol)", "lower"),
    ("bioactivity", "Activity prior", "lower"),
    ("n_heavy", "Heavy atoms", None),
]


def _prop_means(rows: list[dict]) -> dict:
    out = {}
    n = len(rows)
    out["validity"] = (sum(1 for r in rows if r.get("valid")) / n) if n else 0.0
    for key, _, _ in PROPS:
        if key == "validity":
            continue
        vals = [r[key] for r in rows if r.get(key) is not None]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def prior_to_final() -> dict:
    """Near prior (warmup steps 0 to 9) against the last 30 steps, over arms."""
    out = {}
    for t in TARGETS:
        pre = prior_rows(t, PRIOR_PROP_STEPS)
        post = []
        for arm in ARMS:
            rows = load_detail(arm, t)
            last = max(r["step"] for r in rows)
            post += [r for r in rows if r["step"] >= last - FINAL_PROP_STEPS + 1]
        a, b = _prop_means(pre), _prop_means(post)
        out[str(t)] = {
            "prior": a,
            "final": b,
            "n_prior": len(pre),
            "n_final": len(post),
            "torsion_drop_pct": 100.0 * (a["torsion"] - b["torsion"]) / a["torsion"],
            "energy_drop_pct": 100.0 * (a["energy"] - b["energy"]) / a["energy"],
            "docking_gain": a["docking"] - b["docking"],
        }
    return out


def matched_pair() -> dict:
    """A1 against A2 over the last 30 steps, valid molecules, per pocket."""
    out = {}
    for t in TARGETS:
        for arm in ("no_curriculum", "curriculum_weights"):
            rows = load_detail(arm, t)
            last = max(r["step"] for r in rows)
            w = [r for r in rows
                 if r["step"] >= last - FINAL_PROP_STEPS + 1 and r.get("valid")]
            out[f"{arm}|{t}"] = {
                k: float(np.mean([r[k] for r in w if r.get(k) is not None]))
                for k in ("torsion", "sa", "steric", "qed", "energy")
            }
    return out


# --------------------------------------------------------------------------
# ring statistics
# --------------------------------------------------------------------------
def ring_profile(smiles_list: list[str]) -> dict:
    counts: Counter[int] = Counter()
    containing: Counter[int] = Counter()
    n_mol = 0
    n_all_le7 = 0
    n_with_ring = 0
    n_gt6 = 0
    for s in smiles_list:
        rs = ring_sizes(s)
        if rs is None:
            continue
        n_mol += 1
        if rs:
            n_with_ring += 1
            counts.update(rs)
            containing.update(set(rs))
            if max(rs) <= 7:
                n_all_le7 += 1
            if max(rs) > 6:
                n_gt6 += 1
        else:
            n_all_le7 += 1  # acyclic molecules trivially satisfy the criterion
    total = sum(counts.values())
    hist = {k: 100.0 * v / total for k, v in sorted(counts.items())} if total else {}
    return {
        "n_molecules": n_mol,
        "n_with_ring": n_with_ring,
        "n_rings": total,
        "pct_rings_by_size": hist,
        "pct_rings_gt6": sum(v for k, v in hist.items() if k > 6),
        "pct_mol_with_ring_gt6": 100.0 * n_gt6 / max(1, n_mol),
        "pct_mol_all_rings_le7": 100.0 * n_all_le7 / max(1, n_mol),
        "pct_rings_5or6": sum(v for k, v in hist.items() if k in (5, 6)),
        "pct_mol_containing": {
            str(k): 100.0 * containing.get(k, 0) / max(1, n_mol) for k in range(3, 9)
        },
    }


def diversity_sample_size(n_small: int = 100, reps: int = 200, seed: int = 7) -> dict:
    """Is our 800 molecule diversity comparable with published 100 molecule figures?

    Mean pairwise Tanimoto estimates the same expected similarity at any sample
    size, so the sample should change the precision and not the value. This checks
    that on the runs rather than asserting it: diversity is recomputed on repeated
    random subsamples of n_small molecules per cell and compared with the 800
    molecule figure.
    """
    if Chem is None:
        return {}
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit import DataStructs

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rng = np.random.default_rng(seed)
    full = internal_diversity()
    out, diffs = {}, []
    for arm in ARMS:
        for t in TARGETS:
            rows = final_window(load_detail(arm, t))
            smis = [r["smiles"] for r in rows if r.get("valid") and r["smiles"]]
            fps = [gen.GetFingerprint(m)
                   for m in (Chem.MolFromSmiles(s) for s in smis) if m is not None]
            if len(fps) < n_small:
                continue
            vals = []
            for _ in range(reps):
                sub = [fps[i] for i in rng.choice(len(fps), n_small, replace=False)]
                sims = []
                for i in range(len(sub)):
                    sims += list(DataStructs.BulkTanimotoSimilarity(sub[i], sub[i + 1:]))
                vals.append(1.0 - float(np.mean(sims)))
            ref = full[f"{arm}|{t}"]["diversity"]
            out[f"{arm}|{t}"] = {"mean": float(np.mean(vals)),
                                 "sd": float(np.std(vals, ddof=1)),
                                 "full_800": ref,
                                 "difference": float(np.mean(vals) - ref)}
            diffs.append(abs(np.mean(vals) - ref))
    out["max_abs_difference"] = float(max(diffs)) if diffs else float("nan")
    out["n_small"] = n_small
    return out


def internal_diversity(n_sample: int = 800, seed: int = 1234) -> dict:
    """One minus the mean pairwise Tanimoto over Morgan fingerprints."""
    if Chem is None:
        return {}
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit import DataStructs

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rng = np.random.default_rng(seed)
    out = {}
    for arm in ARMS:
        for t in TARGETS:
            rows = final_window(load_detail(arm, t))
            smis = [r["smiles"] for r in rows if r.get("valid") and r["smiles"]]
            if len(smis) > n_sample:
                idx = rng.choice(len(smis), n_sample, replace=False)
                smis = [smis[i] for i in idx]
            fps = []
            for sm in smis:
                mol = Chem.MolFromSmiles(sm)
                if mol is not None:
                    fps.append(gen.GetFingerprint(mol))
            sims = []
            for i in range(len(fps)):
                sims += list(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))
            out[f"{arm}|{t}"] = {
                "diversity": 1.0 - float(np.mean(sims)) if sims else float("nan"),
                "n": len(fps),
            }
    return out


def ring_statistics() -> dict:
    out: dict[str, dict] = {
        "prior": {},
        "warmup": {},
        "arms": {},
        "ring_filtered": {},
        "pooled": {},
    }
    pool: dict[str, list[str]] = {}
    for t in TARGETS:
        prior = json.load(open(ROOT / f"runs/baseline_v2/prior_reference_target{t}.json"))
        prior_sm = [m["smiles"] for m in prior if m.get("valid") and m.get("smiles")]
        out["prior"][str(t)] = ring_profile(prior_sm)
        pool.setdefault("prior", []).extend(prior_sm)
        warm: list[str] = []
        for arm in ARMS:
            rows = load_detail(arm, t)
            warm += [
                r["smiles"] for r in rows if r["step"] < WARMUP and r.get("valid") and r["smiles"]
            ]
        out["warmup"][str(t)] = ring_profile(warm)
        pool.setdefault("warmup", []).extend(warm)
        for arm in ARMS:
            rows = final_window(load_detail(arm, t))
            sm = [r["smiles"] for r in rows if r.get("valid") and r["smiles"]]
            out["arms"][f"{arm}|{t}"] = ring_profile(sm)
            pool.setdefault(arm, []).extend(sm)
            # properties restricted to molecules whose rings are all 7 atoms or fewer
            keep = [
                r
                for r in rows
                if r.get("valid")
                and r.get("docking") is not None
                and (lambda rs: rs is not None and (not rs or max(rs) <= 7))(
                    ring_sizes(r["smiles"])
                )
            ]
            if keep:
                out["ring_filtered"][f"{arm}|{t}"] = {
                    "n": len(keep),
                    "dock_mean": float(np.mean([r["docking"] for r in keep])),
                    "qed_mean": float(np.mean([r["qed"] for r in keep])),
                    "sa_mean": float(np.mean([r["sa"] for r in keep])),
                    "heavy_mean": float(np.mean([r["n_heavy"] for r in keep])),
                }
    out["pooled"] = {k: ring_profile(v) for k, v in pool.items()}
    out["filtered_prior_vs_final"] = ring_filtered_prior_vs_final()
    return out


def _ring_ok(row: dict) -> bool:
    """Valid, docked, and every ring seven atoms or fewer (acyclic counts as ok)."""
    if not row.get("valid") or row.get("docking") is None:
        return False
    rs = ring_sizes(row["smiles"])
    return rs is not None and (not rs or max(rs) <= 7)


def _ring_block(rows: list[dict]) -> dict:
    keep = [r for r in rows if _ring_ok(r)]
    docked = [r for r in rows if r.get("valid") and r.get("docking") is not None]
    if not keep:
        return {"n": 0, "n_docked": len(docked)}
    return {
        "n": len(keep),
        "n_docked": len(docked),
        "share_of_docked": 100.0 * len(keep) / len(docked) if docked else float("nan"),
        "dock_mean": float(np.mean([r["docking"] for r in keep])),
        "qed_mean": float(np.mean([r["qed"] for r in keep])),
        "sa_mean": float(np.mean([r["sa"] for r in keep])),
        "heavy_mean": float(np.mean([r["n_heavy"] for r in keep])),
    }


def ring_filtered_prior_vs_final() -> dict:
    """The chemically sensible subset, prior against trained, on matched windows.

    The subset keeps only molecules whose every ring is seven atoms or fewer. The
    trained side is the last WINDOW steps pooled over the four arms, which is the
    window Table S9 reports per arm, so the pooled row and the per arm rows are
    the same molecules. The prior side is warmup steps 0 to 9 of one run, the only
    steps a prior has. Without a prior side the subset cannot be read as a gain or
    a loss, which is why it is computed here rather than per arm only.
    """
    out = {}
    for t in TARGETS:
        pre = prior_rows(t, PRIOR_PROP_STEPS)
        post = []
        for arm in ARMS:
            rows = load_detail(arm, t)
            last = max(r["step"] for r in rows)
            post += [r for r in rows if r["step"] >= last - WINDOW + 1]
        a, b = _ring_block(pre), _ring_block(post)
        cell = {"prior": a, "final": b}
        if a.get("n") and b.get("n"):
            cell["dock_gain"] = a["dock_mean"] - b["dock_mean"]
        out[str(t)] = cell
    return out


# --------------------------------------------------------------------------
# gradient cosines, compute, adaptive schedule
# --------------------------------------------------------------------------
PAIRS_TO_OBJ = {1: 2, 3: 3, 6: 4, 10: 5, 15: 6}


def gradient_cosines() -> dict:
    """Cosines grouped by the number of objectives active at the logging step."""
    buckets: dict[int, list[float]] = {}
    arms_seen: dict[int, set[str]] = {}
    n_points: dict[int, int] = {}
    for arm in ARMS:
        for t in TARGETS:
            path = run_dir(arm, t) / "gradient_cosines.jsonl"
            if not path.exists():
                continue
            for line in open(path):
                rec = json.loads(line)
                vals = [v for k, v in rec.items() if "_vs_" in k]
                k = PAIRS_TO_OBJ.get(len(vals))
                if k is None:
                    continue
                buckets.setdefault(k, []).extend(vals)
                arms_seen.setdefault(k, set()).add(ARM_LABEL[arm].split()[0])
                n_points[k] = n_points.get(k, 0) + 1
    return {
        str(k): {
            "mean": float(np.mean(v)),
            "min": float(np.min(v)),
            "max": float(np.max(v)),
            "pct_negative": 100.0 * float(np.mean(np.array(v) < 0)),
            "n_pairs": len(v),
            "n_points": n_points[k],
            "arms": sorted(arms_seen[k]),
        }
        for k, v in sorted(buckets.items())
    }


def compute_accounting() -> dict:
    per_run = {}
    for arm in ARMS:
        for t in TARGETS:
            m = load_metrics(arm, t)
            per_run[f"{arm}|{t}"] = {
                "hours": float(np.nansum(m["wall_seconds"]) / 3600.0),
                "steps": int(m["step"].max()) + 1,
                "t_score_frac": float(np.nansum(m["t_score"]) / np.nansum(m["wall_seconds"])),
            }
    hours = [v["hours"] for v in per_run.values()]
    return {
        "per_run": per_run,
        "total_hours": float(sum(hours)),
        "min_hours": float(min(hours)),
        "max_hours": float(max(hours)),
        "mean_score_fraction": float(np.mean([v["t_score_frac"] for v in per_run.values()])),
    }


def attrition() -> dict:
    """Where generated strings are lost, from metrics.csv, over every step of all
    twelve runs.

    The generated to valid step cannot be decomposed. metrics.csv counts valid and
    total only, detail.jsonl writes an empty string and a null atom count for every
    invalid sample, and no policy checkpoint was kept, so the three branches of the
    validity indicator cannot be separated after the fact and are not guessed at
    here. The valid to docked step is logged per cause and is reported.
    """
    per_run, tot = {}, {k: 0.0 for k in
                        ("n_total", "n_valid", "embed", "meeko", "nopose", "timeout")}
    for arm in ARMS:
        for t in TARGETS:
            m = load_metrics(arm, t)
            g = {
                "n_total": float(np.nansum(m["n_total"])),
                "n_valid": float(np.nansum(m["n_valid"])),
                "embed": float(np.nansum(m["dock_fail_embed"])),
                "meeko": float(np.nansum(m["dock_fail_meeko"])),
                "nopose": float(np.nansum(m["dock_fail_nopose"])),
                "timeout": float(np.nansum(m["dock_fail_timeout"])),
            }
            g["n_docked"] = g["n_valid"] - g["embed"] - g["meeko"] - g["nopose"] - g["timeout"]
            per_run[f"{arm}|{t}"] = g
            for k in tot:
                tot[k] += g[k]
    tot["n_invalid"] = tot["n_total"] - tot["n_valid"]
    tot["n_docked"] = (tot["n_valid"] - tot["embed"] - tot["meeko"]
                       - tot["nopose"] - tot["timeout"])
    tot["validity_pct"] = 100.0 * tot["n_valid"] / tot["n_total"]
    tot["dock_rate_pct"] = 100.0 * tot["n_docked"] / tot["n_valid"]
    tot["invalid_decomposable"] = False
    return {"per_run": per_run, "totals": tot}


def break_even(yields: dict, att: dict) -> dict:
    """When training becomes cheaper than filtering the prior, counted in docking calls.

    Docking is 92 percent of wall clock, so docking calls are the unit. A call is
    one QuickVina 2 invocation, which every valid molecule with an embedded
    conformer receives whether or not a pose comes back, so the count is
    n_valid - dock_fail_embed and not n_docked. Filtering pays d_prior calls per
    molecule that clears the joint bar. Training pays the run's own calls once and
    d_trained per molecule after that, so the two meet at
    C / (d_prior - d_trained) molecules. The cost is one run, because a
    practitioner picks one schedule rather than the whole grid, and the gradient
    updates are left out, which favours filtering.
    """
    def calls(rows: list[dict]) -> float:
        """QuickVina 2 invocations over a set of metrics.csv rows."""
        return float(np.nansum(rows["n_valid"]) - np.nansum(rows["dock_fail_embed"]))

    out = {}
    for t in TARGETS:
        p = yields["prior"][str(t)]
        m0 = load_metrics(ARMS[0], t)
        keep = m0["step"] <= PRIOR_STEPS
        prior_calls = calls({k: v[keep] for k, v in m0.items()})
        cell = {"prior_docked": p["n_docked"], "prior_calls": prior_calls,
                "prior_pass": p["n_pass"], "prior_generated": p["n_generated"]}
        cell["prior_dock_per_pass"] = (prior_calls / p["n_pass"]
                                       if p["n_pass"] else None)
        cell["prior_gen_per_pass"] = (p["n_generated"] / p["n_pass"]
                                      if p["n_pass"] else None)
        arms = {}
        for a in ARMS:
            c = yields["arms"][f"{a}|{t}"]
            g = att["per_run"][f"{a}|{t}"]
            cost = g["n_valid"] - g["embed"]
            m = load_metrics(a, t)
            last = float(np.nanmax(m["step"]))
            win = m["step"] > last - WINDOW
            d_tr = (calls({k: v[win] for k, v in m.items()}) / c["n_pass"]
                    if c["n_pass"] else None)
            row = {"train_dock_calls": cost, "dock_per_pass": d_tr,
                   "gen_per_pass": c["n_generated"] / c["n_pass"] if c["n_pass"] else None}
            if cell["prior_dock_per_pass"] and d_tr is not None:
                gap = cell["prior_dock_per_pass"] - d_tr
                row["break_even_molecules"] = cost / gap if gap > 0 else None
            else:
                row["break_even_molecules"] = None  # prior never cleared the bar
            arms[a] = row
        cell["arms"] = arms
        out[str(t)] = cell
    return out


ADAPTIVE_MIN_PHASE = 40    # --adaptive_min_phase
ADAPTIVE_FORCED = 100      # --adaptive_forced_intro


def adaptive_schedule() -> dict:
    """Every objective introduction of the three adaptive runs, with the two
    quantities the milestone of Eq. (9) compares and the phase length that the
    minimum-phase and forced branches test.

    The phase clock starts at step 0 for the first introduction, because
    phase_start is initialised to 0 rather than to the end of warmup, so the 75
    warmup steps count toward the first objective's phase. For every later
    introduction it starts at the previous introduction step.
    """
    out = {}
    for t in TARGETS:
        path = run_dir("adaptive", t) / "adaptive_introductions.json"
        recs = json.load(open(path))
        rows, prev = [], 0
        for r in recs:
            phase = r["step"] - prev
            if r["forced"]:
                trigger = "forced"
            elif phase <= ADAPTIVE_MIN_PHASE:
                trigger = "milestone, floor"
            else:
                trigger = "milestone"
            rows.append({
                "step": r["step"],
                "objective": r["objective"],
                "trigger_obj": r["trigger_obj"],
                "phase_steps": phase,
                "improvement": r["improvement"],
                "margin": r["threshold"],
                "ratio": r["improvement"] / r["threshold"] if r["threshold"] else None,
                "forced": r["forced"],
                "trigger": trigger,
            })
            prev = r["step"]
        out[str(t)] = rows
    return out


def table_milestones(intros: dict) -> str:
    """Table: the milestone arithmetic for all 15 introductions."""
    names = {"docking": "docking", "bioactivity": "activity prior", "qed": "QED",
             "sa": "SA", "energy": "internal energy", "torsion": "torsion strain"}
    n_mile = sum(1 for t in TARGETS for r in intros[str(t)] if not r["forced"])
    n_floor = sum(1 for t in TARGETS for r in intros[str(t)]
                  if r["trigger"] == "milestone, floor")
    n_tot = sum(len(intros[str(t)]) for t in TARGETS)
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{Every objective introduction made by the adaptive schedule, "
        r"with the arithmetic of Eq.~\eqref{eq:milestone} that produced it. "
        r"$\Delta$ is the measured improvement $\mathrm{MA}_{15}(f_j)_t - L_j$ of "
        r"the objective that was already active, and $k\tilde\sigma_j$ is the "
        r"margin it had to clear; both are in the raw units of that objective. "
        r"The phase column is $t - t_j$, the steps since the previous "
        r"introduction, counted from step 0 for the first row of each pocket. "
        f"Of {n_tot} "
        f"introductions, {n_mile} were triggered by the milestone and "
        f"{n_tot - n_mile} by the 100 step ceiling; in {n_floor} of the "
        r"milestone cases the improvement was already in hand when the 40 step "
        r"minimum phase expired, so the floor and not the test set the timing.}",
        r"\label{tab:milestones}",
        r"\begin{tabular}{llrrrrl}",
        r"\toprule",
        r"Pocket & Objective added & Step & Phase & $\Delta$ & $k\tilde\sigma_j$"
        r" & Trigger \\",
        r" & & & (steps) & & & \\",
        r"\midrule",
    ]
    for i, t in enumerate(TARGETS):
        if i:
            lines.append(r"\midrule")
        for j, r in enumerate(intros[str(t)]):
            lab = f"P{t}" if j == 0 else ""
            trig = r["trigger"]
            if trig == "forced":
                trig = r"\textbf{forced}"
            lines.append(" & ".join([
                lab, names[r["objective"]], str(r["step"]), str(r["phase_steps"]),
                f"{r['improvement']:.3f}", f"{r['margin']:.3f}", trig]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def calibration_table() -> dict:
    out = {}
    for t in TARGETS:
        b = json.load(open(ROOT / f"runs/baseline_v2/calibrated_bounds_target{t}.json"))
        out[str(t)] = {
            "n_scored": b["n_scored"],
            "bounds": b["bounds"],
            "prior_fit": b["docking_vs_heavy_atoms_fit"],
        }
    return out


# --------------------------------------------------------------------------
# LaTeX tables
# --------------------------------------------------------------------------
def fmt(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def table1(cells, fits) -> str:
    lines = [
        r"\begin{sidewaystable}[htbp]",
        r"\caption{Generation and scoring statistics over the final 75 post warmup steps of "
        r"each run, one run per cell. Heavy atom count is placed next to the docking columns "
        r"because the two move together. Validity is the fraction of generated strings that "
        r"parse to a molecule and the docking rate is the fraction of those that produced a "
        r"pose; all other columns are computed over docked molecules. SA is the raw RDKit score, where lower is better. LE is the docking "
        r"score divided by heavy atom count. Success is the percentage of docked molecules with "
        r"Vina below $-7$~kcal/mol, QED above 0.5 and SA below 5. Bold marks the best value per "
        r"pocket for the success criterion only, which is the paper's multi property endpoint. "
        r"The A3 run on P2 stopped at step 432 rather than 524, so its window is steps 358 to 432.}",
        r"\label{tab:main}",
        r"\begin{tabular}{llrrrrrrrrrrrr}",
        r"\toprule",
        r"Pocket & Arm & Val. & Dock & $\bar d$ & med. $d$ & $d_{10}$ & $\bar h$ & LE & "
        r"QED & SA & Tor. & Ster. & Succ. \\",
        r" & & & rate & \multicolumn{3}{c}{(kcal/mol)} & (atoms) & & & & & & (\%) \\",
        r"\midrule",
    ]
    for t in TARGETS:
        best = max(ARMS, key=lambda a: cells[(a, t)]["succ_rate"])
        for i, a in enumerate(ARMS):
            c = cells[(a, t)]
            succ = fmt(c["succ_rate"], 1)
            if a == best:
                succ = r"\textbf{" + succ + "}"
            lines.append(
                " & ".join(
                    [
                        TARGET_LABEL[t] if i == 0 else "",
                        ARM_LABEL[a],
                        fmt(c["validity"], 3),
                        fmt(c["dock_rate"], 3),
                        fmt(c["dock_mean"], 2),
                        fmt(c["dock_median"], 2),
                        fmt(c["dock_p10"], 2),
                        fmt(c["heavy_mean"], 1),
                        fmt(c["le_mean"], 4),
                        fmt(c["qed_mean"], 3),
                        fmt(c["sa_mean"], 2),
                        fmt(c["torsion_mean"], 2),
                        fmt(c["steric_mean"], 3),
                        succ,
                    ]
                )
                + r" \\"
            )
        lines.append(r"\midrule" if t != TARGETS[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{sidewaystable}"]
    return "\n".join(lines)


def table_yield(y) -> str:
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{End to end yield. A molecule passes the joint bar only if it is "
        r"valid and docks, with Vina below $-7$~kcal/mol, QED above 0.5, raw SA below "
        r"5, torsion strain below 1.5 and UFF internal energy below 150~kcal/mol. The "
        r"prior row uses warmup steps 0 to 14 of one run per pocket, 480 molecules, "
        r"during which the reward contains only the validity "
        r"and size terms. The schedule rows use the final 75 steps. No molecule passed "
        r"the bar on P2 under the prior, so that entry is a lower bound.}",
        r"\label{tab:yield}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Pocket & Policy & Generated & Passing & Yield (\%) & Per passing \\",
        r"\midrule",
    ]
    for t in TARGETS:
        pr = y["prior"][str(t)]
        lines.append(" & ".join([
            TARGET_LABEL[t], "pretrained prior", str(pr["n_generated"]),
            str(pr["n_pass"]), fmt(pr["yield_pct"], 2),
            (fmt(pr["per_hit"], 0) if pr["per_hit"] else r"$>$480")]) + r" \\")
        for a in ARMS:
            c = y["arms"][f"{a}|{t}"]
            lines.append(" & ".join([
                "", ARM_LABEL[a], str(c["n_generated"]), str(c["n_pass"]),
                fmt(c["yield_pct"], 2), fmt(c["per_hit"], 1)]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_prior_final(p2f) -> str:
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{The pretrained prior against the trained policies, on every "
        r"measured property. The prior column uses warmup steps 0 to 9 of one run "
        r"per pocket; the trained column pools the last 30 steps of the four runs of "
        r"that pocket. Both pass through the identical scoring pipeline, so the "
        r"comparison is internal and nothing differs except the training. Steric clash "
        r"and the bioactivity surrogate are the two properties that move least "
        r"consistently; steric clash is never rewarded.}",
        r"\label{tab:priorfinal}",
        r"\begin{tabular}{l" + "rr" * len(TARGETS) + "}",
        r"\toprule",
        r" & " + " & ".join(r"\multicolumn{2}{c}{" + TARGET_LABEL[t] + "}"
                           for t in TARGETS) + r" \\",
        "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i)
                for i in range(len(TARGETS))),
        r"Property & " + " & ".join("prior & trained" for _ in TARGETS) + r" \\",
        r"\midrule",
    ]
    nd = {"validity": 2, "torsion": 2, "energy": 0, "steric": 2,
          "qed": 2, "sa": 2, "docking": 2, "bioactivity": 2, "n_heavy": 1}
    for key, lab, _ in PROPS:
        cells = []
        for t in TARGETS:
            d = p2f[str(t)]
            cells += [fmt(d["prior"][key], nd[key]), fmt(d["final"][key], nd[key])]
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_weights() -> str:
    names = {"docking": "Docking", "bioactivity": "Bioactivity", "qed": "QED",
             "sa": "SA", "energy": "Internal energy", "torsion": "Torsion strain"}
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{The weight budget control. A1's fixed weight vector is the "
        r"arithmetic mean of A2's three stage vectors, term by term. The two "
        r"schedules therefore spend an identical total weight budget on every "
        r"objective and differ only in when they spend it, which is what allows "
        r"timing to be separated from weight.}",
        r"\label{tab:weights}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Objective & A2 stage 1 & A2 stage 2 & A2 stage 3 & mean & A1 fixed \\",
        r"\midrule",
    ]
    for key, lab in names.items():
        vals = [STAGE_W[s][key] for s in (1, 2, 3)]
        lines.append(" & ".join(
            [lab] + [f"{v:.2f}" for v in vals]
            + [f"{sum(vals) / 3:.4f}", f"\\textbf{{{FIXED_W[key]:.3f}}}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_runlengths(cells: dict, compute: dict) -> str:
    """Exact start and stop of every run, because Section 3.8, Figure 2 and
    Table 6 each quote a length and the configured budgets were not all equal."""
    short = {"no_curriculum": "A1 flat", "curriculum_weights": "A2 staged weights",
             "curriculum_pairs": "A3 staged pairs", "adaptive": "A4 adaptive"}
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{Exact length of every run, so that the step counts quoted in "
        r"Section~\ref{sec:protocol}, Figure~\ref{fig:training} and Table~\ref{tab:main} can be "
        r"checked against one another. \emph{Configured} is the step budget the run was "
        r"launched with and \emph{last step} is the last step it actually logged. Two runs "
        r"were launched with a larger budget than the rest and all runs were stopped at "
        r"about 525 steps for comparability; A3 on P2 ended early, at step 432. The analysis "
        r"window is the last 75 logged steps of each run, which is why it differs between "
        r"rows, and every comparison in the paper is made over windows of equal length.}",
        r"\label{tab:runlengths}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Pocket & Schedule & Configured & Last step & Window & Hours \\",
        r"\midrule",
    ]
    import json as _json
    for t_ in TARGETS:
        for i, a in enumerate(ARMS):
            cfg = _json.loads((run_dir(a, t_) / "config.json").read_text())
            c = compute["per_run"][f"{a}|{t_}"]
            s = cells[(a, t_)]["steps"]
            lines.append(
                f"{'P'+str(t_) if i == 0 else ''} & {short[a]} & {cfg['total_steps']} & "
                f"{c['steps'] - 1} & {min(s)}--{max(s)} & {c['hours']:.1f} \\\\"
            )
        if t_ != TARGETS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_sizecorrected(prior_fits: dict, arm_fits: dict) -> str:
    """Panel (a): the prior to trained change before and after the size subtraction.
    Panel (b): the schedule means on the residual, so the ranking can be read with
    size held fixed."""
    lab = {"torsion": "Torsion strain", "energy": "Internal energy",
           "qed": "QED", "sa": "SA (raw)", "docking": "Docking"}
    short = {"no_curriculum": "A1", "curriculum_weights": "A2",
             "curriculum_pairs": "A3", "adaptive": "A4"}
    lines = [
        r"\begin{table}[tbp]",
        r"\caption{The size subtraction of Section~\ref{sec:size} applied to the "
        r"remaining properties. Internal energy sums over atoms and torsion strain sums "
        r"over bonds, so both fall when a molecule shrinks whatever its geometry, and QED "
        r"and SA also move with size. (a) Prior against trained on the windows of "
        r"Table~\ref{tab:priorfinal}, with the property regressed on heavy atom count over "
        r"the pooled rows of both sides; \emph{size share} is the percentage of the raw "
        r"change that the regression accounts for, and a negative value means the change "
        r"is larger once size is held fixed. (b) Schedule means on the residual over the "
        r"final 75 steps, with the regression fitted over the pooled arms of a pocket; "
        r"the pair in brackets marks the leading schedule on the raw mean and on the "
        r"residual, and the two differ only where the raw ranking was a size ranking. "
        r"Mean heavy atom count goes from 26.9, 21.5 and 32.3 over the prior window to "
        r"23.4, 23.3 and 23.9 over the trained one on P0, P1 and P2.}",
        r"\label{tab:sizecorrected}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"\multicolumn{6}{l}{\emph{(a) prior against trained}} \\",
        r"Pocket & Property & Raw & Change (\%) & Residual & Size (\%) \\",
        r"\midrule",
    ]
    for t in TARGETS:
        c = prior_fits[str(t)]
        head = f"P{t}"
        for i, k in enumerate(("torsion", "energy", "qed", "sa", "docking")):
            d = c[k]
            nd = 1 if abs(d["raw_prior"]) >= 100 else 3
            raw = f"{d['raw_prior']:.{nd}f}$\\to${d['raw_final']:.{nd}f}"
            lines.append(
                f"{head if i == 0 else ''} & {lab[k]} & {raw} & "
                f"{d['raw_drop_pct']:+.1f} & {d['res_change']:+.3f} & "
                f"{d['share_of_raw_change_explained_by_size']:+.1f} \\\\"
            )
        if t != TARGETS[-1]:
            lines.append(r"\midrule")
    lines += [
        r"\midrule",
        r"\multicolumn{6}{l}{\emph{(b) schedules on the residual}} \\",
        r"Pocket & Property & " + " & ".join(short[a] for a in ARMS) + r" \\",
        r"\midrule",
    ]
    for t in TARGETS:
        c = arm_fits[str(t)]
        for i, k in enumerate(("torsion", "energy", "qed", "sa")):
            d = c[k]
            better = max if k == "qed" else min
            braw = better(ARMS, key=lambda a: d["arms"][a]["raw_mean"])
            bres = better(ARMS, key=lambda a: d["arms"][a]["res_mean"])
            cells_ = " & ".join(
                (r"\textbf{" + f"{d['arms'][a]['res_mean']:+.3f}" + "}")
                if a == bres else f"{d['arms'][a]['res_mean']:+.3f}"
                for a in ARMS
            )
            note = f"{short[braw]}/{short[bres]}"
            lines.append(
                f"{'P'+str(t) if i == 0 else ''} & {lab[k]} ({note}) & {cells_} \\\\"
            )
        if t != TARGETS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table2(calib) -> str:
    obj_label = {
        "docking": "Docking (kcal/mol)",
        "bioactivity": "Activity prior",
        "qed": "QED",
        "sa": "SA (raw)",
        "energy": "Internal energy (kcal/mol)",
        "torsion": "Torsion strain",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\caption{Reward normalisation bounds, estimated once per pocket from at least 300 "
        r"docked molecules sampled from the frozen prior and then held fixed for every run. "
        r"$q^{5}$ and $q^{95}$ are the fifth and ninety fifth percentiles used in Eq.~(3). "
        r"The same samples give the frozen prior regression of docking score on heavy atom "
        r"count that is reported in Section~\ref{sec:size}.}",
        r"\label{tab:calibration}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Pocket & Objective & $q^{5}$ & $q^{95}$ & mean & s.d. & $n$ \\",
        r"\midrule",
    ]
    for t in TARGETS:
        c = calib[str(t)]
        for i, (k, lab) in enumerate(obj_label.items()):
            b = c["bounds"][k]
            nd = 2 if abs(b["mean"]) < 100 else 1
            lines.append(
                " & ".join(
                    [
                        TARGET_LABEL[t] if i == 0 else "",
                        lab,
                        fmt(b["lo"], nd),
                        fmt(b["hi"], nd),
                        fmt(b["mean"], nd),
                        fmt(b["sd"], nd),
                        str(b["n"]),
                    ]
                )
                + r" \\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table3(cos) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\caption{Pairwise cosine similarity between per objective policy gradients, logged "
        r"every 25 steps and pooled over the three pockets, grouped by the number of objectives "
        r"active at the logging step. Only the arms that pass through a given number of active "
        r"objectives contribute to that row. In a scalarised single trajectory policy "
        r"gradient each per objective gradient is a scalar reward multiplied by the same "
        r"$\nabla_\theta \log \pi_\theta$, so high cosine similarity is partly a structural "
        r"property of the estimator and not only an empirical observation about the objectives.}",
        r"\label{tab:cosine}",
        r"\begin{tabular}{rrrrrrrl}",
        r"\toprule",
        r"Active & mean & min & max & \% below & pairs & logging & Arms \\",
        r"objectives & & & & zero & & points & \\",
        r"\midrule",
    ]
    for k, v in sorted(cos.items(), key=lambda kv: int(kv[0])):
        lines.append(
            " & ".join(
                [
                    k,
                    fmt(v["mean"], 2),
                    fmt(v["min"], 2),
                    fmt(v["max"], 2),
                    fmt(v["pct_negative"], 1),
                    str(v["n_pairs"]),
                    str(v["n_points"]),
                    ", ".join(v["arms"]),
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table4(cells) -> str:
    """Arm ranking under four candidate primary metrics."""
    metrics = [
        ("Raw docking score", lambda c: c["dock_mean"], False),
        ("Size corrected score", lambda c: c["res_mean"], False),
        ("Ligand efficiency", lambda c: c["le_mean"], False),
        ("Composite success rate", lambda c: -c["succ_rate"], False),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\caption{Arm ranking under four candidate primary metrics, where 1 is best. Lower is "
        r"better for docking score, for the size corrected residual and for ligand efficiency, "
        r"and higher is better for the success rate. A1 ranks first on raw docking score on all "
        r"three pockets and last on ligand efficiency on all three. A4 ranks first on the "
        r"composite success rate on all three pockets, first on ligand efficiency on two of "
        r"three, and first on the size corrected score on two of three. No arm holds its rank "
        r"across the four metrics. Arm names are given in Table~\ref{tab:main}.}",
        r"\label{tab:ranking}",
        r"\begin{tabular}{ll" + "r" * len(ARMS) + "}",
        r"\toprule",
        r"Pocket & Primary metric & "
        + " & ".join(ARM_LABEL[a].split()[0] for a in ARMS)
        + r" \\",
        r"\midrule",
    ]
    for t in TARGETS:
        for i, (name, key, _) in enumerate(metrics):
            vals = {a: key(cells[(a, t)]) for a in ARMS}
            order = sorted(ARMS, key=lambda a: vals[a])
            rank = {a: order.index(a) + 1 for a in ARMS}
            lines.append(
                " & ".join(
                    [TARGET_LABEL[t] if i == 0 else "", name]
                    + [str(rank[a]) for a in ARMS]
                )
                + r" \\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table5(ringstats) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\caption{Properties of the subset of generated molecules whose rings are all seven "
        r"atoms or fewer, over the same final window. $n$ is the number of docked molecules in "
        r"the subset out of 2400 generated, except for A3 on P2 where 2560 molecules were "
        r"generated. Mean docking scores in this subset are 0.1 to 1.4~kcal/mol weaker than over "
        r"the full output, because the large ring molecules excluded here are also the largest.}",
        r"\label{tab:ringfiltered}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Pocket & Arm & $n$ & $\bar d$ (kcal/mol) & QED & SA \\",
        r"\midrule",
    ]
    for t in TARGETS:
        first = True
        for a in ARMS:
            r = ringstats["ring_filtered"].get(f"{a}|{t}")
            if r is None:
                continue
            lines.append(
                " & ".join(
                    [
                        TARGET_LABEL[t] if first else "",
                        ARM_LABEL[a],
                        str(r["n"]),
                        fmt(r["dock_mean"], 2),
                        fmt(r["qed_mean"], 3),
                        fmt(r["sa_mean"], 2),
                    ]
                )
                + r" \\"
            )
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
def main() -> None:
    cells = {(a, t): cell_summary(a, t) for a in ARMS for t in TARGETS}
    fits = size_correction(cells)

    succ_delta = {}
    for t in TARGETS:
        a4, a1 = cells[("adaptive", t)]["_succ"], cells[("no_curriculum", t)]["_succ"]
        lo, hi = boot_diff_ci(a4, a1)
        succ_delta[str(t)] = {
            "delta_pp": 100.0 * (a4.mean() - a1.mean()),
            "ci_pp": [100.0 * lo, 100.0 * hi],
        }

    le_delta = {}
    for t in TARGETS:
        a4, a1 = cells[("adaptive", t)]["_le"], cells[("no_curriculum", t)]["_le"]
        lo, hi = boot_diff_ci(a4, a1)
        le_delta[str(t)] = {"delta": a4.mean() - a1.mean(), "ci": [lo, hi]}

    ringstats = ring_statistics() if Chem is not None else {}
    yields = yield_analysis()
    p2f = prior_to_final()

    numbers = {
        "window_steps": WINDOW,
        "warmup_steps": WARMUP,
        "success_criterion": {"dock": SUCC_DOCK, "qed": SUCC_QED, "sa": SUCC_SA},
        "cells": {
            f"{a}|{t}": {k: v for k, v in cells[(a, t)].items() if not k.startswith("_")}
            for a in ARMS
            for t in TARGETS
        },
        "size_fits": {str(k): v for k, v in fits.items()},
        "size_fits_properties": size_correction_arms(cells),
        "size_fits_prior": size_correction_prior(cells),
        "success_delta_adaptive_minus_flat": succ_delta,
        "le_delta_adaptive_minus_flat": le_delta,
        "calibration": calibration_table(),
        "gradient_cosines": gradient_cosines(),
        "compute": compute_accounting(),
        "attrition": attrition(),
        "break_even": break_even(yields, attrition()),
        "adaptive_introductions": adaptive_schedule(),
        "rings": ringstats,
        "yield": yields,
        "prior_to_final": p2f,
        "matched_pair": matched_pair(),
        "diversity": internal_diversity() if Chem is not None else {},
        "diversity_sample_size": diversity_sample_size() if Chem is not None else {},
        "stage_weights": {str(k): v for k, v in STAGE_W.items()},
        "fixed_weights": FIXED_W,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float))

    tables = {
        "table2_main.tex": table1(cells, fits),
        "table1_calibration.tex": table2(numbers["calibration"]),
        "table_yield.tex": table_yield(yields),
        "table_priorfinal.tex": table_prior_final(p2f),
        "table_weights.tex": table_weights(),
        "table_milestones.tex": table_milestones(numbers["adaptive_introductions"]),
        "table4_cosine.tex": table3(numbers["gradient_cosines"]),
        "table3_ranking.tex": table4(cells),
        "table5_ringfiltered.tex": table5(ringstats) if ringstats else "",
        "table_runlengths.tex": table_runlengths(cells, numbers["compute"]),
        "table_sizecorrected.tex": table_sizecorrected(
            numbers["size_fits_prior"], numbers["size_fits_properties"]),
    }
    (OUT / "tables").mkdir(exist_ok=True)
    for name, body in tables.items():
        if body:
            (OUT / "tables" / name).write_text(body + "\n")

    # short console report for manual checking against RESULTS_ANALYSIS.md
    print("=== YIELD: molecules generated per molecule passing the joint bar ===")
    print("pocket  prior            A1      A2      A3      A4")
    for t in TARGETS:
        pr = yields["prior"][str(t)]
        cell = (f"1 per {pr['per_hit']:.0f}" if pr["per_hit"]
                else f"0 in {pr['n_generated']}")
        row = "  ".join(
            f"1/{yields['arms'][f'{a}|{t}']['per_hit']:.1f}" for a in ARMS)
        print(f"  P{t}   {cell:15s} {row}")
    print("\nyield as percent of generated:")
    for t in TARGETS:
        print(f"  P{t}   prior {yields['prior'][str(t)]['yield_pct']:.2f}   " +
              "  ".join(f"{a[:4]} {yields['arms'][f'{a}|{t}']['yield_pct']:.2f}"
                        for a in ARMS))
    print("\ndecomposition, prior against adaptive:")
    for t in TARGETS:
        pr, ad = yields["prior"][str(t)], yields["arms"][f"adaptive|{t}"]
        print(f"  P{t}  validity {pr['validity']:.1f} -> {ad['validity']:.1f}"
              f"   pass rate among docked {pr['pass_rate_docked']:.2f}"
              f" -> {ad['pass_rate_docked']:.2f}")
    tt = yields["totals"]
    print(f"\ntotals: {tt['generated']} generated, {tt['valid']} valid, "
          f"{tt['docked']} docked")

    print("\n=== PRIOR (warmup steps 0 to 9) AGAINST FINAL (last 30 steps) ===")
    for t in TARGETS:
        d = p2f[str(t)]
        print(f"  P{t}  " + "  ".join(
            f"{lab.split()[0]} {d['prior'][k]:.2f}->{d['final'][k]:.2f}"
            for k, lab, _ in PROPS))
        print(f"       torsion {d['torsion_drop_pct']:.0f}% down, "
              f"energy {d['energy_drop_pct']:.0f}% down, "
              f"docking {d['docking_gain']:+.2f} kcal/mol")

    print("\narm                  t  dock   HA    QED   SA    LE      succ%  resid")
    for t in TARGETS:
        for a in ARMS:
            c = cells[(a, t)]
            print(
                f"{a:20s} {t}  {c['dock_mean']:.2f} {c['heavy_mean']:.1f} "
                f"{c['qed_mean']:.3f} {c['sa_mean']:.2f} {c['le_mean']:.4f} "
                f"{c['succ_rate']:.1f}   {c['res_mean']:+.3f}"
            )
    print("\npocket  slope      r      n     eta2_raw  eta2_res  reduction")
    for t in TARGETS:
        f = fits[t]
        print(
            f"  P{t}   {f['slope']:.3f}  {f['r']:.3f}  {f['n']}  "
            f"{f['eta2_raw']:.4f}    {f['eta2_residual']:.4f}    {f['eta2_reduction']:.1f}x"
        )
    print("\nsuccess delta adaptive minus flat (pp, 95% CI):")
    for t, v in succ_delta.items():
        print(f"  P{t}  {v['delta_pp']:+.1f}  [{v['ci_pp'][0]:+.1f}, {v['ci_pp'][1]:+.1f}]")
    if ringstats:
        print("\nrings larger than 6 atoms, percent of all rings:")
        for t in TARGETS:
            row = [f"prior {ringstats['prior'][str(t)]['pct_rings_gt6']:.1f}",
                   f"warmup {ringstats['warmup'][str(t)]['pct_rings_gt6']:.1f}"]
            row += [f"{a[:4]} {ringstats['arms'][f'{a}|{t}']['pct_rings_gt6']:.1f}" for a in ARMS]
            print(f"  P{t}  " + "  ".join(row))
        print("\nmolecules with all rings <= 7 atoms, percent:")
        for t in TARGETS:
            print(
                f"  P{t}  "
                + "  ".join(
                    f"{a[:4]} {ringstats['arms'][f'{a}|{t}']['pct_mol_all_rings_le7']:.1f}"
                    for a in ARMS
                )
            )
    c = numbers["compute"]
    print(
        f"\ncompute: {c['total_hours']:.0f} h total, {c['min_hours']:.1f} to "
        f"{c['max_hours']:.1f} h per run, scoring is "
        f"{100 * c['mean_score_fraction']:.0f} percent of wall clock"
    )
    print(f"\nwrote {OUT / 'numbers.json'} and {len(tables)} tables")


if __name__ == "__main__":
    sys.exit(main())
