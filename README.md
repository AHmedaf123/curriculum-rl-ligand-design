# Curriculum Scheduled Multi Objective Reinforcement Learning with Physical Plausibility Terms for Structure Based Ligand Design

[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)

Official implementation of the paper **Curriculum scheduled multi objective reinforcement learning with physical plausibility terms for structure based ligand design**.

## Abstract

Generative models for structure based drug design often propose molecules that score well on predicted affinity but carry strained torsions and high internal energy, and such geometry rarely survives experiment. The field answers this after the fact: benchmarks like PoseBusters and PoseCheck score poses so pipelines can filter out failures. Filtering improves what is kept, not what is produced, and the generator learns nothing from it. We asked whether those constraints can be learned instead, and trained a pocket conditioned autoregressive policy over ligand SMILES whose reward joins torsional strain and internal energy to docking, an activity prior, drug likeness and synthetic accessibility. Because timing is itself a design choice, we compared four ways of phasing them in on three CrossDocked2020 pockets. In the shared warmup one molecule in 480 cleared a joint bar on validity, docking, drug likeness, synthetic accessibility, strain and internal energy, and none did on one pocket. After training, the adaptive schedule cleared it about one in five on every pocket, the others one in 6 to 11. Strain and internal energy fell, docking improved even as molecules got smaller, and PoseBusters validity rose from 75.6 to 83.7 percent on a check the reward never saw, while PoseCheck clash counts rose. Each cell used one seed. Here the reward did the filter's work.

## Schedules Compared

| Arm | Paper | `--arm` value | What it does |
|-----|-------|---------------|--------------|
| A1 | Flat | `no_curriculum` | Fixed weights throughout. The control. |
| A2 | Staged weights | `curriculum_weights` | Three staged weight vectors, matched to A1 on total weight. |
| A3 | Staged pairs | `curriculum_pairs` | Objectives switched on in groups. |
| A4 | Adaptive | `adaptive` | Adds the next objective once a pre registered improvement milestone is met. |

Six objectives enter the reward: docking (QuickVina 2), a GNN activity prior, QED, synthetic accessibility, torsional strain and UFF internal energy. A seventh property, intraligand steric clash, is logged but never rewarded.

## Datasets

| Dataset | Purpose | Source |
|---------|---------|--------|
| CrossDocked2020 | Policy pretraining and the three evaluation pockets | [GitHub](https://github.com/gnina/models) |
| TargetDiff split | Preprocessed CrossDocked2020 test split for RL | [GitHub](https://github.com/guanjq/targetdiff) |
| ChEMBL 36 | Activity prior pretraining | [ChEMBL](https://www.ebi.ac.uk/chembl/) |
| PDBbind v2020 (refined) | Activity prior fine tuning | [PDBbind](https://www.pdbbind-plus.org.cn/) |

Nothing is redistributed here. The three pockets reported in the paper are targets 0 (BSD_ASPTE), 1 (GLMU_STRPN) and 2 (GRK4_HUMAN).

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Two packages need a one line patch, described at the bottom of `requirements.txt`. QuickVina 2 is not included: place the binary at `docking/qvina02` and verify it with `sha256sum -c docking/qvina02.sha256`.

## Usage

### Activity Prior Pretraining (ChEMBL)
```bash
python GNN-pretraining.py
```

### Activity Prior Fine Tuning (PDBbind)
```bash
python GNN-finetuning.py
```

### Policy Pretraining
```bash
python pretraining.py --dataset_path ./data/ --vocab_path ./ProtLigVoc.txt --ckpt_save_path ./checkpoints/
```

### Reward Calibration
```bash
python calibrate_bounds.py --targets 0 1 2
```

### RL Fine Tuning (Molecule Generation)
```bash
python generation_finetuning.py \
    --ckpt_load_path final.pt \
    --targets 0 \
    --arm curriculum_weights \
    --n_steps 525 --warmup_steps 75 --stage_length 150 \
    --bounds_file runs/baseline_v2/calibrated_bounds_target0.json \
    --out runs/final/exp_curriculum_weights_t0_s0 \
    --seed 0
```

### Full Grid (4 arms x 3 pockets)
```bash
python run_queue.py --out runs/final --prior_ckpt final.pt --bounds_dir runs/baseline_v2
```

### Reproduce the Paper's Numbers and Figures

Run from the repository root.
```bash
python paper/scripts/ligandgpt_analysis.py   # reads runs/, writes paper/numbers.json
python paper/scripts/make_figures.py         # reads numbers.json, writes paper/figures/
```

The external checks (PoseBusters, PoseCheck) run in a separate Python 3.14 environment:
```bash
python paper/scripts/external_validation.py \
    --receptor-root data/test_set \
    --train-lmdb data/crossdocked.lmdb/ligands/train.lmdb
```

### Tests
```bash
python -m unittest discover -s tests -v
```

## Model Architecture

| Component | Details |
|-----------|---------|
| Policy | Dual channel transformer (3DMolFormer backbone), 12 layers, 12 heads, 768 dim, about 92M parameters |
| Activity prior | 5 GIN + 2 GAT layers, hidden dim 256, ligand only (never sees the pocket) |

## What Is Not Included

This repository holds source code only. Model weights, per molecule logs (about 676 MB), computed result files and third party datasets are not distributed. Because the logs are absent, `make_figures.py` runs only after you have trained the grid and run the analysis script. The pre registered protocol is in `PREREGISTRATION.md`.

## Citation

```bibtex
@misc{afzal2026curriculum,
  title  = {Curriculum scheduled multi objective reinforcement learning with
            physical plausibility terms for structure based ligand design},
  author = {Afzal, M. Ahmed and Zia, Tehseen},
  year   = {2026},
  note   = {Preprint, arXiv:XXXX.XXXXX}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.

---

**Repository:** `https://github.com/YOUR_USERNAME/curriculum-rl-ligand-design`
