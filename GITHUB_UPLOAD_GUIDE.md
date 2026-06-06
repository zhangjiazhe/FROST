# GitHub Upload Guide

This folder is prepared so `C0_current(alpha=10000)` is the only official main-model configuration.

## Recommended Commit Contents

Commit the source code, configuration, documentation, scripts, and compact JSON result summaries:

```bash
git add README.md GITHUB_UPLOAD_GUIDE.md requirements.txt .gitignore
git add configs docs models scripts utils
git add train.py test.py run_frost_5seeds.py run_experiments.slurm
git add results/*.json results/*.md results/*.txt
```

The official five main checkpoints are intended to be committed:

```bash
git add models/checkpoints/FROST_Main_seed*.pth
git add models/checkpoints/README.md
```

## Ignored by Default

The `.gitignore` excludes generated or bulky artifacts:

- `__pycache__/`, `*.pyc`
- `logs/`
- `candidate_runs/`
- `archive/`
- `data/`
- local virtual environments and editor files

The five `models/checkpoints/FROST_Main_seed*.pth` files are explicitly allowed by `.gitignore` so readers can evaluate the released model without retraining first.

The processed dataset is ignored by default because redistribution rights may depend on the source dataset license. If you are allowed to release the processed dataset, remove `data/` from `.gitignore` before committing.

## Main Configuration Check

Before upload, the expected main settings are:

```text
variant = C0_current
alpha = 10000
seq_x = 14
seq_y = 7
embedding_dim = 32
nhid = 32
k = 32
```

The canonical machine-readable record is `configs/main_config.json`.
