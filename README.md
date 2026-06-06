# FROST

FROST (Frozen Spectral Topology) is a lightweight spectral-trend network for inbound parcel volume forecasting on dynamic logistics operational networks.

## Main Configuration

The GitHub release fixes `C0_current(alpha=10000)` as the main model configuration.

| Item | Value |
| --- | --- |
| Variant | `C0_current` |
| Loss weight | `alpha=10000` |
| Input/output window | `seq_x=14`, `seq_y=7` |
| Hidden channels | `nhid=32` |
| Spectral dimension | `k=32` |
| Embedding dimension | `embedding_dim=32` |
| HFR | convolutional dynamic-edge compression, sample-wise min-max normalization, stop-gradient output |
| SGEF | keep eigenvector 0, use self loops, no learned spectral projection |

The configuration search also tested `alpha=5000`. Although it slightly improved MAE/IDMAPE in the final five-seed search, it increased MAPE substantially. For a balanced manuscript setting, the official main model therefore remains `C0_current(alpha=10000)`.

## Main IPVFP Result

The stored five-seed main result is:

| Metric | Mean | Std |
| --- | ---: | ---: |
| MAE | 7280.6524 | 49.5612 |
| RMSE | 59580.0695 | 348.3820 |
| MAPE | 0.228381 | 0.001867 |
| IDMAPE | 0.149012 | 0.001014 |

The aggregate JSON is available at `results/frost_aggregated_final.json`.

The five trained main checkpoints are included under `models/checkpoints/`:

```text
FROST_Main_seed42.pth
FROST_Main_seed123.pth
FROST_Main_seed2026.pth
FROST_Main_seed0.pth
FROST_Main_seed999.pth
```

## Environment

On the Pro6000 server:

```bash
source /home/codexagent/anaconda3/etc/profile.d/conda.sh
conda activate moe_pci_env
```

`ttg_env` uses a PyTorch build that does not support RTX PRO 6000 Blackwell `sm_120`, so GPU training should use `moe_pci_env`.

For a new environment, install the core dependencies:

```bash
pip install -r requirements.txt
```

## Data Layout

Expected layout:

```text
FROST/
  data/TH/
    train.npz
    val.npz
    test.npz
    dtw_weighted_TH_adj.npy
```

The processed data are loaded into CPU memory first. Training and evaluation then move the active tensors to GPU memory to reduce per-iteration I/O overhead.

## Train One Seed

```bash
python train.py \
  --data ./data/TH \
  --expid FROST_Main \
  --seed 42 \
  --embedding_dim 32 \
  --k 32 \
  --nhid 32 \
  --alpha 10000 \
  --batch_size 128 \
  --epochs 300 \
  --patience 30
```

## Evaluate One Seed

```bash
python test.py \
  --data_dir ./data/TH \
  --model_path ./models/checkpoints/FROST_Main_seed42.pth \
  --out_file ./results/frost_eval_seed42.json \
  --embedding_dim 32 \
  --k 32 \
  --nhid 32 \
  --alpha 10000
```

## Run Five Seeds on Two GPUs

```bash
python run_frost_5seeds.py
```

The runner splits work across two GPUs:

| GPU | Seeds |
| --- | --- |
| 0 | `42`, `123`, `2026` |
| 1 | `0`, `999` |

Per-seed JSON files are written to `results/frost_eval_seed*.json`; the aggregate report is written to `results/frost_aggregated_final.json`.

## Parameter Counting Note

HFR parameters are included in total parameter counts because they are stored model parameters and participate in the forward pass. The main model explicitly detaches the compressed HFR dynamic adjacency before spectral embedding, so prediction-loss gradients do not update HFR through the SGEF path. Reports include both total parameters and requires-grad parameters for transparency.

## Repository Notes

- Main configuration file: `configs/main_config.json`
- Main checkpoints: `models/checkpoints/FROST_Main_seed*.pth`
- Configuration decision record: `docs/configuration_decision.md`
- GitHub upload guidance: `GITHUB_UPLOAD_GUIDE.md`
- Runtime logs, caches, archived exploratory runs, and processed data are excluded by `.gitignore` by default. The official five main checkpoints are explicitly allowed for upload.
