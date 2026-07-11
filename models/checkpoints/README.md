# Main Checkpoints

These checkpoints correspond to the official `C0_current(alpha=10000)` FReSCo main configuration.

| File | Seed |
| --- | ---: |
| `FReSCo_Main_seed42.pth` | 42 |
| `FReSCo_Main_seed123.pth` | 123 |
| `FReSCo_Main_seed2026.pth` | 2026 |
| `FReSCo_Main_seed0.pth` | 0 |
| `FReSCo_Main_seed999.pth` | 999 |

Use `test.py` to evaluate a checkpoint:

```bash
python test.py \
  --data_dir ./data/TH \
  --model_path ./models/checkpoints/FReSCo_Main_seed42.pth \
  --out_file ./results/fresco_eval_seed42.json \
  --embedding_dim 32 \
  --k 32 \
  --nhid 32 \
  --alpha 10000
```

The checkpoints do not include the processed dataset. Place the processed files under `data/TH/` before evaluation.
