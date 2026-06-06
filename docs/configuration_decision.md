# Main Configuration Decision

Date: 2026-06-05

The official GitHub release uses `C0_current(alpha=10000)` as the main FROST configuration.

## Fixed Main Configuration

| Field | Value |
| --- | --- |
| Variant | `C0_current` |
| `alpha` | `10000` |
| `seq_x`, `seq_y` | `14`, `7` |
| `embedding_dim` | `32` |
| `nhid` | `32` |
| `k` | `32` |
| HFR | convolutional reduction, sample-wise min-max normalization, stop-gradient output |
| SGEF | keep eigenvector 0, add self loops, no spectral projection |
| Static support activation | `relu(adj)` |

## Why Not `alpha=5000`

The isolated configuration search found that `alpha=5000` ranked first if the ranking key is strictly MAE first and IDMAPE second. However, the same candidate showed a clear MAPE regression. Since the manuscript reports MAE, RMSE, MAPE, and IDMAPE together, the main model should not improve one metric family by visibly weakening another.

Final five-seed comparison:

| Variant | MAE | RMSE | MAPE | IDMAPE |
| --- | ---: | ---: | ---: | ---: |
| `C0_current(alpha=10000)` | 7293.6600 +/- 57.8109 | 59634.3273 +/- 357.6718 | 0.229316 +/- 0.002669 | 0.149278 +/- 0.001183 |
| `C6_alpha5000` | 7266.0817 +/- 81.2159 | 59550.5961 +/- 353.4438 | 0.238867 +/- 0.005387 | 0.148713 +/- 0.001662 |

Interpretation:

- `alpha=5000` improves MAE by about 0.38% and IDMAPE by about 0.38%.
- `alpha=5000` worsens MAPE by about 4.17%.
- `alpha=10000` is therefore the balanced and manuscript-consistent main configuration.

## Stored Main Result

The release keeps the previously validated five-seed main result under `results/frost_aggregated_final.json`:

| Metric | Mean | Std |
| --- | ---: | ---: |
| MAE | 7280.6524 | 49.5612 |
| RMSE | 59580.0695 | 348.3820 |
| MAPE | 0.228381 | 0.001867 |
| IDMAPE | 0.149012 | 0.001014 |

The final configuration-search rerun is kept as an experimental decision record rather than replacing the stored main artifacts, because CUDA kernels introduce small run-to-run variation.
