# PEMS04/PEMS08 Supplementary Benchmark Plan

## Purpose

This supplementary experiment adds external public traffic benchmarks to test whether FROST's behavior is limited to the IPVFP logistics benchmark. The PEMS results should be reported as a generalization supplement, while IPVFP remains the main task dataset of the paper.

## Dataset Scope

The server already contains processed PEMS datasets:

| Dataset | Processed path | Nodes | Input length | Prediction length | Input channels | Train/Val/Test windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PEMS04 | `/home/codexagent/Desktop/SADGN/data/processed/PEMS04` | 307 | 14 | 7 | 3 | 11880 / 1698 / 3394 |
| PEMS08 | `/home/codexagent/Desktop/SADGN/data/processed/PEMS08` | 170 | 14 | 7 | 3 | 12485 / 1784 / 3567 |

Important reporting caveat: this is the project's processed 14-to-7 split, not the common 12-to-12 PEMS setting used in many traffic forecasting papers. Therefore these results should be compared only within this controlled experimental setup, not directly against numbers copied from original baseline papers.

## Models

The benchmark will include:

- FROST
- DLinear
- LSTM
- Transformer
- Graph WaveNet
- MTGNN
- AGCRN
- STID
- STAEformer
- PDFormer

The graph neural baselines are run through the official-code adapters already used in the IPVFP baseline experiment, with dataset-specific node count, input dimension, input length, and output length.

## Training Protocol

- Seeds: 42, 123, 2026, 0, 999
- GPUs: split across the two PRO6000 cards
- Epochs: 100
- Early stopping patience: 15
- Loss: MAE + 10000 * MAPE, matching the current FROST/IPVFP experimental metric emphasis
- Target: channel 0
- Input: all 3 processed PEMS channels
- Metrics: MAE, RMSE, MAPE, IDMAPE
- Result format: one JSON per dataset/model/seed plus aggregate CSV/JSON

## Implementation Notes

The PEMS dynamic graph is stored as a continuous time sequence with shape `[T, N, N, 3]`, unlike IPVFP's already-windowed `[samples, 14, N, N, C]` tensor. The FROST runner therefore extracts the corresponding 14-step dynamic adjacency window per mini-batch without materializing the full `[samples, 14, N, N, 3]` tensor on disk.

The PEMS benchmark outputs are isolated under:

`/home/codexagent/Desktop/SADGN/FROST_pems_benchmarks`

This avoids mixing supplementary PEMS outputs with the completed IPVFP baseline, ablation, and hyperparameter results.

## Completion Criteria

The supplementary experimental block can be considered complete when:

- PEMS04 and PEMS08 have valid 5-seed FROST results.
- PEMS04 and PEMS08 have valid 5-seed baseline results for the listed models, or any failure is documented with a concrete error and a defensible exclusion reason.
- `summary/pems_benchmark_summary.csv` and `summary/pems_benchmark_summary.json` are generated.
- The manuscript clearly states that PEMS04/08 are additional public-data generalization experiments under the processed 14-to-7 protocol.

After this, the remaining work should be writing, table integration, figure formatting, and reviewer-response assembly rather than adding more experiments.
