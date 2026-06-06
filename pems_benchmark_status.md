# PEMS04/PEMS08 Benchmark Status

## Current State

The supplementary PEMS benchmark has been deployed and started on the PRO6000 server.

- Workspace: `/home/codexagent/Desktop/SADGN/FROST_pems_benchmarks`
- Master log: `/home/codexagent/Desktop/SADGN/FROST_pems_benchmarks/logs/pems_all_master.log`
- Master PID file: `/home/codexagent/Desktop/SADGN/FROST_pems_benchmarks/logs/pems_all_master.pid`
- Planned output summary: `/home/codexagent/Desktop/SADGN/FROST_pems_benchmarks/summary/pems_benchmark_summary.csv`

## Sanity Checks Completed

The following non-official sanity runs completed successfully and wrote JSON files under `results/sanity/`:

- `DLinear` on `PEMS08`, 1 epoch
- `PDFormer` on `PEMS08`, 1 epoch
- `FROST` on `PEMS08`, 1 epoch
- `FROST` on `PEMS04`, 1 epoch

These sanity runs only validate code, data shape, GPU memory, and JSON output. They must not be reported as final results.

## Resource Finding

Running two concurrent `FROST` workers on `PEMS04` caused one process to be killed by the system during large tensor loading. The runner was revised so that:

- `PEMS04/FROST` runs as a single conservative worker.
- `PEMS08/FROST` can use both GPUs after PEMS04 finishes.
- Baseline experiments run through the separate two-GPU baseline runner after FROST finishes.

This avoids using incomplete checkpoints from interrupted runs. The formal FROST checkpoint/result directories were cleaned before the current run was restarted.

## Formal Run Protocol

- Datasets: `PEMS04`, `PEMS08`
- Models: `FROST`, `DLinear`, `LSTM`, `Transformer`, `GraphWaveNet`, `MTGNN`, `AGCRN`, `STID`, `STAEformer`, `PDFormer`
- Seeds: `42`, `123`, `2026`, `0`, `999`
- Epochs: `100`
- Patience: `15`
- Input length: `14`
- Prediction length: `7`
- PEMS input channels: `3`
- Target channel: `0`
- Metrics: `MAE`, `RMSE`, `MAPE`, `IDMAPE`

## Reporting Caveat

The server's processed PEMS datasets use a 14-to-7 protocol. These numbers should be described as controlled supplementary experiments under the same processed split, not copied into direct comparison with 12-to-12 values from original traffic forecasting papers.
