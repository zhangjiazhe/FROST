# FROST Main Model Update Report

## Update

- HFR module: changed to explicit H1 behavior by detaching the compressed dynamic adjacency output.
- SGEF module: changed to the no-spectral-projection variant by replacing the learned spectral projection with identity mapping.
- Data analysis files: moved into `data_analysis/ipvfp_profile/`.

## Preservation

Previous main-model code, checkpoints, logs, and result JSON files were archived before replacement:

`/home/codexagent/Desktop/SADGN/FROST/archive/main_model_before_h1_stopgrad_no_spectral_projection_20260605_124711`

The validated candidate run is preserved at:

`/home/codexagent/Desktop/SADGN/FROST/candidate_runs/h1_stopgrad_no_spectral_projection_20260605_124813`

## Performance

| Metric | Previous main | Updated main | Relative improvement |
| --- | ---: | ---: | ---: |
| MAE | 7346.7953±100.4774 | 7280.6524±49.5612 | 0.90% |
| RMSE | 59928.4250±323.0030 | 59580.0695±348.3820 | 0.58% |
| MAPE | 0.231947±0.002950 | 0.228381±0.001867 | 1.54% |
| IDMAPE | 0.150365±0.002056 | 0.149012±0.001014 | 0.90% |

Because the updated candidate improves all four global metrics, its checkpoints and result JSONs have replaced the main `FROST_Main` artifacts under `models/checkpoints/` and `results/`.
