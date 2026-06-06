# FROST Data Analysis Assets

This folder contains tensor-level analysis artifacts for the processed IPVFP benchmark used by FROST.

The files here describe only the released processed tensors. Raw station names, original calendar dates,
order-level cleaning rules, and the business names of dynamic edge channels are not available from the
processed benchmark files.

## Contents

- `profile_ipvfp_data.py`: script used to profile the processed IPVFP tensors.
- `ipvfp_data_profile.md`: narrative data profile.
- `ipvfp_data_profile_stats.json`: machine-readable profile statistics.
- `ipvfp_*stats.csv` and `ipvfp_dynamic_channel_activity.csv`: tabular summaries.
- `figures/`: generated profile figures used for inspection.
