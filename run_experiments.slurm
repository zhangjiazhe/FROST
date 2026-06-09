#!/bin/bash
#SBATCH --job-name=FROST_IPVFP
#SBATCH --output=logs/frost_main_%j.out
#SBATCH --error=logs/frost_main_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00

set -euo pipefail

if [[ -n "${CONDA_SH:-}" ]]; then
  source "$CONDA_SH"
  conda activate "${FROST_CONDA_ENV:-frost}"
fi

cd "$SLURM_SUBMIT_DIR"
python run_frost_5seeds.py
