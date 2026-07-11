#!/bin/bash
#SBATCH --job-name=FReSCo_IPVFP
#SBATCH --output=logs/fresco_main_%j.out
#SBATCH --error=logs/fresco_main_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00

set -euo pipefail

if [[ -n "${CONDA_SH:-}" ]]; then
  source "$CONDA_SH"
  conda activate "${FRESCO_CONDA_ENV:-fresco}"
fi

cd "$SLURM_SUBMIT_DIR"
python run_fresco_5seeds.py
