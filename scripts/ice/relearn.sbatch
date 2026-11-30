#!/bin/bash
# Relearning attacks on the finished grid: one array task per (model, base).
#SBATCH --job-name=tu-relearn
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/relearn-%A_%a.out
source scripts/ice/job_common.sh

uv run --frozen python scripts/run_relearn.py --models "$MODEL" --bases "$BASE" --seeds 0 1 2 --skip-existing
