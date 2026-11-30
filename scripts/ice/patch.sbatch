#!/bin/bash
# Activation patching on the finished grid: one array task per (model, base).
#SBATCH --job-name=tu-patch
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/patch-%A_%a.out
source scripts/ice/job_common.sh

uv run --frozen python scripts/patch.py --models "$MODEL" --bases "$BASE" --seeds 0 1 2 --skip-existing
