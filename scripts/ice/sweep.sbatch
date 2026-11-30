#!/bin/bash
# Hyperparameter sweep on the taught base: array task 0 = llama, 1 = qwen35.
#SBATCH --job-name=tu-sweep
#SBATCH --array=0-1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sweep-%A_%a.out
source scripts/ice/job_common.sh

SWEEP_MODELS=(llama qwen35)
uv run --frozen python scripts/sweep.py --models "${SWEEP_MODELS[$TASK]}" --skip-existing --no-select
# Selection is not done here: two array tasks must not write configs/tuned.json at once. Afterwards, on the login node:
#   uv run --frozen python scripts/sweep.py --select-only
