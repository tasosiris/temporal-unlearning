#!/bin/bash
# Final grid: one array task per (model, base), all 11 conditions, seeds 0 1 2, tuned settings.
#SBATCH --job-name=tu-grid
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/grid-%A_%a.out
source scripts/ice/job_common.sh

test -f configs/tuned.json || echo "WARNING: configs/tuned.json is missing, NPO/SimNPO/RMU run at literature defaults"
uv run --frozen python scripts/run_grid.py --models "$MODEL" --bases "$BASE" --seeds 0 1 2 --skip-existing
