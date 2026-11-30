#!/bin/bash
# Timing run: `original` and `npo` once per model, then projected hours for every stage on this GPU.
#SBATCH --job-name=tu-calib
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/calibrate-%j.out
source scripts/ice/job_common.sh

uv run --frozen python scripts/run_grid.py --models llama qwen35 --bases raw --conditions original npo \
    --seeds 0 --out-root runs_calib --skip-existing \
    || echo "[calibrate] at least one run FAILED (see above); the projection below uses the runs that finished"
uv run --frozen python scripts/estimate_time.py --out-root runs_calib --reference
