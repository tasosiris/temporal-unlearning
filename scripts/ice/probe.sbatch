#!/bin/bash
# Probes and the results tables (CPU only). Needs the finished grid; relearning and patching are optional inputs.
#SBATCH --job-name=tu-probe
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/probe-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root with scripts/ice/submit.sh}"
source scripts/ice/env.sh
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

# The array tasks of the grid each wrote runs/summary.csv; rebuild it once from all finished runs.
uv run --frozen python -c "
from tunlearn import pipeline
rows = pipeline.collect_summaries('runs')
pipeline.write_summary_csv(rows, 'runs/summary.csv')
print('runs/summary.csv:', len(rows), 'runs')"
uv run --frozen python scripts/probe.py --skip-existing
uv run --frozen python scripts/analyze.py
