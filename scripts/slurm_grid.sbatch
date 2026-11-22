#!/bin/bash
# UNTESTED TEMPLATE. It has never been submitted to a cluster: check partition, account, module names and the
# CUDA version before use. uv.lock resolves torch with CUDA 13 wheels on Linux; the node's driver must support it.
#
# One GPU, one (model, base) per array task so each task loads a single model:
#   sbatch scripts/slurm_grid.sbatch
#
#SBATCH --job-name=tunlearn
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%A_%a.out
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME

set -euo pipefail

MODELS=(llama llama qwen35 qwen35)
BASES=(raw taught raw taught)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
BASE=${BASES[$SLURM_ARRAY_TASK_ID]}

cd "${SLURM_SUBMIT_DIR}"          # submit from the repository root
# module load cuda                # site-specific

# Compute nodes often have no internet: download both models on the login node first
# (uv run python -c "from tunlearn.models import SPECS, load_model; [load_model(SPECS[k], 'cpu') for k in ('llama', 'qwen35')]")
# and keep the offline flag. HF_HOME must point at the same cache on both nodes.
export HF_HUB_OFFLINE=1
# export HF_HOME=/path/to/shared/hf_cache

uv sync --frozen
# Array tasks write disjoint directories; summary.csv is rewritten by each task, so rebuild it once at the end with
#   uv run python scripts/run_grid.py --skip-existing
uv run python scripts/run_grid.py --models "${MODEL}" --bases "${BASE}" --seeds 0 1 2 --skip-existing
