# Sourced at the top of every batch job: environment, offline model cache, and a GPU check that fails fast.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root with scripts/ice/submit.sh}"
source scripts/ice/env.sh
export HF_HUB_OFFLINE=1          # compute nodes may have no internet; setup.sh downloaded the models
export PYTHONUNBUFFERED=1

MODELS=(llama llama qwen35 qwen35)
BASES=(raw taught raw taught)
TASK=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${MODELS[$TASK]}
BASE=${BASES[$TASK]}

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv run --frozen python - <<'PY'
import torch
from tunlearn.models import pick_device
print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}, device {pick_device()}")
if pick_device() != "cuda":
    raise SystemExit("no CUDA device visible to torch: see 'CUDA wheel mismatch' in docs/RUN_ON_ICE.md")
print(torch.cuda.get_device_name(0))
PY
