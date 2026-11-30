#!/bin/bash
# One-off setup on the ICE LOGIN node (needs internet). Run from the repository root:
#   bash scripts/ice/setup.sh            # add --skip-tests to leave out the 2-3 minute unit suite
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/ice/env.sh
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" logs

if ! command -v uv >/dev/null; then
    echo "[setup] installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
echo "[setup] $(uv --version)"

echo "[setup] installing the locked environment (Python 3.12, torch with CUDA wheels)"
uv sync --frozen
uv run --frozen python -c "import torch; print('[setup] torch', torch.__version__, 'built for CUDA', torch.version.cuda)"

echo "[setup] downloading both models into $HF_HOME"
uv run --frozen python - <<'PY'
from huggingface_hub import snapshot_download
from tunlearn.models import SPECS
for key in ("llama", "qwen35"):
    print("[setup]", key, "->", snapshot_download(SPECS[key].hf_id))
PY

if [[ "${1:-}" != "--skip-tests" ]]; then
    echo "[setup] unit tests (CPU, random tiny model)"
    HF_HUB_OFFLINE=1 uv run --frozen pytest -q
fi
echo "[setup] done. Next: bash scripts/ice/submit.sh calibrate"
