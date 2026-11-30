# Site settings for PACE-ICE, sourced by every script in this directory. EDIT THIS FILE ONCE.
# Values checked on the login node on 2026-11-30 with
#   sinfo -o "%P %G %l"        (partitions, GPU types, time limits)
#   sinfo -p ice-gpu -N -o "%N %G %f"    (node features)

export ICE_PARTITION="${ICE_PARTITION:-ice-gpu}"   # GPU partition name
export ICE_CPU_PARTITION="${ICE_CPU_PARTITION:-ice-cpu}"   # for the CPU-only probe job
export ICE_GRES="${ICE_GRES:-gpu:1}"               # e.g. gpu:1, gpu:a40:1, gpu:h100:1
# ice-gpu also holds AMD GPUs and older NVIDIA nodes; "cuda13" selects the nodes whose driver runs the locked torch wheels.
export ICE_CONSTRAINT="${ICE_CONSTRAINT-cuda13}"   # node feature; set empty for no constraint
export ICE_ACCOUNT="${ICE_ACCOUNT:-}"              # leave empty if sbatch does not ask for one
export ICE_QOS="${ICE_QOS:-}"                      # leave empty unless your course gives one

# Home directories are small: keep the model cache, the uv cache and the virtual environment on scratch.
export ICE_SCRATCH="${ICE_SCRATCH:-$HOME/scratch}"
export HF_HOME="${HF_HOME:-$ICE_SCRATCH/hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ICE_SCRATCH/uv_cache}"
export PATH="$HOME/.local/bin:$PATH"               # where the uv installer puts uv

# Uncomment if the node needs a module for the NVIDIA libraries (the torch wheels bundle CUDA themselves):
# module load cuda
