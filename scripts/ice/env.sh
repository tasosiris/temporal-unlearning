# Site settings for PACE-ICE, sourced by every script in this directory. EDIT THIS FILE ONCE.
# None of the values below could be checked from the laptop: confirm them on the login node with
#   sinfo -o "%P %G %l"        (partitions, GPU types, time limits)
#   sacctmgr show assoc user=$USER format=account,partition,qos    (your account, if one is required)

export ICE_PARTITION="${ICE_PARTITION:-ice-gpu}"   # GPU partition name
export ICE_CPU_PARTITION="${ICE_CPU_PARTITION:-$ICE_PARTITION}"   # for the CPU-only probe job; a CPU partition if there is one
export ICE_GRES="${ICE_GRES:-gpu:1}"               # e.g. gpu:1, gpu:A40:1, gpu:H100:1
export ICE_ACCOUNT="${ICE_ACCOUNT:-}"              # leave empty if sbatch does not ask for one
export ICE_QOS="${ICE_QOS:-}"                      # leave empty unless your course gives one

# Home directories are small: keep the model cache, the uv cache and the virtual environment on scratch.
export ICE_SCRATCH="${ICE_SCRATCH:-$HOME/scratch}"
export HF_HOME="${HF_HOME:-$ICE_SCRATCH/hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ICE_SCRATCH/uv_cache}"
export PATH="$HOME/.local/bin:$PATH"               # where the uv installer puts uv

# Uncomment if the node needs a module for the NVIDIA libraries (the torch wheels bundle CUDA themselves):
# module load cuda
