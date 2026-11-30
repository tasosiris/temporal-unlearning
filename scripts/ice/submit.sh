#!/bin/bash
# Submit one of the batch jobs with the site settings of env.sh. Run from the repository root:
#   bash scripts/ice/submit.sh calibrate|sweep|grid|relearn|patch|probe [extra sbatch options]
# Every job skips finished work, so a job that hit its time limit is simply submitted again.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/ice/env.sh
job="${1:?usage: submit.sh calibrate|sweep|grid|relearn|patch|probe [sbatch options]}"
shift
script="scripts/ice/${job}.sbatch"
[[ -f "$script" ]] || { echo "no such job: $job"; exit 1; }
mkdir -p logs
if [[ "$job" == "probe" ]]; then                               # CPU only
    options=(--partition "$ICE_CPU_PARTITION")
else
    options=(--partition "$ICE_PARTITION" --gres "$ICE_GRES")
    [[ -n "$ICE_CONSTRAINT" ]] && options+=(--constraint "$ICE_CONSTRAINT")
fi
[[ -n "$ICE_ACCOUNT" ]] && options+=(--account "$ICE_ACCOUNT")
[[ -n "$ICE_QOS" ]] && options+=(--qos "$ICE_QOS")
set -x
sbatch "${options[@]}" "$@" "$script"
