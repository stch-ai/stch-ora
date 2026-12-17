#!/usr/bin/env bash
# Runs on the VM (l4/run.sh starts it): sim/twin.py in ClothDojo's venv, from ClothDojo's repo root, with its GPU
# (--gpu, else RUN_GPU, else the first) sampled every 5 s into gpu.csv beside the log. Usage: run.sh <out dir> <twin.py arguments...>
set -uo pipefail
R=$(cd "$(dirname "$0")" && pwd)   # ~/piper-clothdojo, or the folder REMOTE= named
OUT=$1; shift
cd "$R/ClothDojo"
export OMNI_KIT_ACCEPT_EULA=YES PXR_WORK_THREAD_LIMIT=1 PYTHONUNBUFFERED=1
GPU=${RUN_GPU:-0}; for ((n = 1; n < $#; n++)); do if [ "${!n}" = --gpu ]; then m=$((n + 1)); GPU=${!m}; fi; done   # the run's own GPU: --gpu, or RUN_GPU from a caller that gives the run its card another way
nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 > "$OUT/gpu.csv" &
SAMPLER=$!
START=$(date +%s)
echo "== $(date -u +%T) twin.py $*"
.venv/bin/python "$R/sim/twin.py" "$@" --out "$OUT"
CODE=$?
kill "$SAMPLER" 2>/dev/null
PEAK=$(awk -F', ' '{gsub(/ MiB/,"",$3); if ($3+0>m) m=$3+0} END {print m+0}' "$OUT/gpu.csv")
echo "RUN_EXIT $CODE after $(( $(date +%s) - START )) s, peak GPU memory ${PEAK} MiB"
