#!/bin/bash
# Model-based difficulty filter — GPU step. Do NOT start until the V100 is free
# (Qwen eval run finished / TRM arm not running): it loads the full bf16 model.
# Gates on GPU free memory so it won't collide with another GPU job.
set -u
cd ~/arc-prize-2026/datagen
source env.sh
export PYTHONPATH="$PYTHONPATH:$HOME/arc-prize-2026/qwen"
NEED_MIB=${NEED_MIB:-14000}
echo "[filter_launch] $(date) waiting for >=${NEED_MIB}MiB free on GPU0"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "${FREE:-0}" -ge "$NEED_MIB" ] && break
  sleep 120
done
echo "[filter_launch] GPU free (${FREE}MiB) — scoring $(date)"
$PY difficulty_filter.py --model ../models --tasks out/raw \
    --out out/scored.jsonl --keep-frac 0.5 --max-seq 2048 --batch 4 --batch 8
echo "[filter_launch] FILTER COMPLETE $(date)"
