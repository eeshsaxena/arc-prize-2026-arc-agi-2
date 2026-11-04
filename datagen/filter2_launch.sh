#!/bin/bash
# Second difficulty-filter pass over the out2 corpus (CPU-generated batch 2).
# Runs AFTER: (1) gen3 finished (no gen_tasks.py writing out2), and (2) the TRM
# arm is done (_TRM_DONE) so it never delays the reproduction, and (3) GPU free.
# Writes out2/scored.jsonl + out2/hard.jsonl (top 50% by base-model NLL), which
# continue_sft then trains on together with out/hard.jsonl.
set -u
cd ~/arc-prize-2026/datagen
source env.sh
export PYTHONPATH="$PYTHONPATH:$HOME/arc-prize-2026/qwen"
NEED_MIB=${NEED_MIB:-14000}
echo "[filter2] $(date) waiting for gen3 done + _TRM_DONE + GPU free"
while true; do
  if [ -f ~/arc-prize-2026/scratch-trm/_TRM_DONE ] \
     && ! pgrep -f 'gen_tasks.py.*out2' >/dev/null \
     && [ -d out2/raw ]; then
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "${FREE:-0}" -ge "$NEED_MIB" ] && break
  fi
  sleep 120
done
echo "[filter2] scoring out2 corpus $(date) ($(ls out2/raw | wc -l) shards)"
$PY difficulty_filter.py --model ../models --tasks out2/raw \
    --out out2/scored.jsonl --keep-frac 0.5 --max-seq 2048 --batch 8
echo "[filter2] FILTER2 COMPLETE $(date)"
