#!/bin/bash
# Auto-launch TRM TTFT on the V100 once it is genuinely idle.
# Polite: waits for >=14000 MiB free so it never preempts a running job.
set -u
ROOT=~/arc-prize-2026
ARM=$ROOT/arm.log
LOG=$ROOT/ttft_v100.log
cd "$ROOT/TRM" || { echo "no TRM dir" >>"$ARM"; exit 1; }

echo "[arm] $(date) waiting for V100 >=14000 MiB free" >>"$ARM"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  [ -z "$FREE" ] && FREE=0
  if [ "$FREE" -ge 14000 ]; then
    echo "[arm] $(date) GPU idle (${FREE} MiB free) -> launching TRM" >>"$ARM"
    break
  fi
  sleep 120
done

DISABLE_COMPILE=1 ../.venv/bin/python -u run_eval_arc.py \
  arch=trm data_paths="[../data-trm/arc2eval-aug-128]" \
  arch.L_layers=2 arch.H_cycles=4 arch.L_cycles=4 arch.halt_max_steps=10 \
  +load_checkpoint=../data-nvarc/trm-031/step_220708 \
  +checkpoint_path=../scratch-trm/ttft_v100 \
  epochs=2000 eval_interval=500 min_eval_interval=0 \
  global_batch_size=32 ema=True lr_warmup_steps=200 lr=0.0001 >>"$LOG" 2>&1
echo "[arm] $(date) TRM run exited (code $?)" >>"$ARM"
