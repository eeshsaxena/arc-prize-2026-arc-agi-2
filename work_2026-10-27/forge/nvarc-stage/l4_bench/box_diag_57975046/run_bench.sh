#!/bin/bash
# run_bench.sh OUT_DIR MINUTES [ONLY]  : bench_rows8.py on the rented 1x L4 (Kaggle paths mirrored), --gpus 1,
# merged arms on; deadline = now + MINUTES, capped at CAP_EPOCH (instance deadline - 15 min) when given.
OUT=$1; MIN=$2; ONLY=$3
mkdir -p $OUT
cd /workspace/rows8/kit
export UNSLOTH_DISABLE_STATISTICS=1 TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas OMP_NUM_THREADS=12 \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
DL=$(python -c "import time,os; d=time.time()+$MIN*60; c=float(os.environ.get('CAP_EPOCH','0') or 0); print(int(min(d,c) if c else d))")
echo "deadline $DL ($(date -u -d @$DL +%T) UTC), only=[$ONLY]" > $OUT/bench.log
ARGS="--deadline $DL --out $OUT --challenges /kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json --plan plan.json --model-dir /kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1 --merged 1 --gpus 1 --marker /tmp/rows8_worker"
[ -n "$ONLY" ] && ARGS="$ARGS --only $ONLY"
nohup setsid python bench_rows8.py $ARGS >> $OUT/bench.log 2>&1 < /dev/null &
echo "started pid $! deadline $DL"
