#!/bin/bash
# X1-T on ONE rented RTX PRO 6000 96 GB at TP1 (X1T_PREREG.md). Chain: kit check -> vLLM 0.27.1 server with the 15/48
# G2c baseline's flags -> metrics poller -> g2c_x1t.py -> x1t_score.py -> server off. Markers in this log: KIT_OK /
# KIT_BAD, SERVER_UP (MTP k), SERVER_FAILED, NO_TIME, RUN exit, SCORE exit, X1T_RUN_DONE.
# Baseline server (work_2026-10-07/qwen_box/run_g2c.sh + serve.sh, vLLM 0.27.1, 10-07): FP8 KV cache, TRITON_ATTN (also
# the drafter's), max-model-len 81,920, 24 sequences, reasoning parser qwen3, --language-model-only, MTP k=3 (run_g2c.sh
# tries k=3 first and k=2 as the fallback; the baseline's g2c_gen.txt shows exactly 3.000 draft tokens per step, so it
# ran k=3), VLLM_USE_FLASHINFER_SAMPLER=0, no prefix-caching or async flags (vLLM's defaults). Two differences, both
# speed only: TP 4 -> 1 (one GPU) and gpu-memory-utilization 0.94 -> 0.92 (the value EXP-1, MEAS-1 and G-TB1 ran on
# this box type). They change the KV pool and tok/s, never a request's token distribution.
#   DESIGN=a|ab bash /workspace/kit_x1t/run_x1t.sh > /workspace/logs/run_x1t.log 2>&1      (start_x1t.sh does this)
# DESIGN=a : T 1.0 only, 48 requests. DESIGN=ab: T 1.0, then the same-box T 0.6 control in the same queue, 96 requests.
set -u
K=/workspace/kit_x1t; W=/workspace/x1t; M=/workspace/models/Qwen3.8-27B-FP8; PY=/workspace/venv/bin/python
DESIGN=${DESIGN:-a}; NSPEC=${NSPEC:-3}; GPUMEM=${GPUMEM:-0.92}; SEED_BASE=${SEED_BASE:-20261028}
T_ARM=${T_ARM:-1.0}; T_CTL=${T_CTL:-0.6}
STOP_BEFORE_MIN=${STOP_BEFORE_MIN:-12}   # the runner stops this long before the hard deadline: score + copy window
LAST_ADMIT_MIN=${LAST_ADMIT_MIN:-30}     # and admits no new request in the 30 min before that stop
mkdir -p $W /workspace/logs
DEADLINE=$(tr -dc 0-9 < $W/DEADLINE 2>/dev/null); DEADLINE=${DEADLINE:-$(( $(date +%s) + 100 * 60 ))}
RUN_END=$(( DEADLINE - STOP_BEFORE_MIN * 60 )); ADMIT_UNTIL=$(( RUN_END - LAST_ADMIT_MIN * 60 ))
kill_srv () { pkill -f "[v]llm serve" 2>/dev/null; sleep 10; pkill -9 -f "[V]LLM" 2>/dev/null; pkill -9 -f "[v]llm serve" 2>/dev/null; sleep 2; }

echo "[x1t] start $(date -u +%T), design $DESIGN, hard deadline $(date -u -d @$DEADLINE +%T), runner stop $(date -u -d @$RUN_END +%T), last admit $(date -u -d @$ADMIT_UNTIL +%T)"
cd $K && sha256sum -c --quiet MANIFEST.sha256 && echo KIT_OK || { echo KIT_BAD; exit 1; }
[ -x $PY ] && [ -f $M/config.json ] || { echo "SETUP_MISSING (venv or model)"; exit 1; }
$PY -c "import vllm; assert vllm.__version__ == '0.27.1', vllm.__version__" || { echo VLLM_BAD; exit 1; }
{ nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  $PY -c "import vllm, torch, transformers; print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__)"
  echo "design $DESIGN | T arm $T_ARM | control $( [ $DESIGN = ab ] && echo $T_CTL || echo none ) | seed base $SEED_BASE | NSPEC $NSPEC | GPUMEM $GPUMEM"
} > $W/env.txt 2>&1; cat $W/env.txt

export VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
start_srv () {  # $1 = MTP k
  nohup /workspace/venv/bin/vllm serve $M --served-model-name qwen38 \
    --tensor-parallel-size 1 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
    --max-model-len 81920 --max-num-seqs 24 --gpu-memory-utilization $GPUMEM \
    --reasoning-parser qwen3 --port 8000 --language-model-only \
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$1,\"attention_backend\":\"TRITON_ATTN\"}" \
    > $W/vllm_server_k$1.log 2>&1 &
  for i in $(seq 1 120); do curl -sf localhost:8000/health >/dev/null 2>&1 && return 0; pgrep -f "[v]llm serve" >/dev/null || return 1; sleep 10; done
  return 1; }
K_USED=$NSPEC
if ! start_srv $NSPEC; then
  echo "MTP k=$NSPEC failed:"; grep -E "Error|Traceback" $W/vllm_server_k$NSPEC.log | tail -5; kill_srv
  K_USED=2; start_srv 2 || { echo SERVER_FAILED; grep -E "Error|error|Traceback" $W/vllm_server_k2.log | tail -25; kill_srv; exit 1; }
fi
echo "SERVER_UP MTP k=$K_USED $(date -u +%T)"; echo "mtp_k $K_USED" >> $W/env.txt
grep -E "KV cache size|Maximum concurrency|Loading weights took" $W/vllm_server_k$K_USED.log | tail -4

( while true; do
    echo "$(date +%s) $(curl -s localhost:8000/metrics | grep -E '^vllm:(generation_tokens_total|prompt_tokens_total|spec_decode_num_accepted_tokens_total|spec_decode_num_draft_tokens_total|num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total)' | awk '{sub(/\{.*\}/, "", $1); print $1 "=" $NF}' | tr '\n' ' ')" >> $W/x1t_metrics.txt
    sleep 60; done ) &
MPID=$!

LEFT=$(( RUN_END - $(date +%s) ))
if [ $LEFT -lt 900 ]; then echo "NO_TIME: $LEFT s before the runner stop"; kill $MPID 2>/dev/null; kill_srv; exit 1; fi
ARGS="--model-dir $M --temperature $T_ARM --traces $W/x1t_T100.jsonl --seed-base $SEED_BASE --admit-minutes 100000 --admit-until $ADMIT_UNTIL"
[ "$DESIGN" = ab ] && ARGS="$ARGS --control-temperature $T_CTL --control-traces $W/x1t_T060.jsonl"
echo "[x1t] runner: g2c_x1t.py run $ARGS (timeout $LEFT s)"
cd $W && timeout --signal=TERM --kill-after=30 $LEFT $PY -I $K/g2c_x1t.py run $ARGS > $W/run.log 2>&1
echo "RUN exit $? $(date -u +%T)"
grep -E "PROMPT_CHECK|PROMPT_MISMATCH|SEED_ON|SEED_OFF|\] arm |raised|G2C_X1T_RUN_DONE" $W/run.log | tail -12

SC="--traces $W/x1t_T100.jsonl --design $DESIGN --baseline $K/g2c_baseline_per_output.json --partial --json $W/x1t_verdict.json"
[ "$DESIGN" = ab ] && SC="$SC --control $W/x1t_T060.jsonl"
$PY -I $K/x1t_score.py $SC > $W/x1t_verdict.txt 2>&1
echo "SCORE exit $? $(date -u +%T)"; cat $W/x1t_verdict.txt
kill $MPID 2>/dev/null
kill_srv
echo "X1T_RUN_DONE $(date -u +%T)"
