#!/bin/bash
# EXP-2: Mode A (multi-turn python REPL + submit_transform) on the EXP-1 task set, prefix caching on (E1).
set -u
K=/workspace/kit; B=/workspace/bench2; M=/workspace/models/Qwen3.8-27B-FP8; PY=/workspace/venv/bin/python
mkdir -p $B /workspace/logs
kill_srv () { pkill -f "[v]llm serve"; sleep 10; pkill -9 -f "[V]LLM" 2>/dev/null; pkill -f "[a]rc_code_harness.py --metrics" 2>/dev/null; }
export VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
start () {  # extra flags
  nohup /workspace/venv/bin/vllm serve $M --served-model-name qwen38 \
    --tensor-parallel-size 1 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
    --max-model-len 81920 --max-num-seqs 24 --gpu-memory-utilization 0.92 \
    --reasoning-parser qwen3 --port 8000 --language-model-only \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2,"attention_backend":"TRITON_ATTN"}' \
    --enable-prefix-caching --no-async-scheduling --enable-prompt-tokens-details "$@" > /workspace/logs/serve_exp2.log 2>&1 &
  for i in $(seq 1 180); do curl -sf localhost:8000/health >/dev/null 2>&1 && return 0; pgrep -f "[v]llm serve" >/dev/null || return 1; sleep 10; done; return 1; }
if start --mamba-cache-mode align; then echo "SERVER_UP (mamba align) $(date -u +%T)"
else echo "align flag failed:"; grep -E "Error|error" /workspace/logs/serve_exp2.log | tail -5; kill_srv
  if start; then echo "SERVER_UP (default mamba mode) $(date -u +%T)"; else echo SERVER_FAILED; grep -E "Error|error|Traceback" /workspace/logs/serve_exp2.log | tail -25; kill_srv; exit 1; fi; fi
grep -iE "mamba cache mode|prefix caching|KV cache size|Maximum concurrency" /workspace/logs/serve_exp2.log | tail -6
nohup $PY -I $K/arc_code_harness.py --metrics --base-url http://127.0.0.1:8000/v1 --metrics-out $B/exp2_metrics.jsonl --metrics-interval 10 > $B/metrics.log 2>&1 &
COMMON="--base-url http://127.0.0.1:8000/v1 --model qwen38 --template $M/chat_template.jinja --challenges $K/ev2_ch.json --solutions $K/ev2_sol.json --task-list $K/meas_g2c_tasks_ordered.txt"
$PY -I $K/arc_code_harness.py --eval --mode A $COMMON --concurrency 20 --hours 3.5 --resume \
  --out $B/exp2_A.jsonl --requests-log $B/exp2_requests.jsonl > $B/exp2_A.log 2>&1; echo "PHASE_A exit $? $(date -u +%T)"
SC="--challenges $K/ev2_ch.json --solutions $K/ev2_sol.json --nvarc $K/nvarc_submission.json --votes $K/route_feats_eval2.json --baseline $K/g2c_baseline_per_output.json --code-tasks $K/meas_g2c_tasks_routed_code.txt"
$PY -I $K/exp1_score.py --results $B/exp2_A.jsonl $SC --metrics $B/exp2_metrics.jsonl --out $B/exp2_score.json > $B/exp2_score.txt 2>&1
echo "SCORE exit $? $(date -u +%T)"; tail -30 $B/exp2_score.txt
kill_srv; echo EXP2_DONE
