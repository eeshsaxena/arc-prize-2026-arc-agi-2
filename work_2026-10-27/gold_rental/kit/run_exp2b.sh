#!/bin/bash
# EXP-2b: Mode A + --a-compact, replaying EXP-2's completions up to each task's first divergence (EXP2B_PREREG.md).
# Waits for EXP-2 to finish (its script kills the server), then restarts the same E1 server.
set -u
K=/workspace/kit2; B=/workspace/bench2b; M=/workspace/models/Qwen3.8-27B-FP8; PY=/workspace/venv/bin/python
mkdir -p $B /workspace/logs
until grep -q EXP2_DONE /workspace/logs/run_exp2.log; do sleep 30; done
echo "EXP2 finished, starting EXP-2b $(date -u +%T)"
kill_srv () { pkill -f "[v]llm serve"; sleep 10; pkill -9 -f "[V]LLM" 2>/dev/null; pkill -f "[a]rc_code_harness.py --metrics" 2>/dev/null; }
kill_srv
export VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
nohup /workspace/venv/bin/vllm serve $M --served-model-name qwen38 \
  --tensor-parallel-size 1 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --max-model-len 81920 --max-num-seqs 24 --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 --port 8000 --language-model-only \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"attention_backend":"TRITON_ATTN"}' \
  --enable-prefix-caching --no-async-scheduling --enable-prompt-tokens-details --mamba-cache-mode align \
  > /workspace/logs/serve_exp2b.log 2>&1 &
ok=0
for i in $(seq 1 180); do curl -sf localhost:8000/health >/dev/null 2>&1 && { ok=1; break; }; pgrep -f "[v]llm serve" >/dev/null || break; sleep 10; done
if [ $ok != 1 ]; then echo SERVER_FAILED; grep -E "Error|Traceback" /workspace/logs/serve_exp2b.log | tail -20; kill_srv; echo EXP2B_DONE; exit 1; fi
echo "SERVER_UP $(date -u +%T)"
[ -f $B/exp2b_requests.jsonl ] || cp /workspace/bench2/exp2_requests.jsonl $B/exp2b_requests.jsonl
nohup $PY -I $K/arc_code_harness.py --metrics --base-url http://127.0.0.1:8000/v1 --metrics-out $B/exp2b_metrics.jsonl --metrics-interval 10 > $B/metrics.log 2>&1 &
COMMON="--base-url http://127.0.0.1:8000/v1 --model qwen38 --template $M/chat_template.jinja --challenges $K/ev2_ch.json --solutions $K/ev2_sol.json --task-list $K/meas_g2c_tasks_ordered.txt"
$PY -I $K/arc_code_harness.py --eval --mode A --a-compact $COMMON --concurrency 20 --hours 2.5 --resume \
  --out $B/exp2b_A.jsonl --requests-log $B/exp2b_requests.jsonl > $B/exp2b_A.log 2>&1; echo "PHASE_A exit $? $(date -u +%T)"
$PY -I $K/exp2_cacheaware.py --results $B/exp2b_A.jsonl --requests $B/exp2b_requests.jsonl --metrics $B/exp2b_metrics.jsonl \
  --out-dir $B > $B/exp2b_verdict.txt 2>&1
echo "SCORE exit $? $(date -u +%T)"; cat $B/exp2b_verdict.txt
kill_srv; echo EXP2B_DONE
