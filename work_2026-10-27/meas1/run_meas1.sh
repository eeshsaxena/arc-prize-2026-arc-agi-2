#!/bin/bash
# MEAS-1 (ENDGAME_ADDENDUM_R2 3.6) on the rental: holdout traces at the v5 cap (61,440, answer 6,144), then a 45,056 replay.
set -u
D=/workspace/meas1; M=/workspace/models/Qwen3.8-27B-FP8; PY=/workspace/venv/bin/python
mkdir -p /workspace/logs
kill_srv () { pkill -f "[v]llm serve"; sleep 10; pkill -9 -f "[V]LLM" 2>/dev/null; pkill -f "[a]rc_code_harness.py --metrics" 2>/dev/null; }
kill_srv
export VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
nohup /workspace/venv/bin/vllm serve $M --served-model-name qwen38 \
  --tensor-parallel-size 1 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --max-model-len 81920 --max-num-seqs 24 --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 --port 8000 --language-model-only \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"attention_backend":"TRITON_ATTN"}' \
  > /workspace/logs/serve_meas1.log 2>&1 &
ok=0
for i in $(seq 1 180); do curl -sf localhost:8000/health >/dev/null 2>&1 && { ok=1; break; }; pgrep -f "[v]llm serve" >/dev/null || break; sleep 10; done
[ $ok = 1 ] || { echo SERVER_FAILED; tail -20 /workspace/logs/serve_meas1.log; kill_srv; echo MEAS1_DONE; exit 1; }
echo "SERVER_UP $(date -u +%T)"
nohup $PY -I /workspace/kit2/arc_code_harness.py --metrics --base-url http://127.0.0.1:8000/v1 --metrics-out $D/metrics.jsonl --metrics-interval 10 > $D/metrics.log 2>&1 &
cd $D
$PY -I $D/g2c.py run --model-dir $M --tasks $D/arc-agi_evaluation2_challenges.json --solutions $D/arc-agi_evaluation2_solutions.json \
  --targets $D/holdout56.json --traces $D/holdout_traces.jsonl --max-outputs 56 --think-cap 61440 --answer-cap 6144 \
  --concurrency 24 --admit-minutes 150 > $D/run.log 2>&1; echo "RUN exit $? $(date -u +%T)"
$PY -I $D/g2c.py replay --model-dir $M --tasks $D/arc-agi_evaluation2_challenges.json --solutions $D/arc-agi_evaluation2_solutions.json \
  --traces $D/holdout_traces.jsonl --out $D/holdout_replay.jsonl --caps 32768,45056 --answer-cap 6144 --concurrency 24 \
  > $D/replay.log 2>&1; echo "REPLAY exit $? $(date -u +%T)"
kill_srv; echo MEAS1_DONE
