#!/bin/bash
# EXP-1 on the rented RTX PRO 6000 (TP1). Chain: wait setup -> vLLM 0.27.1 server (v5 flags, TP1, Triton attention)
# -> metrics poller -> selftest + sandbox test -> G0 smoke -> pilot gate (10 code tasks) -> Phase A (all 43 tasks,
# --hours 4) -> Phase B cap replay -> score + G1 verdict. Markers: SERVER_UP / *_FAILED / EXP1_DONE in run_exp1.log.
# The server is killed on any failure and at the end, so the laptop budget guard sees the box idle and stops it.
set -u
K=/workspace/kit; B=/workspace/bench; M=/workspace/models/Qwen3.8-27B-FP8; PY=/workspace/venv/bin/python
mkdir -p $B /workspace/logs
kill_srv () { pkill -f "[v]llm serve"; sleep 10; pkill -9 -f "[V]LLM" 2>/dev/null; pkill -f "[a]rc_code_harness.py --metrics" 2>/dev/null; }
until grep -q "SETUP_DONE" /workspace/logs/setup.log 2>/dev/null; do
  grep -q "SETUP_FAILED" /workspace/logs/setup.log 2>/dev/null && { echo SETUP_FAILED; exit 1; }; sleep 30; done
echo "[exp1] setup done $(date -u +%T)"
export VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
nohup /workspace/venv/bin/vllm serve $M --served-model-name qwen38 \
  --tensor-parallel-size 1 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --max-model-len 81920 --max-num-seqs 24 --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 --port 8000 --language-model-only \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"attention_backend":"TRITON_ATTN"}' \
  > /workspace/logs/serve_exp1.log 2>&1 &
for i in $(seq 1 180); do curl -sf localhost:8000/health >/dev/null 2>&1 && break; pgrep -f "[v]llm serve" >/dev/null || break; sleep 10; done
if ! curl -sf localhost:8000/health >/dev/null 2>&1; then echo SERVER_FAILED; grep -E "Error|error|Traceback" /workspace/logs/serve_exp1.log | tail -25; kill_srv; exit 1; fi
echo "SERVER_UP $(date -u +%T)"; grep -E "KV cache size|Maximum concurrency|attention block|Loading weights took" /workspace/logs/serve_exp1.log | tail -6
nohup $PY -I $K/arc_code_harness.py --metrics --base-url http://127.0.0.1:8000/v1 --metrics-out $B/exp1_metrics.jsonl --metrics-interval 10 > $B/metrics.log 2>&1 &
$PY -I $K/arc_code_harness.py --selftest 2>&1 | tail -2
$PY -I $K/arc_code_harness.py --sandbox-test > $B/sandbox_test.txt 2>&1; echo "sandbox-test exit $?"; tail -5 $B/sandbox_test.txt
COMMON="--base-url http://127.0.0.1:8000/v1 --model qwen38 --template $M/chat_template.jinja --challenges $K/ev2_ch.json --solutions $K/ev2_sol.json --task-list $K/meas_g2c_tasks_ordered.txt"
$PY -I $K/arc_code_harness.py --eval $COMMON --code-tasks $K/meas_g2c_tasks_routed_code.txt --pilot 3 --pilot-iters 1 --gate g0 --caps 8192 --concurrency 3 \
  --out $B/exp1_g0.jsonl --requests-log $B/exp1_g0.requests.jsonl > $B/exp1_g0.log 2>&1; rc=$?
echo "G0 exit $rc $(date -u +%T)"; tail -8 $B/exp1_g0.log
[ $rc -ne 0 ] && { echo G0_FAILED; kill_srv; exit 1; }
$PY -I $K/arc_code_harness.py --eval $COMMON --code-tasks $K/meas_g2c_tasks_routed_code.txt --pilot 10 --pilot-iters 1 --concurrency 24 \
  --out $B/exp1_pilot.jsonl --requests-log $B/exp1_requests.jsonl > $B/exp1_pilot.log 2>&1; rc=$?
echo "PILOT exit $rc $(date -u +%T)"; tail -15 $B/exp1_pilot.log
[ $rc -ne 0 ] && { echo PILOT_FAILED; kill_srv; exit 1; }
$PY -I $K/arc_code_harness.py --eval $COMMON --concurrency 24 --hours 4 --resume \
  --out $B/exp1_R.jsonl --requests-log $B/exp1_requests.jsonl > $B/exp1_R.log 2>&1; echo "PHASE_A exit $? $(date -u +%T)"
$PY -I $K/arc_code_harness.py --replay $COMMON --requests-log $B/exp1_requests.jsonl --replay-caps 8192,16384,24576 --concurrency 24 \
  --replay-out $B/exp1_replay.jsonl > $B/exp1_replay.log 2>&1; echo "PHASE_B exit $? $(date -u +%T)"
SC="--challenges $K/ev2_ch.json --solutions $K/ev2_sol.json --nvarc $K/nvarc_submission.json --votes $K/route_feats_eval2.json --baseline $K/g2c_baseline_per_output.json --code-tasks $K/meas_g2c_tasks_routed_code.txt"
$PY -I $K/exp1_score.py --results $B/exp1_R.jsonl $SC --replay $B/exp1_replay.jsonl --metrics $B/exp1_metrics.jsonl --out $B/exp1_score.json > $B/exp1_score.txt 2>&1
echo "SCORE exit $? $(date -u +%T)"; tail -40 $B/exp1_score.txt
kill_srv; echo EXP1_DONE
