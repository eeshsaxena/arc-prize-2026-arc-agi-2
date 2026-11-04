#!/bin/bash
# Phase-1 speed gate, unattended and compact (~65 min, ~$1.25 on Vast 4x L4).
#   A) MTP k=2 : short-context (C=24, 16K) + long-context decode (C=24, ~32K context)
#   B) no spec : same two runs (fallback if MTP crashes, and the MTP speedup ratio)
#   C) the faster long-context config at C=32 (concurrency headroom)
# Long-context runs pad each prompt to ~32K tokens and cap answers at 8K, so the
# measured window is pure decode deep into a trace, which is where tok/s drops.
# Results -> /workspace/bench/results.jsonl ; prints PHASE1_DONE at the end.
set -u
K=/workspace/kit
PY=/workspace/venv/bin/python
OUT=/workspace/bench/results.jsonl
TASKS=$K/arc-agi_evaluation2_challenges.json
mkdir -p /workspace/bench /workspace/logs

stop_server () {
  pkill -f "vllm serve" 2>/dev/null
  for i in $(seq 1 60); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')
    [ "${USED:-0}" -lt 2000 ] && break
    sleep 5
  done
  pkill -9 -f "VLLM" 2>/dev/null
  pkill -9 -f "vllm serve" 2>/dev/null
  [ -n "${SPID:-}" ] && kill $SPID 2>/dev/null
  sleep 5
}

start_server () {  # NSPEC MAXSEQS TAG
  # Liveness is tracked by serve.sh's own PID: it runs feature-detection python before
  # exec'ing vllm, so a pgrep for "vllm serve" can miss it and start the next server early.
  NSPEC=$1 MAXSEQS=$2 TAG=$3 bash $K/serve.sh > /workspace/logs/serve_$3.out 2>&1 &
  SPID=$!
  for i in $(seq 1 200); do
    curl -sf localhost:8000/health >/dev/null 2>&1 && { echo "[phase1] server $3 up after $((i*5))s"; return 0; }
    kill -0 $SPID 2>/dev/null || break
    sleep 5
  done
  echo "{\"tag\":\"$3\",\"error\":\"server_failed\"}" >> $OUT
  tail -60 /workspace/logs/serve_$3.out > /workspace/logs/fail_$3.txt
  stop_server
  return 1
}

bench () {  # CONC MAXTOK WARMUP WINDOW TAG PAD
  $PY $K/bench.py --tasks $TASKS --concurrency $1 --max-tokens $2 --warmup $3 --window $4 --tag $5 --pad-tokens ${6:-0} --out $OUT
}

echo "== phase1 start $(date -u)"
if start_server 2 32 mtp2; then
  bench 24 16384 150 420 mtp2_c24_short 0
  bench 24 8192 240 420 mtp2_c24_ctx32k 32000
  stop_server
fi
if start_server 0 32 nospec; then
  bench 24 16384 150 420 nospec_c24_short 0
  bench 24 8192 240 420 nospec_c24_ctx32k 32000
  stop_server
fi

BEST=$($PY - <<'PYEOF'
import json
best, tag = -1, ""
for l in open("/workspace/bench/results.jsonl"):
    r = json.loads(l)
    if "ctx32k" in r.get("tag", "") and (r.get("gen_tok_per_s") or 0) > best and not r.get("errors"):
        best, tag = r["gen_tok_per_s"], r["tag"]
print(tag)
PYEOF
)
case "$BEST" in mtp2*) BS=2 ;; *) BS=0 ;; esac
echo "== best long-context config: '$BEST' -> C=32 run with NSPEC=$BS"
if start_server $BS 32 best32; then
  bench 32 8192 240 420 best_spec${BS}_c32_ctx32k 32000
  stop_server
fi
echo "== phase1 end $(date -u)"
echo PHASE1_DONE
