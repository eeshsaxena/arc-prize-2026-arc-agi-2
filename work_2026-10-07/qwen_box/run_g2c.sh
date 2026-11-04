#!/bin/bash
# G2c chain on the rental: MTP k=3 server (fallback k=2), 60K-cap run with traces, truncation replays.
set -u
K=/workspace/kit; PY=/workspace/venv/bin/python
start_srv () {  # NSPEC
  NSPEC=$1 MAXLEN=81920 MAXSEQS=24 TAG=g2c$1 bash $K/serve.sh > /workspace/logs/serve_g2c$1.out 2>&1 &
  SPID=$!
  for i in $(seq 1 200); do
    curl -sf localhost:8000/health >/dev/null 2>&1 && return 0
    kill -0 $SPID 2>/dev/null || return 1
    sleep 5
  done
  return 1
}
stop_srv () { pkill -f "[v]llm serve"; sleep 15; pkill -9 -f "[V]LLM"; pkill -9 -f "[v]llm serve"; sleep 5; }
if start_srv 3; then echo "[g2c] server MTP k=3 up"; else echo "[g2c] k=3 failed, trying k=2"; stop_srv; start_srv 2 || { echo G2C_FAILED; exit 0; }; echo "[g2c] server MTP k=2 up"; fi
( while true; do echo "$(date +%s) $(curl -s localhost:8000/metrics | grep -E '^vllm:(generation_tokens_total|spec_decode_num_accepted_tokens_total|spec_decode_num_draft_tokens_total)' | awk '{print $NF}' | tr '\n' ' ')" >> /workspace/bench/g2c_gen.txt; sleep 60; done ) &
MPID=$!
$PY $K/g2c.py run --max-outputs 48 --think-cap 61440 --admit-minutes 75
$PY $K/g2c.py replay
kill $MPID 2>/dev/null
stop_srv
echo G2C_ALL_DONE
