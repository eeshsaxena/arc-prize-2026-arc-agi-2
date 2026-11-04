#!/bin/bash
# Chains G2 onto the phase-1 speed test so the rented box never idles between them.
# Waits for PHASE1_DONE, applies the G1 gate (best long-context tok/s >= 180, no errors),
# then serves the fastest config and runs g2.py on the NVARC-failed eval2 outputs.
# Prints CHAIN_NOGO or CHAIN_DONE at the end; the local watcher stops the instance on either.
set -u
K=/workspace/kit
PY=/workspace/venv/bin/python
G1_MIN=${G1_MIN:-180}
ADMIT_MIN=${ADMIT_MIN:-150}

until grep -q PHASE1_DONE /workspace/logs/phase1.log 2>/dev/null; do
  pgrep -f "[r]un_phase1" >/dev/null || { echo "phase1 died without PHASE1_DONE"; echo CHAIN_NOGO; exit 0; }
  sleep 30
done

read -r BEST R NSPEC CONC < <($PY - <<'PYEOF'
import json
best = None
for l in open("/workspace/bench/results.jsonl"):
    r = json.loads(l)
    if "ctx32k" in r.get("tag", "") and not r.get("errors") and r.get("gen_tok_per_s"):
        if best is None or r["gen_tok_per_s"] > best["gen_tok_per_s"]:
            best = r
if best is None:
    print("none 0 0 0")
else:
    t = best["tag"]
    nspec = 2 if (t.startswith("mtp2") or t.startswith("best_spec2")) else 0
    print(t, best["gen_tok_per_s"], nspec, best["concurrency"])
PYEOF
)
echo "== G1: best long-context config '$BEST' at $R tok/s (NSPEC=$NSPEC, C=$CONC)"
if [ "$BEST" = "none" ] || ! $PY -c "import sys; sys.exit(0 if float('$R') >= $G1_MIN else 1)"; then
  echo "G1 below $G1_MIN tok/s: NO-GO, not running G2"
  echo CHAIN_NOGO
  exit 0
fi

NSPEC=$NSPEC MAXSEQS=$CONC TAG=g2 bash $K/serve.sh > /workspace/logs/serve_g2.out 2>&1 &
SPID=$!
UP=0
for i in $(seq 1 200); do
  curl -sf localhost:8000/health >/dev/null 2>&1 && { UP=1; echo "[chain] g2 server up after $((i*5))s"; break; }
  kill -0 $SPID 2>/dev/null || break
  sleep 5
done
if [ $UP -eq 1 ]; then
  $PY $K/g2.py --tasks $K/arc-agi_evaluation2_challenges.json --solutions $K/arc-agi_evaluation2_solutions.json \
    --targets $K/g2_targets.json --concurrency $CONC --think-cap 45056 --answer-cap 6144 \
    --admit-minutes $ADMIT_MIN --out /workspace/bench/g2.jsonl --metrics-out /workspace/bench/g2_metrics.jsonl
else
  echo "g2 server failed to start"; tail -40 /workspace/logs/serve_g2.out
fi
pkill -f "[v]llm serve"; sleep 10; pkill -9 -f "[V]LLM"
echo CHAIN_DONE
