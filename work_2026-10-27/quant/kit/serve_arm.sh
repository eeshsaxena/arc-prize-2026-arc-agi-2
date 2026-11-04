#!/bin/bash
# EXP-Q: start one vLLM 0.27.1 arm on the 4x L4 rental, wait for /health, print the load facts.
#   bash serve_arm.sh <ARM> [bench|fid]
# ARM: A0  = BF16 reference (Qwen/Qwen3.8-27B @1d4bf0f), fid mode only (fidelity reference)
#      A   = official FP8 (Qwen/Qwen3.8-27B-FP8 @017b9c7), v7 flags (only --max-num-seqs 32 differs)
#      A2  = A + VLLM_TEST_FORCE_FP8_MARLIN=1 (Marlin W8A16 instead of the untuned Triton block-FP8 GEMM)
#      A3  = A after tune_fp8_l4.py configs are copied into the venv (same command as A; check the log line)
#      B   = RedHatAI/Qwen3.8-27B-INT4 (W4A16 g128 + calibrated FP8 KV scales), official tokenizer
#      B2  = B + VLLM_MARLIN_INPUT_DTYPE=fp8 (Marlin W4A8-FP8, SM89 only)
#      B3  = B with MTP k=3 (RedHat's recommended setting)
#      C   = cyankiwi/Qwen3.8-27B-AWQ-INT4 (W4A16 asym g32; Kaggle mirror jamalsaeedi/qwen3-8-27b-awq-int4)
#      D   = sokada4/Qwen3.8-27B-GPTQ-Int4 (GPTQ g128; Kaggle mirror kibuna/qwen38-27b-gptq-int4), official tokenizer
# mode bench (default) = production-like server; fid = eager, no MTP, small token budget for fidelity.py
set -u
ARM=$1; MODE=${2:-bench}
WORK=${WORK:-/workspace}; M=$WORK/models; VENV=$WORK/venv
FP8=$M/fp8
export VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
NSPEC=2; TOK=(); MODEL=$FP8
case $ARM in
  A0) MODEL=$M/bf16; TOK=(--tokenizer "$FP8") ;;
  A|A3) ;;
  A2) export VLLM_TEST_FORCE_FP8_MARLIN=1 ;;
  B) MODEL=$M/redhat_int4; TOK=(--tokenizer "$FP8") ;;
  B2) MODEL=$M/redhat_int4; TOK=(--tokenizer "$FP8"); export VLLM_MARLIN_INPUT_DTYPE=fp8 ;;
  B3) MODEL=$M/redhat_int4; TOK=(--tokenizer "$FP8"); NSPEC=3 ;;
  C) MODEL=$M/cyankiwi_awq ;;  # tokenizer files are byte-identical to the official FP8 repo
  D) MODEL=$M/sokada4_gptq; TOK=(--tokenizer "$FP8") ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
pkill -f "[v]llm serve" 2>/dev/null; sleep 5; pkill -9 -f "[V]LLM" 2>/dev/null; sleep 3
COMMON=(--served-model-name qwen38 --tensor-parallel-size 4 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN
        --language-model-only --port 8000 "${TOK[@]}")
if [ "$MODE" = fid ]; then
  ARGS=(--max-model-len 49152 --max-num-seqs 4 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.88 --enforce-eager)
else
  SPEC="{\"method\":\"mtp\",\"num_speculative_tokens\":$NSPEC,\"attention_backend\":\"TRITON_ATTN\"}"
  ARGS=(--max-model-len 81920 --max-num-seqs 32 --gpu-memory-utilization 0.94 --reasoning-parser qwen3
        --speculative-config "$SPEC")
fi
LOG=$WORK/logs/serve_${ARM}_${MODE}.log
echo "[serve] $ARM $MODE model=$MODEL tok=${TOK[*]:-model} env: FORCE_FP8_MARLIN=${VLLM_TEST_FORCE_FP8_MARLIN:-} MARLIN_INPUT=${VLLM_MARLIN_INPUT_DTYPE:-}"
nohup "$VENV/bin/vllm" serve "$MODEL" "${COMMON[@]}" "${ARGS[@]}" > "$LOG" 2>&1 &
T0=$(date +%s)
until curl -sf localhost:8000/health >/dev/null 2>&1; do
  sleep 5
  if ! pgrep -f "[v]llm serve" >/dev/null; then echo "[serve] DIED, tail:"; tail -30 "$LOG"; exit 1; fi
  if [ $(( $(date +%s) - T0 )) -gt 1500 ]; then echo "[serve] TIMEOUT"; tail -30 "$LOG"; exit 1; fi
done
echo "[serve] up after $(( $(date +%s) - T0 )) s"
grep -h -E "Using .* for |Model loading took|Available KV cache memory|GPU KV cache size|Maximum concurrency|Selected .*Kernel|Using configuration from|Using default W8A8|scaling factor|Loading drafter|drafter|Marlin" "$LOG" | sed 's/^.*\] //' | sort | uniq -c | head -40
