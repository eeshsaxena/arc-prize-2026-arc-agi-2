#!/bin/bash
# Launch Qwen3.8-27B FP8 on 4x L4 (TP4) from the isolated venv.
# L4 (SM89) settings: FP8 KV cache + Triton attention (FlashInfer's FP8 path needs
# SM90). On vLLM >= 0.21 the MTP drafter's attention backend is set inside
# --speculative-config; feature-detected so an unknown field/flag can't kill every run.
# NSPEC=0 disables speculative decoding.
set -u
WORK=${WORK:-/workspace}
VENV=$WORK/venv
MODEL=${MODEL:-$WORK/models/Qwen3.8-27B-FP8}
NSPEC=${NSPEC:-2}
MAXLEN=${MAXLEN:-65536}
MAXSEQS=${MAXSEQS:-32}
GPUMEM=${GPUMEM:-0.94}
PORT=${PORT:-8000}
TAG=${TAG:-spec${NSPEC}_seqs${MAXSEQS}}
export VLLM_ATTENTION_BACKEND=TRITON_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_ALLOC_CONF=expandable_segments:True

EXTRA=()
if "$VENV/bin/vllm" serve --help=all 2>/dev/null | grep -q -- "--language-model-only" \
   || "$VENV/bin/vllm" serve --help 2>/dev/null | grep -q -- "--language-model-only"; then
  EXTRA+=(--language-model-only)
fi

SPEC=()
if [ "$NSPEC" -gt 0 ]; then
  HAS_AB=$("$VENV/bin/python" -c "from vllm.config import SpeculativeConfig as S; print('attention_backend' in getattr(S, '__dataclass_fields__', {}))" 2>/dev/null)
  if [ "$HAS_AB" = "True" ]; then
    SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$NSPEC,\"attention_backend\":\"TRITON_ATTN\"}")
  else
    SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$NSPEC}")
  fi
fi

echo "[serve] NSPEC=$NSPEC MAXSEQS=$MAXSEQS MAXLEN=$MAXLEN extra=${EXTRA[*]:-none} spec=${SPEC[*]:-none}"
exec "$VENV/bin/vllm" serve "$MODEL" \
  --served-model-name qwen38 \
  --tensor-parallel-size 4 \
  --kv-cache-dtype fp8 \
  --attention-backend TRITON_ATTN \
  --max-model-len "$MAXLEN" \
  --max-num-seqs "$MAXSEQS" \
  --gpu-memory-utilization "$GPUMEM" \
  --reasoning-parser qwen3 \
  --port "$PORT" \
  "${EXTRA[@]}" "${SPEC[@]}" 2>&1 | tee "$WORK/logs/serve_$TAG.log"
