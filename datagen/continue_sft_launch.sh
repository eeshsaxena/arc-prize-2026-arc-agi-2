#!/bin/bash
# Continued-SFT on hard.jsonl — the "reach" GPU job. STAGED, not auto-run:
# per the "reproduction first" plan it must NOT front-run the TRM arm / the
# reproduction submission. It starts only when ALL of:
#   1. out/hard.jsonl exists (filter finished), and
#   2. out/_SFT_GO sentinel exists (explicit greenlight after reproduction), and
#   3. the GPU has >=14000MiB free.
# Greenlight it with:  touch ~/arc-prize-2026/datagen/out/_SFT_GO
set -u
cd ~/arc-prize-2026/datagen
source env.sh
export PYTHONPATH="$PYTHONPATH:$HOME/arc-prize-2026/qwen"
NEED_MIB=${NEED_MIB:-14000}
echo "[sft_launch] $(date) waiting for hard.jsonl + _SFT_GO + GPU free"
while true; do
  if [ -f out/hard.jsonl ] && [ -f out/_SFT_GO ]; then
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "${FREE:-0}" -ge "$NEED_MIB" ] && break
  fi
  sleep 120
done
echo "[sft_launch] starting continued-SFT $(date) (GPU ${FREE}MiB free)"
# train on BOTH filtered corpora (out + out2); continue_sft skips any missing file
$PY continue_sft.py --model ../models \
    --hard out/hard.jsonl,out2/hard.jsonl --raw out/raw,out2/raw \
    --out out/sft_hard_lora --epochs 1 --lora-r 256 --max-seq 3072 \
    --grad-ckpt --batch 4 --accum 4
echo "[sft_launch] CONTINUED-SFT COMPLETE $(date)"
