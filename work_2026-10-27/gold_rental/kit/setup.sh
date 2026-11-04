#!/bin/bash
# One-time setup on the rented 4x L4 box. Isolated venv via uv (the image's
# Debian-managed Python cannot uninstall packages like PyJWT, so a system-wide
# pip install fails). The model download runs in parallel with the vLLM install.
set -uo pipefail
WORK=${WORK:-/workspace}
VENV=$WORK/venv
mkdir -p "$WORK/models" "$WORK/bench" "$WORK/logs"
cd "$WORK"
echo "== GPUs =="; nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
pip install -q --break-system-packages uv
uv venv "$VENV" --python 3.12 --seed
uv pip install --python "$VENV/bin/python" -q hf_transfer huggingface_hub
export HF_HUB_ENABLE_HF_TRANSFER=1
MDIR="$WORK/models/Qwen3.8-27B-FP8"
( "$VENV/bin/hf" download Qwen/Qwen3.8-27B-FP8 --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
    --local-dir "$MDIR" > "$WORK/logs/download.log" 2>&1; echo "DOWNLOAD_EXIT=$?" >> "$WORK/logs/download.log" ) &
DL=$!
uv pip install --python "$VENV/bin/python" "vllm==0.27.1" aiohttp
INSTALL_RC=$?
wait $DL
tail -2 "$WORK/logs/download.log"
du -sh "$MDIR"
"$VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| gpus', torch.cuda.device_count())"
[ $INSTALL_RC -eq 0 ] && echo SETUP_DONE || echo SETUP_FAILED
