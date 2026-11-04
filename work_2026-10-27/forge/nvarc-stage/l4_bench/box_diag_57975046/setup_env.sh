#!/bin/bash
# Replicates version 7's Kaggle NVARC environment (from its commit log banner: Unsloth 2025.9.7, Transformers 4.55.4,
# Torch 2.8.0+cu128, Triton 3.4.0, Xformers 0.0.32.post2, FA2 = True) plus the sorokin/pip-install-unsloth-flash-patch
# qwen3.py patch. Log: /workspace/setup.log
set -x
cd /workspace
P=/opt/conda/bin/python
$P -m pip uninstall -y torchaudio
$P -m pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
cat > /workspace/constraints.txt <<'C'
torch==2.8.0
torchvision==0.23.0
triton==3.4.0
C
$P -m pip install --no-cache-dir -c /workspace/constraints.txt unsloth==2025.9.7 unsloth_zoo==2025.9.9 \
  transformers==4.55.4 peft==0.16.0 accelerate==1.9.0 trl==0.22.2 datasets==3.6.0 xformers==0.0.32.post2 \
  bitsandbytes==0.48.2 huggingface_hub==0.36.0 numpy==2.2.6 cut_cross_entropy==25.1.1 matplotlib==3.10.6 \
  scikit-learn==1.7.2 sentencepiece hf_transfer
$P -m pip install --no-cache-dir --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
$P -m pip list 2>/dev/null | grep -iE "^(torch|torchvision|triton|xformers|transformers|unsloth|unsloth.zoo|peft|accelerate|trl|datasets|bitsandbytes|flash.attn|numpy|huggingface.hub|tokenizers|safetensors|cut.cross.entropy) " 
echo SETUP_PIP_DONE
