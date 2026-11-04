#!/bin/bash
# Read-only Kaggle search: datasets + models for engine/weight terms. Usage: search_assets.sh outdir
OUT=$1; mkdir -p $OUT
for t in "flash-next" "flashnext" "flash next" "qwen3.8 flash" "qwen38" "qwen3-8" "merlin" "exl3" "exllamav3" "exllama" "tabbyapi" "tabby" "gguf qwen3.8" "iq3_xxs" "gsq-rco" "llama.cpp" "llama-cpp" "vllm 0.32" "vllm-0-32" "vllm 0.31" "vllm-0-31" "vllm 0.30" "vllm wheels" "wheelhouse" "sglang" "dflash" "dspark" "flashinfer" "cpython" "qwen4_exp" "swift1.5" "thinkingcap" "w4a16" "engram" "ple"; do
  f=$(echo "$t" | tr ' ./' '___')
  kaggle datasets list -s "$t" --sort-by updated --page-size 200 --format json > $OUT/ds_$f.json 2>/dev/null
  kaggle models list -s "$t" --sort-by createTime --page-size 200 --format json > $OUT/md_$f.json 2>/dev/null
done
echo done
