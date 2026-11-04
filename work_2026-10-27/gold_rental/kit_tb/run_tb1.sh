#!/bin/bash
# G-TB1 on the rented RTX PRO 6000 (TP1): in-stream forced commit (TB) vs version 7's two-stage commit, arms A / B / D / C
# (tb1_bench.py), then the pre-registered gate (tb1_score.py). Runs from /workspace/kit_tb (a copy of
# work_2026-10-27/gold_rental/kit_tb after make_kit.py). Uses the existing setup: /workspace/venv (vLLM 0.27.1) and
# /workspace/models/Qwen3.8-27B-FP8. Markers in the log: KIT_OK / KIT_BAD, TB1_BENCH_DONE, VERDICT, TB1_DONE.
# The server is killed on any failure and at the end, so the laptop budget guard sees the box idle and stops it.
#   nohup bash /workspace/kit_tb/run_tb1.sh > /workspace/logs/run_tb1.log 2>&1 &
set -u
K=/workspace/kit_tb; B=/workspace/bench_tb1; M=/workspace/models/Qwen3.8-27B-FP8; PY=/workspace/venv/bin/python
mkdir -p $B /workspace/logs
kill_srv () { pkill -f "[v]llm serve"; sleep 10; pkill -9 -f "[V]LLM" 2>/dev/null; pkill -9 -f "[v]llm serve" 2>/dev/null; }
echo "[tb1] start $(date -u +%T)"
cd $K && sha256sum -c --quiet MANIFEST.sha256 && echo KIT_OK || { echo KIT_BAD; exit 1; }
[ -x $PY ] && [ -f $M/config.json ] || { echo "SETUP_MISSING (venv or model)"; exit 1; }
$PY -c "import vllm; assert vllm.__version__ == '0.27.1', vllm.__version__; print('vllm', vllm.__version__)" || { echo VLLM_BAD; exit 1; }
kill_srv
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
$PY -I $K/tb1_bench.py --out-dir $B --model-dir $M --vllm /workspace/venv/bin/vllm > $B/tb1_bench.log 2>&1
echo "BENCH exit $? $(date -u +%T)"; grep -E "\[tb1 " $B/tb1_bench.log | tail -30
kill_srv
# belt and braces: the holder must be v0.27.1's again whatever happened inside tb1_bench.py
$PY -I -c "import sys; sys.path.insert(0, '$K'); import importlib.util, os; from bench_tb import restore_tb_patch; \
sp = os.path.dirname(os.path.dirname(importlib.util.find_spec('vllm').origin)); print('holder stock:', restore_tb_patch(sp))"
$PY -I $K/tb1_score.py $B > $B/tb1_verdict.txt 2>&1; echo "SCORE exit $? $(date -u +%T)"; cat $B/tb1_verdict.txt
echo TB1_DONE
