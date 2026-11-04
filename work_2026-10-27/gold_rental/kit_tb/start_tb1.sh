#!/bin/bash
# Chains the one-time box setup (kit/setup.sh: vLLM 0.27.1 venv + Qwen3.8-27B-FP8 download) into the G-TB1 run, so the
# whole gate proceeds without a laptop session. run_tb1.sh kills the server at the end, so the box goes idle and the
# laptop guard (vast_guard_tb.sh) stops it.
#   nohup bash /workspace/kit_tb/start_tb1.sh > /workspace/logs/start_tb1.log 2>&1 &
mkdir -p /workspace/logs
echo "[start] setup $(date -u +%T)"
bash /workspace/setup.sh > /workspace/logs/setup.log 2>&1
tail -3 /workspace/logs/setup.log
grep -q SETUP_DONE /workspace/logs/setup.log || { echo "[start] SETUP_FAILED $(date -u +%T)"; exit 1; }
echo "[start] run_tb1 $(date -u +%T)"
bash /workspace/kit_tb/run_tb1.sh > /workspace/logs/run_tb1.log 2>&1
echo "[start] done $(date -u +%T)"
tail -40 /workspace/logs/run_tb1.log
