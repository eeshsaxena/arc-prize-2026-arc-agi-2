#!/bin/bash
# Chains the one-time box setup (kit/setup.sh: vLLM 0.27.1 venv + Qwen3.8-27B-FP8 download, ~10 min) into the self-
# destroy guard and the three rehearsal runs (run_v73.sh), so the whole v7.3 rehearsal proceeds without a laptop
# session. Target box time: setup ~10 min + runs ~55 min.
#   nohup bash /workspace/kit_v73/start_v73.sh > /workspace/logs/start_v73.log 2>&1 &
# The box MUST guard itself: self_guard.py (stdlib) uses the instance-scoped CONTAINER_ID / CONTAINER_API_KEY that Vast
# injects into the container to destroy THIS instance 80 min after creation (or when /workspace/v73/JOB_DONE appears).
# It verifies the API with a harmless GET first; if the env vars are absent or the GET fails it exits non-zero and the
# laptop-side guard is needed (tb_instance_id + tb_deadline + vast_guard_tb.sh). The account's Vast API key, the Kaggle
# token and SSH private keys are NEVER put on the box.
set -u
K=/workspace/kit_v73
W=/workspace/v73
mkdir -p /workspace/logs $W
echo "[start] $(date -u +%T) begin"

# 1. self-destroy guard FIRST (right after setup starts), with an 80-min deadline from the box's own creation time
GUARD_LOG=$W/self_guard.log
nohup /usr/bin/python3 -I $K/self_guard.py --log $GUARD_LOG --max-life-min 80 --watch-file $W/JOB_DONE \
  > $W/self_guard.stdout 2>&1 &
GUARD_PID=$!
sleep 4
head -3 $GUARD_LOG 2>/dev/null
if grep -q "SELF_GUARD_ARMED" $GUARD_LOG 2>/dev/null; then
  echo "[start] self-guard armed (pid $GUARD_PID)"
else
  echo "[start] SELF-GUARD NOT ARMED ($(grep -oE 'SELF_GUARD_[A-Z]+' $GUARD_LOG 2>/dev/null | head -1)): the laptop guard is needed"
fi

# 2. one-time setup (venv + model). setup.sh writes /workspace/venv and /workspace/models/Qwen3.8-27B-FP8.
if [ -f /workspace/venv/bin/python ] && [ -f /workspace/models/Qwen3.8-27B-FP8/config.json ]; then
  echo "[start] setup already present, skipping"
else
  echo "[start] setup $(date -u +%T)"
  bash /workspace/setup.sh > /workspace/logs/setup.log 2>&1
  tail -3 /workspace/logs/setup.log
  grep -q SETUP_DONE /workspace/logs/setup.log || { echo "[start] SETUP_FAILED $(date -u +%T)"; touch $W/JOB_DONE; exit 1; }
fi

# 3. the three runs
echo "[start] run_v73 $(date -u +%T)"
bash $K/run_v73.sh > /workspace/logs/run_v73.log 2>&1
echo "[start] run_v73 rc $? $(date -u +%T)"
tail -40 /workspace/logs/run_v73.log
touch $W/JOB_DONE   # guard destroys the box now even if run_v73.sh did not reach its own touch
echo "[start] done $(date -u +%T)"
