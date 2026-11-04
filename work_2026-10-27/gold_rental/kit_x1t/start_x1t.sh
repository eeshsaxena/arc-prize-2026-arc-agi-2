#!/bin/bash
# X1-T box entry point (X1T_PREREG.md): kit check -> self-destroy guard -> one-time setup -> run_x1t.sh -> JOB_DONE.
#   DESIGN=a  nohup bash /workspace/kit_x1t/start_x1t.sh > /workspace/logs/start_x1t.log 2>&1 &   (T 1.0 only)
#   DESIGN=ab nohup bash /workspace/kit_x1t/start_x1t.sh > /workspace/logs/start_x1t.log 2>&1 &   (+ same-box T 0.6)
# The guard (x1t_self_guard.py, stdlib) destroys THIS instance through the instance-scoped CONTAINER_API_KEY that Vast
# puts into the container, at the first of:
#   - the hard deadline = start_date + setup estimate + run estimate + 15 min (A: 20 + 85 + 15 = 120 min;
#     AB: 20 + 150 + 15 = 185 min);
#   - 10 min after JOB_DONE (the copy window);
#   - at once when the laptop touches /workspace/x1t/RELEASE (pull_x1t.sh does, after a verified copy).
# It checks the API with a harmless GET first. No armed guard -> no setup and no run (REQUIRE_SELF_GUARD=1), and the
# laptop must destroy the box. The account's Vast API key, the Kaggle token and SSH private keys are NEVER put on the box.
set -u
K=/workspace/kit_x1t; W=/workspace/x1t
DESIGN=${DESIGN:-a}; SETUP_EST_MIN=${SETUP_EST_MIN:-20}; REQUIRE_SELF_GUARD=${REQUIRE_SELF_GUARD:-1}
case $DESIGN in a) RUN_EST_MIN=${RUN_EST_MIN:-85};; ab) RUN_EST_MIN=${RUN_EST_MIN:-150};; *) echo "DESIGN must be a or ab"; exit 1;; esac
LIFE_MIN=$(( SETUP_EST_MIN + RUN_EST_MIN + 15 ))
mkdir -p /workspace/logs $W
echo "[start] $(date -u +%T) design $DESIGN, box life $LIFE_MIN min (setup $SETUP_EST_MIN + run $RUN_EST_MIN + 15)"
echo $DESIGN > $W/DESIGN

# 1. the box runs exactly the files of MANIFEST.sha256
( cd $K && sha256sum -c --quiet MANIFEST.sha256 ) && echo KIT_OK || { echo "KIT_BAD: destroy the box from the laptop"; exit 1; }
# markers left by an earlier attempt (a restored /workspace/x1t) must neither fake SELF_GUARD_ARMED nor end the box at once
rm -f $W/JOB_DONE $W/RELEASE $W/DEADLINE
[ -f $W/self_guard.log ] && mv $W/self_guard.log $W/self_guard.prev_$(date +%s).log

# 2. self-destroy guard, before anything that bills for long
PY3=$(command -v python3 || echo /usr/bin/python3); SETSID=$(command -v setsid || true)
nohup $SETSID $PY3 -I $K/x1t_self_guard.py --log $W/self_guard.log --life-min $LIFE_MIN --watch-file $W/JOB_DONE \
  --grace-min 10 --release-file $W/RELEASE --deadline-out $W/DEADLINE ${LAPTOP_DEADLINE:+--deadline $LAPTOP_DEADLINE} \
  > $W/self_guard.stdout 2>&1 &
for i in $(seq 1 12); do grep -q "SELF_GUARD_" $W/self_guard.log 2>/dev/null && break; sleep 5; done
grep -E "SELF_GUARD_" $W/self_guard.log 2>/dev/null | head -2
if grep -q "SELF_GUARD_ARMED" $W/self_guard.log 2>/dev/null; then
  echo "[start] self-guard armed, hard deadline $(date -u -d @$(tr -dc 0-9 < $W/DEADLINE) +%T) UTC"
elif [ "$REQUIRE_SELF_GUARD" = 1 ]; then
  echo "[start] SELF_GUARD_NOT_ARMED: nothing runs; destroy the box from the laptop"; exit 1
else
  # run_x1t.sh paces itself by DEADLINE: the laptop's deadline if given, else the guard's no-start_date rule
  LD=${LAPTOP_DEADLINE:-$(( $(date +%s) + (LIFE_MIN - 10) * 60 ))}; echo ${LD%.*} > $W/DEADLINE
  echo "[start] SELF_GUARD_NOT_ARMED, REQUIRE_SELF_GUARD=0: the laptop guard must hold the box until $(date -u -d @${LD%.*} +%T) UTC"
fi

# 3. one-time setup: kit_x1t/setup.sh = gold_rental/kit/setup.sh (vLLM 0.27.1 venv + Qwen3.8-27B-FP8 at the pinned
#    revision 017b9c7a, the baseline's)
if [ -x /workspace/venv/bin/python ] && grep -q "DOWNLOAD_EXIT=0" /workspace/logs/download.log 2>/dev/null; then
  echo "[start] setup already present, skipping"
else
  echo "[start] setup $(date -u +%T)"
  bash $K/setup.sh > /workspace/logs/setup.log 2>&1
  tail -3 /workspace/logs/setup.log
  if ! grep -q SETUP_DONE /workspace/logs/setup.log || ! grep -q "DOWNLOAD_EXIT=0" /workspace/logs/download.log; then
    echo "[start] SETUP_FAILED $(date -u +%T)"; cp /workspace/logs/setup.log /workspace/logs/download.log $W/ 2>/dev/null
    touch $W/JOB_DONE; exit 1
  fi
fi
cp /workspace/logs/setup.log /workspace/logs/download.log $W/ 2>/dev/null

# 4. the run
echo "[start] run_x1t $(date -u +%T)"
DESIGN=$DESIGN bash $K/run_x1t.sh > /workspace/logs/run_x1t.log 2>&1
echo "[start] run_x1t rc $? $(date -u +%T)"
cp /workspace/logs/run_x1t.log $W/
tail -30 /workspace/logs/run_x1t.log
touch $W/JOB_DONE   # the guard destroys the box 10 min from now, or at once on RELEASE
echo "[start] done $(date -u +%T)"
