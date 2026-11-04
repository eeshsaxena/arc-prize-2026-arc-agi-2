#!/bin/bash
# v7.3 real-engine rehearsal on ONE rented GPU (RTX PRO 6000, TP1): three qwen_phase.py runs back to back, each in its
# own directory under /workspace/v73, with its own server log, records and submission. Runs from /workspace/kit_v73 (a
# copy of work_2026-10-27/gold_rental/kit_v73 after make_kit_v73.py). Uses the existing setup: /workspace/venv
# (vLLM 0.27.1) and /workspace/models/Qwen3.8-27B-FP8.
#   R1 "v73":   qwen_phase.py with the v7.3 commit-mode args (commit_extra_v73.txt, built from a fresh ROUTE_ORDER=r1
#               INLINE_COMMIT=1 build), --route-order r1 --inline-commit, holder path, --max-outputs 24, smoke caps,
#               ~18 min of wall clock after the server comes up (rehearse_qp.py --anchor-min 18).
#   R2 "fault": the same, but a side step kills the vLLM EngineCore process (NOT the API server) a short time after the
#               first forced TB record, to exercise the engine-death watchdog on a real engine (restart as plain v7,
#               requeue the in-flight keys, run completes, submission written).
#   R3 "v7":    the same inputs with DEFAULT flags (commit_extra_v7.txt: no inline commit, route v7), ~12 min, the
#               reference.
# TP1 is the ONLY server change (rehearse_qp.py swaps --tensor-parallel-size 4 for 1 in qwen_phase.start_server's own
# argv); every other v7.3 server flag is the notebook's. Each run's server is killed at its end (the box then goes idle
# and the guard can stop it); when every run is done the watch file /workspace/v73/JOB_DONE is created, so self_guard.py
# destroys the instance. Markers in this log: KIT_OK/KIT_BAD, R1_DONE, R2_DONE, R3_DONE, RUN_V73_DONE.
#   nohup bash /workspace/kit_v73/run_v73.sh > /workspace/logs/run_v73.log 2>&1 &
set -u
K=/workspace/kit_v73
W=/workspace/v73
M=/workspace/models/Qwen3.8-27B-FP8
PY=/workspace/venv/bin/python
# Anchor minutes per run. With the notebook's commit margins (--sweep-margin 480 --admit-margin 300) admission closes at
# Q - 13 min and qwen_phase allows its one restart only until admit_until - RESTART_S (360 s) = Q - 19 min, so: R3 needs
# Q >= 14 to admit anything (18 = R1's, same caps ~6K, comparable), and R2 needs the kill (first forced record ~+8..10
# min at Q 34, caps ~18K) well before Q - 19 = +15 min. The old R3 12 admitted nothing and R2 18 could never restart.
R1_MIN=${R1_MIN:-18}
R2_MIN=${R2_MIN:-34}
R3_MIN=${R3_MIN:-18}
FAULT_AFTER_FORCED_S=${FAULT_AFTER_FORCED_S:-20}   # seconds after the 1st forced TB record to kill the EngineCore
FAULT_MAX_WAIT_S=${FAULT_MAX_WAIT_S:-480}          # if no forced record appears, kill this long after the server is up
START_TIMEOUT=${START_TIMEOUT:-900}
mkdir -p $W /workspace/logs
kill_srv () { pkill -f "[v]llm serve" 2>/dev/null; sleep 8; pkill -9 -f "[V]LLM" 2>/dev/null; pkill -9 -f "[v]llm serve" 2>/dev/null; sleep 2; }

echo "[v73] start $(date -u +%T)"
cd $K && sha256sum -c --quiet MANIFEST.sha256 && echo KIT_OK || { echo KIT_BAD; exit 1; }
[ -x $PY ] && [ -f $M/config.json ] || { echo "SETUP_MISSING (venv or model)"; exit 1; }
$PY -c "import vllm; assert vllm.__version__ == '0.27.1', vllm.__version__; print('vllm', vllm.__version__)" || { echo VLLM_BAD; exit 1; }

# qwen_phase checks the venv holder's sha before it installs the patch, so the venv file must be v0.27.1's at each run's
# start. rehearse_qp.py --holder restores it (prints HOLDER before/after; exit 0 = stock).
restore_holder () { $PY -I $K/rehearse_qp.py --holder --qp $K/qwen_phase.py; }

# one run: $1 dir, $2 anchor minutes, $3 extra-file (commit_extra_*.txt). Server log, records, submission per dir.
one_run () {
  local RD=$1 ANCHOR=$2 XF=$3
  mkdir -p $RD
  cp $K/nvarc_submission.json $RD/submission.json
  $PY -I $K/make_dumps.py --route-feats $K/route_feats_eval2.json --nvarc $K/nvarc_submission.json \
      --tasks $K/ev2_ch.json --out $RD/dumps || { echo "DUMPS_FAIL $RD"; return 1; }
  restore_holder
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  local XARGS; XARGS=$(cat $K/$XF)
  echo "[v73] $RD extra: $XARGS"
  # --end-time only bounds the start-up wait (10 h); rehearse_qp --anchor-min re-anchors the deadline once the server is up.
  # Per-run qwen_phase stdout -> $RD/qwen.log (the readout's notebook log; a plain-text log is read as lines), also tailed here.
  ( cd $RD && $PY -I $K/rehearse_qp.py --rehearsal-dir $RD --anchor-min $ANCHOR --start-timeout $START_TIMEOUT \
      --qp $K/qwen_phase.py -- \
      --end-time $(python3 -c "import time;print(time.time()+36000)") \
      --submission $RD/submission.json --tasks $K/ev2_ch.json --dumps $RD/dumps --model-dir $M \
      --records $RD/qwen_records.jsonl --server-log $RD/vllm_server.log --min-start 0 $XARGS ) > $RD/qwen.log 2>&1
  local rc=$?
  echo "[v73] $RD rehearse rc $rc $(date -u +%T); qwen.log tail:"
  tail -25 $RD/qwen.log
  kill_srv
  restore_holder   # belt and braces: the holder must be stock again before the next run
  return 0
}

# R2 side step: wait for the first forced TB record (a tb_check event in rehearsal_events.jsonl), then after
# FAULT_AFTER_FORCED_S s kill the vLLM EngineCore process (the one whose log prefix is "(EngineCore pid=N)"), NOT the
# API server. Falls back to FAULT_MAX_WAIT_S after the anchor if no forced record appears. One kill only.
fault_step () {
  local RD=$1  # own line: under set -u, `local RD=$1 EVF=$RD/...` expands $RD before assigning it (R2 died so, 10-28)
  local EVF=$RD/rehearsal_events.jsonl SL=$RD/vllm_server.log FL=$RD/fault_events.jsonl
  local t_anchor="" t_forced="" deadline="" t0=$(date +%s)
  echo "{\"ev\":\"fault_watch_start\",\"t\":$t0}" >> $FL
  while true; do
    sleep 3
    # stop if the run is over
    if [ -f $EVF ] && grep -q '"ev": "end"' $EVF 2>/dev/null; then
      echo "{\"ev\":\"fault_skip\",\"why\":\"run ended before kill\",\"t\":$(date +%s)}" >> $FL; return 3; fi
    [ -z "$t_anchor" ] && grep -q '"ev": "anchor"' $EVF 2>/dev/null && t_anchor=$(date +%s)
    if [ -z "$t_forced" ] && grep -q '"ev": "tb_check"' $EVF 2>/dev/null; then
      t_forced=$(date +%s); deadline=$((t_forced + FAULT_AFTER_FORCED_S))
      echo "{\"ev\":\"fault_first_forced\",\"t\":$t_forced,\"kill_at\":$deadline}" >> $FL; fi
    if [ -z "$deadline" ] && [ -n "$t_anchor" ] && [ $(( $(date +%s) - t_anchor )) -ge $FAULT_MAX_WAIT_S ]; then
      deadline=$(date +%s)
      echo "{\"ev\":\"fault_no_forced_fallback\",\"t\":$deadline}" >> $FL; fi
    [ -n "$deadline" ] && [ $(date +%s) -ge $deadline ] && break
  done
  # the EngineCore pid(s) from the server log; keep only the ones still alive and whose cmdline is not the API server
  local pids; pids=$(grep -oE '\(EngineCore(_DP[0-9]+)? pid=[0-9]+\)' $SL 2>/dev/null | grep -oE '[0-9]+' | sort -u)
  local killed=""
  for p in $pids; do
    [ -d /proc/$p ] || continue
    if tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -qi "EngineCore"; then
      kill -9 $p 2>/dev/null && killed="$killed $p"; fi
  done
  if [ -z "$killed" ]; then  # no log prefix match: scan for a live EngineCore child process
    for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
      if tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -qi "VLLM::EngineCore\|EngineCore"; then
        kill -9 $p 2>/dev/null && killed="$killed $p"; fi
    done
  fi
  echo "{\"ev\":\"fault_kill\",\"t\":$(date +%s),\"engine_pids\":\"$(echo $pids)\",\"killed\":\"$(echo $killed)\"}" >> $FL
  echo "[v73] R2 fault: killed EngineCore pid(s):$killed at $(date -u +%T)"
  [ -n "$killed" ] && return 0 || return 3
}

# ---- R1
echo "[v73] R1 v73 $(date -u +%T)"
one_run $W/R1_v73 $R1_MIN commit_extra_v73.txt
echo R1_DONE

# ---- R2 fault: start the side step before the run, so it can watch the events file
echo "[v73] R2 fault $(date -u +%T)"
mkdir -p $W/R2_fault
( fault_step $W/R2_fault > $W/R2_fault/fault_step.log 2>&1 ) &
FAULT_PID=$!
one_run $W/R2_fault $R2_MIN commit_extra_v73.txt
kill $FAULT_PID 2>/dev/null
echo R2_DONE

# ---- R3 reference (default flags)
echo "[v73] R3 v7 $(date -u +%T)"
one_run $W/R3_v7 $R3_MIN commit_extra_v7.txt
echo R3_DONE

touch $W/JOB_DONE   # self_guard.py destroys the instance when this appears
echo "RUN_V73_DONE $(date -u +%T)"
