#!/bin/bash
# Submit ONE approved hybrid-v4b version as soon as Kaggle allows it, then exit.
#   usage: submit_poller.sh VERSION [MAX_HOURS]
# Every 20 min: if any submission is PENDING (Kaggle allows one at a time) or one is already dated today (UTC,
# 1/day), wait; else submit -v VERSION. Exits after submitting, if this version was already submitted, or after
# MAX_HOURS (default 30). Only run it for a version Eesh has approved. Log: submit_poller.log next to this file.
VER=${1:?usage: submit_poller.sh VERSION [MAX_HOURS]}
MAXH=${2:-30}
K=/c/Users/eeshs/AppData/Local/Programs/Python/Python312/Scripts/kaggle.exe
C=arc-prize-2026-arc-agi-2
LOG=/c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/hybrid/submit_poller.log
TAG="hybrid-v4b version $VER"
export PYTHONIOENCODING=utf-8
END=$(( $(date +%s) + MAXH * 3600 ))
echo "$(date -u '+%F %T') poller start: version $VER, max ${MAXH} h" >> $LOG
while [ $(date +%s) -lt $END ]; do
  CSV=$($K competitions submissions $C --csv 2>/dev/null | grep -v -i warning)
  if [ -z "$CSV" ]; then echo "$(date -u '+%F %T')   could not list submissions, retry" >> $LOG; sleep 1200; continue; fi
  if echo "$CSV" | grep -qF "$TAG"; then echo "$(date -u '+%F %T')   '$TAG' already submitted, exit" >> $LOG; exit 0; fi
  TODAY=$(date -u +%F)
  if echo "$CSV" | grep -q "PENDING"; then echo "$(date -u '+%F %T')   a submission is pending, wait" >> $LOG; sleep 1200; continue; fi
  if echo "$CSV" | awk -F, 'NR>1 {print $3}' | grep -q "^$TODAY"; then echo "$(date -u '+%F %T')   today's slot used, wait" >> $LOG; sleep 1200; continue; fi
  echo "$(date -u '+%F %T')   submitting $TAG" >> $LOG
  $K competitions submit $C -k eeshsaxena/arc-agi2-hybrid-v4b -v $VER -f submission.json \
    -m "$TAG: v6 (storage insurance, 3-vote merge) on v5 base (NVARC 420 + Qwen3.8 60K cap)" >> $LOG 2>&1
  sleep 30
  $K competitions submissions $C 2>&1 | grep -v -i warning | head -3 >> $LOG
  exit 0
done
echo "$(date -u '+%F %T')   gave up after ${MAXH} h" >> $LOG
