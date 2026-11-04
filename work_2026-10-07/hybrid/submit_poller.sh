#!/bin/bash
# Submit ONE approved hybrid-v4b version as soon as Kaggle allows it, then exit.
#   usage: submit_poller.sh VERSION [MAX_HOURS] [SLUG] [DRAW]
# Every 20 min: if any submission is PENDING (Kaggle allows one at a time) or one is already dated today (UTC,
# 1/day), wait; else submit -v VERSION. Exits after submitting, if this version was already submitted, or after
# MAX_HOURS (default 30). Only run it for a version Eesh has approved. Log: submit_poller.log next to this file.
# SLUG (default arc-agi2-hybrid-v4b): the kernel; the 10-31 builds each have their own (work_2026-10-27/
# SATURDAY_BUILDS.md), e.g. `submit_poller.sh 1 30 arc-agi2-hybrid-v74`. DRAW (2, 3, ...): a repeat draw of a
# version that was already submitted; it adds "draw N" to the tag, so the already-submitted check passes.
VER=${1:?usage: submit_poller.sh VERSION [MAX_HOURS] [SLUG] [DRAW]}
MAXH=${2:-30}
SLUG=${3:-arc-agi2-hybrid-v4b}
DRAW=${4:-}
K=/c/Users/eeshs/AppData/Local/Programs/Python/Python312/Scripts/kaggle.exe
C=arc-prize-2026-arc-agi-2
LOG=/c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/hybrid/submit_poller.log
TAG="${SLUG#arc-agi2-} version $VER${DRAW:+ draw $DRAW}"
case $SLUG in
  arc-agi2-hybrid-v73) MSG="v7.3 = v7 + route r1 + inline commit (TB)" ;;
  arc-agi2-hybrid-v74) MSG="v7.4 = v7 + route r1 + inline commit (TB) + ROWS8" ;;
  arc-agi2-hybrid-v73notb) MSG="v7.3-noTB = v7 + route r1" ;;
  arc-agi2-hybrid-v74notb) MSG="v7.4-noTB = v7 + route r1 + ROWS8" ;;
  arc-agi2-hybrid-v73t) MSG="v7.3 T1.0 = v7.3 at sampling temperature 1.0 (X1-T)" ;;
  arc-agi2-hybrid-v74t) MSG="v7.4 T1.0 = v7.4 at sampling temperature 1.0 (X1-T)" ;;
  arc-agi2-hybrid-v73notbt) MSG="v7.3-noTB T1.0 = v7.3-noTB at sampling temperature 1.0 (X1-T)" ;;
  arc-agi2-hybrid-v74notbt) MSG="v7.4-noTB T1.0 = v7.4-noTB at sampling temperature 1.0 (X1-T)" ;;
  arc-agi2-hybrid-v73p) MSG="v7.3p = v7.3 + competition path resolved at run time (old/new /kaggle/input layouts)" ;;
  arc-agi2-hybrid-v73tp) MSG="v7.3p T1.0 = v7.3p at sampling temperature 1.0 (X1-T)" ;;
  arc-agi2-hybrid-v74p) MSG="v7.4p = v7.4 + competition path resolved at run time (old/new /kaggle/input layouts)" ;;
  arc-agi2-hybrid-v74tp) MSG="v7.4p T1.0 = v7.4p at sampling temperature 1.0 (X1-T)" ;;
  *) MSG="v6 (storage insurance, 3-vote merge) on v5 base (NVARC 420 + Qwen3.8 60K cap)" ;;
esac
export PYTHONIOENCODING=utf-8
END=$(( $(date +%s) + MAXH * 3600 ))
echo "$(date -u '+%F %T') poller start: $SLUG version $VER${DRAW:+ draw $DRAW}, max ${MAXH} h" >> $LOG
while [ $(date +%s) -lt $END ]; do
  CSV=$($K competitions submissions $C --csv 2>/dev/null | grep -v -i warning)
  if [ -z "$CSV" ]; then echo "$(date -u '+%F %T')   could not list submissions, retry" >> $LOG; sleep 1200; continue; fi
  if echo "$CSV" | grep -qF "$TAG"; then echo "$(date -u '+%F %T')   '$TAG' already submitted, exit" >> $LOG; exit 0; fi
  TODAY=$(date -u +%F)
  if echo "$CSV" | grep -q "PENDING"; then echo "$(date -u '+%F %T')   a submission is pending, wait" >> $LOG; sleep 1200; continue; fi
  if echo "$CSV" | awk -F, 'NR>1 {print $3}' | grep -q "^$TODAY"; then echo "$(date -u '+%F %T')   today's slot used, wait" >> $LOG; sleep 1200; continue; fi
  echo "$(date -u '+%F %T')   submitting $TAG" >> $LOG
  $K competitions submit $C -k eeshsaxena/$SLUG -v $VER -f submission.json -m "$TAG: $MSG" >> $LOG 2>&1
  sleep 30
  $K competitions submissions $C 2>&1 | grep -v -i warning | head -3 >> $LOG
  exit 0
done
echo "$(date -u '+%F %T')   gave up after ${MAXH} h" >> $LOG
