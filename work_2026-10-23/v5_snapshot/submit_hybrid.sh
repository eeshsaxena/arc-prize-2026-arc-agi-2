#!/bin/bash
# One-shot, duplicate-safe submission of the hybrid (authorized by Eesh 2026-10-07: "submit hybrid if test
# passes"; the v4b v2 commit passed). Skips if a v4h submission already exists. Log: submit_hybrid.log
K=/c/Users/eeshs/AppData/Local/Programs/Python/Python312/Scripts/kaggle.exe
LOG=/c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/hybrid/submit_hybrid.log
export PYTHONIOENCODING=utf-8
echo "$(date -u '+%F %T') submit_hybrid.sh start" >> $LOG
if [ "$(date -u +%F)" \< "2026-10-08" ]; then echo "  too early (slot opens 2026-10-08 00:00 UTC), exit" >> $LOG; exit 0; fi
if $K competitions submissions arc-prize-2026-arc-agi-2 2>&1 | grep -q "v4h hybrid"; then echo "  already submitted, exit" >> $LOG; exit 0; fi
# kernel version to submit: submit_version.txt (2 = passed 10-07; set to 3 only if the v3 commit passes)
VER=$(tr -dc 0-9 < /c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/hybrid/submit_version.txt); VER=${VER:-2}
echo "  submitting arc-agi2-hybrid-v4b version $VER" >> $LOG
$K competitions submit arc-prize-2026-arc-agi-2 -k eeshsaxena/arc-agi2-hybrid-v4b -v $VER -f submission.json \
  -m "v4h hybrid v$VER: NVARC 330 min + Qwen3.8-27B (MTP, forced commit) on low-confidence outputs" >> $LOG 2>&1
$K competitions submissions arc-prize-2026-arc-agi-2 2>&1 | head -4 >> $LOG
