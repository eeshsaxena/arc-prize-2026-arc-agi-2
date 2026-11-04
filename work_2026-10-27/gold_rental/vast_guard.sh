#!/bin/bash
# Budget guard for the gold-track research rental (runs every 10 min from a Windows scheduled task, independent
# of any Claude session). Stops instance 57859829 if: credit < $3, or past 2026-10-27 20:00 UTC (24 h research
# window), or the box has had no vLLM server / experiment process for 3 consecutive checks (30 min idle).
# Log: vast_guard.log next to this file. Delete the scheduled task "ARC-vast-guard" when the rental is over.
V=/c/Users/eeshs/AppData/Local/Programs/Python/Python312/Scripts/vastai.exe
ID=57859829; LOG=/c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold_rental/vast_guard.log
IDLE=/c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold_rental/idle_count
export PYTHONIOENCODING=utf-8
now=$(date -u +%s); stop_at=$(date -u -d "2026-10-27 20:00" +%s)
st=$($V show instances --raw 2>/dev/null | python -c "
import json,sys
try:
    d=json.load(sys.stdin); L=d if isinstance(d,list) else d.get('instances',[])
    x=[i for i in L if i['id']==$ID]; print(x[0].get('actual_status') if x else 'gone')
except Exception: print('err')")
cr=$($V show user --raw 2>/dev/null | python -c "import json,sys
try: print(round(json.load(sys.stdin).get('credit',99),2))
except Exception: print(99)")
stop() { echo "$(date -u '+%F %T') STOP: $1 (credit \$$cr)" >> $LOG; $V stop instance $ID >> $LOG 2>&1; }
if [ "$st" != "running" ]; then echo "$(date -u '+%F %T') status=$st credit=\$$cr (nothing to do)" >> $LOG; exit 0; fi
if python -c "import sys; sys.exit(0 if float('$cr') < 3 else 1)"; then stop "credit floor"; exit 0; fi
if [ $now -gt $stop_at ]; then stop "24h research window over"; exit 0; fi
busy=$(ssh -o ConnectTimeout=20 -o BatchMode=yes -p 29740 root@ssh4.vast.ai 'pgrep -fc "[v]llm serve|[a]rc_code_harness|[b]ench.py|[g]2c.py|[s]etup.sh|[h]f download|[u]v pip"' 2>/dev/null | tail -1)
if [ "${busy:-0}" = "0" ] || [ -z "$busy" ]; then n=$(( $(cat $IDLE 2>/dev/null || echo 0) + 1 )); echo $n > $IDLE; else echo 0 > $IDLE; n=0; fi
echo "$(date -u '+%F %T') running credit=\$$cr busy=${busy:-?} idle_checks=$n" >> $LOG
[ $n -ge 3 ] && { stop "idle 30 min"; echo 0 > $IDLE; }
exit 0
