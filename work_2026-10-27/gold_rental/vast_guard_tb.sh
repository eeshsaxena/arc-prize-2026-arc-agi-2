#!/bin/bash
# Budget guard for the G-TB1 PRO 6000 rental (runs every 10 min from the Windows scheduled task "(session loop, no task)",
# independent of any Claude session). Reads the instance id from tb_instance_id and a hard deadline (epoch seconds,
# UTC) from tb_deadline next to this file; does nothing while tb_instance_id is absent. Stops the instance if: credit
# < $3, or past the deadline, or the box has had no bench / setup process for 3 consecutive checks (30 min idle).
# Log: vast_guard_tb.log. Delete the scheduled task "(session loop, no task)" when the rental is over.
V=/c/Users/eeshs/AppData/Local/Programs/Python/Python312/Scripts/vastai.exe
D=/c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold_rental
LOG=$D/vast_guard_tb.log; IDLE=$D/idle_count_tb
export PYTHONIOENCODING=utf-8
[ -f $D/tb_instance_id ] || exit 0
ID=$(tr -dc 0-9 < $D/tb_instance_id); [ -n "$ID" ] || exit 0
now=$(date -u +%s); stop_at=$(tr -dc 0-9 < $D/tb_deadline 2>/dev/null); stop_at=${stop_at:-$((now - 1))}
info=$($V show instances --raw 2>/dev/null | python -c "
import json,sys
try:
    d=json.load(sys.stdin); L=d if isinstance(d,list) else d.get('instances',[])
    x=[i for i in L if i['id']==$ID]
    i=x[0] if x else None
    p=((i.get('ports') or {}).get('22/tcp') or [{}])[0].get('HostPort') if i else None
    h,pt=(i.get('public_ipaddr'),p) if (i and p and i.get('public_ipaddr')) else ((i.get('ssh_host'),i.get('ssh_port')) if i else ('-','-'))
    print(((i.get('actual_status') or 'none') + ' ' + str(h).strip() + ' ' + str(pt)) if i else 'gone - -')
except Exception: print('err - -')")
read st host port <<< "$info"
cr=$($V show user --raw 2>/dev/null | python -c "import json,sys
try: print(round(json.load(sys.stdin).get('credit',99),2))
except Exception: print(99)")
stop() { echo "$(date -u '+%F %T') STOP $ID: $1 (credit \$$cr)" >> $LOG; $V stop instance $ID >> $LOG 2>&1; }
if [ "$st" != "running" ]; then echo "$(date -u '+%F %T') $ID status=$st credit=\$$cr (nothing to do)" >> $LOG; exit 0; fi
if python -c "import sys; sys.exit(0 if float('$cr') < 3 else 1)"; then stop "credit floor"; exit 0; fi
if [ $now -gt $stop_at ]; then stop "hard deadline"; exit 0; fi
busy=$(ssh -o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -p $port root@$host \
  'pgrep -fc "[v]llm serve|[t]b1_bench|[r]un_tb1|[s]etup.sh|[h]f download|[p]ip install|[c]url|[t]ar x|[w]get|[u]v pip"' 2>/dev/null | tail -1)
# an ssh failure (empty output) is "unknown", never idle: only a successful count of 0 adds an idle check
if [ -z "$busy" ]; then n=$(cat $IDLE 2>/dev/null || echo 0); busy="ssh_fail"
elif [ "$busy" = "0" ]; then n=$(( $(cat $IDLE 2>/dev/null || echo 0) + 1 )); echo $n > $IDLE; else echo 0 > $IDLE; n=0; fi
echo "$(date -u '+%F %T') $ID running credit=\$$cr busy=${busy:-?} idle_checks=$n" >> $LOG
[ $n -ge 3 ] && { stop "idle 30 min"; echo 0 > $IDLE; }
exit 0
