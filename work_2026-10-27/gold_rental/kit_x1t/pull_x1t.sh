#!/bin/bash
# Laptop side of X1-T (X1T_PREREG.md). The box destroys itself, so whatever is not copied is lost: every 4 min this
# copies /workspace/x1t into gold_rental/x1t_out/. Once a copy holds JOB_DONE it makes one last copy, re-scores it here
# with x1t_score.py, and touches RELEASE on the box, so the guard destroys it at once instead of after its 10-min grace.
# It stops after 30 min without an answer from the box (the box is gone).
#   bash pull_x1t.sh <ssh host> <ssh port>
set -u
HOST=$1; PORT=$2
D=$(cd "$(dirname "$0")" && pwd); OUT=$(cd "$D/.." && pwd)/x1t_out
SSH="ssh -o ConnectTimeout=20 -o BatchMode=yes -o StrictHostKeyChecking=no -p $PORT root@$HOST"
mkdir -p "$OUT"
pull () {  # FRESH_DONE=1 when THIS copy holds JOB_DONE (a JOB_DONE left in $OUT by an earlier attempt must not release)
  local tmp; tmp=$(mktemp -d); FRESH_DONE=0
  if $SSH 'tar czf - -C /workspace/x1t .' 2>/dev/null | tar xzf - -C "$tmp" 2>/dev/null && [ -n "$(ls -A "$tmp")" ]; then
    [ -f "$tmp/JOB_DONE" ] && FRESH_DONE=1
    cp -r "$tmp"/. "$OUT"/; rm -rf "$tmp"; return 0; fi
  rm -rf "$tmp"; return 1; }
fails=0
while true; do
  if pull; then
    fails=0
    echo "$(date -u +%T) copied: T-arm $(wc -l 2>/dev/null < "$OUT/x1t_T100.jsonl" || echo 0) rows, control $(wc -l 2>/dev/null < "$OUT/x1t_T060.jsonl" || echo -) rows"
    if [ $FRESH_DONE = 1 ]; then
      pull
      DES=$(cat "$OUT/DESIGN" 2>/dev/null || echo a)
      SC="--traces $OUT/x1t_T100.jsonl --design $DES --baseline $D/g2c_baseline_per_output.json --partial --json $OUT/x1t_verdict_laptop.json"
      [ "$DES" = ab ] && SC="$SC --control $OUT/x1t_T060.jsonl"
      [ -f "$OUT/x1t_T100.jsonl" ] && python -I "$D/x1t_score.py" $SC > "$OUT/x1t_verdict_laptop.txt" 2>&1
      tail -12 "$OUT/x1t_verdict_laptop.txt" 2>/dev/null
      $SSH 'touch /workspace/x1t/RELEASE' && echo "$(date -u +%T) RELEASE touched: the box destroys itself now"
      break
    fi
  else
    fails=$((fails + 1)); echo "$(date -u +%T) copy failed ($fails)"
    [ $fails -ge 8 ] && { echo "box unreachable for about 30 min: stopping"; break; }
  fi
  sleep 240
done
