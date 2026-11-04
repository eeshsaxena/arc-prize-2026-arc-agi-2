#!/bin/bash
# Read-only: list public datasets/models of top-70 LB members updated since a cutoff. Usage: owner_assets_delta.sh users.txt out.txt
IN=$1; OUT=$2; : > $OUT
tr -d '\r' < $IN | while read rank u; do
  d=$(kaggle datasets list --user $u --sort-by updated --page-size 10 2>/dev/null | grep -E "^$u/" | awk '$0 ~ /2026-10-(2[0-9]|3[01])/')
  m=$(kaggle models list --owner $u --sort-by updateTime --page-size 10 2>/dev/null | grep -E "$u/" )
  if [ -n "$d$m" ]; then echo "#### rank $rank $u" >> $OUT; [ -n "$d" ] && echo "$d" | cut -c1-200 >> $OUT; [ -n "$m" ] && echo "$m" | cut -c1-220 >> $OUT; fi
done
echo done >> $OUT
