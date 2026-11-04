#!/bin/bash
# Read-only: list public Kaggle Models of top-70 LB members (newest first). Usage: owner_models_delta.sh users.txt out.txt
IN=$1; OUT=$2; : > $OUT
tr -d '\r' < $IN | while read rank u; do
  m=$(kaggle models list --owner $u --sort-by createTime --page-size 8 2>/dev/null | grep -E " $u/")
  if [ -n "$m" ]; then echo "#### rank $rank $u" >> $OUT; echo "$m" | cut -c1-200 >> $OUT; fi
done
echo done >> $OUT
