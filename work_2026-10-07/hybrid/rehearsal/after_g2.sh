#!/bin/bash
# Chains a 45-min rehearsal of the hybrid Qwen phase onto G2 (no idle billing between them).
# Uses V100 NVARC eval2 dumps + the matching eval2 copy; prints REHEARSAL_DONE at the end.
set -u
R=/workspace/rehearsal
until grep -q CHAIN_DONE /workspace/logs/chain.log 2>/dev/null; do sleep 30; done
sleep 15; pkill -9 -f "[V]LLM" 2>/dev/null; sleep 3
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr "\n" " "; echo
cp $R/nvarc_submission.json $R/submission.json
END=$(python3 -c "import time; print(time.time() + 45 * 60)")
/workspace/venv/bin/python /workspace/kit/qwen_phase.py --end-time $END --submission $R/submission.json \
  --tasks $R/ev2_ch.json --dumps $R/dumps --model-dir /workspace/models/Qwen3.8-27B-FP8 \
  --min-start 600 --records $R/qwen_records.jsonl --server-log /workspace/logs/serve_rehearsal.log
python3 $R/score_merge.py $R/ev2_sol.json $R/nvarc_submission.json $R/submission.json
grep -E "Avg generation throughput" /workspace/logs/serve_rehearsal.log | tail -2 | cut -c1-220
echo REHEARSAL_DONE
