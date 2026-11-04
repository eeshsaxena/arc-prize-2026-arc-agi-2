# Kaggle runs — prepared, NOT launched (needs Eesh's OK: uses his account + GPU quota)

Goal of the first runs: get REAL candidate dumps from both NVARC arms on the
120 public eval tasks, so `tools/bench_selection.py` can tune our selection
layer against ground truth before we touch the leaderboard.

## Run A — Qwen arm (~6-12 h of 4xL4 quota)
Fork `sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue`
(source: `reference/kernels/qwen/`). Inputs to attach:
- model `sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1`
- helper kernel `sorokin/pip-install-unsloth-flash-patch` (offline wheels)
- competition data `arc-prize-2026-arc-agi-2` (update the 2025 paths)
Edits:
1. `starter.py`: delete the debug filter
   `if key not in ["0934a4d8","36a08778","981571dc","aa4ec2a5"]: continue`
   so all eval puzzles run when not in rerun mode.
2. Replace `/kaggle/input/arc-prize-2025/...` paths with the 2026 competition
   data paths (`arc-agi_evaluation_challenges.json` / `_solutions.json`).
3. Keep `/kaggle/inference_outputs` and copy it to `/kaggle/working/qwen_outputs`
   at the end so it is saved as a notebook output artifact.
Then: `kaggle kernels output <user>/<kernel> -p data-nvarc/candidates/`

## Run B — TRM arm (~4 h)
Fork `cpmpml/arc2-trm-v31` (source: `reference/kernels/trm/`). Inputs:
- `cpmpml/arc-prize-trm-031` (checkpoints; uses `step_220708`)
- TRM code dataset `trm-code` + wheels `trm-arcprize-install` (as in the notebook)
- competition data for 2026
Edits:
1. Point `data1/` at the 2026 evaluation challenges (eval mode).
2. Add `eval_save_outputs="[preds]"` (or keep the evaluator's submission.json)
   and copy `submission.json` + any preds to `/kaggle/working/trm_outputs`.

## After both runs
```
python tools/bench_selection.py --qwen data-nvarc/candidates/qwen_outputs \
                                --trm  data-nvarc/candidates/trm_outputs/submission.json
```
This prints Qwen-only, TRM-only, NVARC-merged, and OUR selection scores on
the 120 public eval tasks. Then build the merged submission notebook.

## Quota note
Kaggle gives ~30 GPU-hours/week. Run B first (cheap, ~4h) to validate the
pipeline, then Run A. Do not run both simultaneously on one account.
