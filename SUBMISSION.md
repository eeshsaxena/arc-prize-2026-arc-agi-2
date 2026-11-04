# ARC-AGI-2 submission recipe (Kaggle, 4xL4 / 12h / offline)

The pieces are all validated locally on eval2. This is how they assemble into a
Kaggle submission. The environment is the key difference from our dev box: Kaggle
gives **4x L4 = 96 GB** GPU memory (vs our single 16 GB V100), so the memory
constraints that forced our local compromises DO NOT APPLY there.

## What we have (validated)
- **Qwen arm** (`reference/kernels/qwen/extracted/qwen_arm.py`): per-puzzle
  LoRA-TTFT of `qwen3_4b_grids15_sft139` + `turbo_dfs` decode -> per-subkey bz2
  dumps `{beam_score, score_aug, solution}`. This is NVARC's arm, Volta-adapted.
- **TRM arm** (`TRM/`, checkpoint `step_220708`): TTFT eval -> evaluator writes
  `submission.json` + `votes.json` (rich per-test candidate vote lists).
- **Ensemble** (`arc/ensemble.py::select_two`): merges both arms, z-normalises
  per-source scores, votes-weighted, cross-arm agreement bonus + structural-
  invariant prior. Single-arm it provably falls back to NVARC's kgmon; the edge
  is on 2 arms.
- **Packaging** (`tools/make_submission.py`): dumps (+TRM votes) -> a COMPLETE
  Kaggle `submission.json` (every test gets attempt_1/attempt_2; blanks get a
  safe default). Verified: 120 tasks / 172 tests / 0 missing, score matches.

## Kaggle datasets to attach
- `sorokin/qwen3_4b_grids15_sft139` (Transformers/bfloat16) - the Qwen model.
  (`sorokin/qwen3_2b_grids15_sft141` is a smaller/faster alt for more augs.)
- `cpmpml/arc-prize-trm-031` - TRM checkpoint `step_220708`.
- the competition test data (challenges JSON).
Both NVARC models are now fine-tunable (CPMP unlocked them, forum 735058).

## Run flow (notebook cells)
1. **Setup (offline):** install wheels from a pip dataset; import arc_loader /
   qwen_arm / TRM. No internet.
2. **Qwen arm on the hidden test set** — use the reference notebook's 4-GPU
   queue (`arc2-qwen3-unsloth-flash-lora-batch4-queue.ipynb`) which distributes
   puzzles across the 4 L4s. Config that reproduces ~33.89% (forum 733930):
   `LoRA r=256 + rslora incl embed_tokens/lm_head, DFS p>=0.2, 1200s/puzzle`.
   On 96 GB use bf16, larger `max_seq_length` (>=4096) and more augmentations
   than our V100 allowed. Writes per-subkey dumps to `/kaggle/inference_outputs/`.
   - NOTE: our local `max_score=-log(3e-4)` decode relaxation was a 16 GB
     work-around for large-output coverage; on 96 GB the reference `p>=0.2`
     with long context covers those tasks natively, so keep the reference value.
3. **TRM arm (optional but it is our ensemble edge):** run `run_eval_arc.py`
   `arch=trm L_layers=2 H_cycles=4 L_cycles=4 halt_max_steps=10 gbs=128 ema=True
   lr=1e-4 warmup=200 epochs=4000` on aug-128, `+load_checkpoint=step_220708`.
   On 4x L4 this is the reference's ~4h run (gbs=128=32/gpu). Writes
   `evaluator_ARC_step_<N>/votes.json`.
4. **Package with OUR ensemble:**
   ```
   python -m tools.make_submission \
     --challenges /kaggle/input/.../test_challenges.json \
     --qwen /kaggle/inference_outputs \
     --trm-votes /kaggle/working/.../evaluator_ARC_step_<N>/votes.json \
     --out /kaggle/working/submission.json
   ```
   This runs `select_two` across both arms. The cross-arm diversity spends
   attempt_2 on the best candidate from a DIFFERENT source when competitive -
   recovering puzzles one arm's scorer alone would miss. Drop `--trm-votes` for
   Qwen-only (equivalent to kgmon).

## Time budget
- ~12 h wall (CPMP's full run ~10 h, max 10h30 - forum 738313). MUST time-gate
  per puzzle (1200 s each) and stop early if the clock runs low; a partial run
  still scores what it finished. Watch runtimes on arc3.huikang.dev/leaderboard.

## Expected score
- Qwen arm alone, faithful reproduction on 4x L4: ~30-33% (public repro 33.89).
- + TRM ensemble via select_two: the intended edge (a few puzzles TRM gets that
  Qwen's scorer drops). Reproducing NVARC caps ~33; beyond needs the harder
  synthetic-data continued-SFT path (see RESEARCH.md / continue_sft.py).
- Our local eval2 number (17.4%) is a 16 GB-constrained LOWER BOUND, not this.

## Open items
- The reference 4-GPU Qwen queue is the proven driver; do NOT re-implement it.
  Our contribution is `make_submission` (select_two) swapped in for their
  arc_decoder selection at the end.
- `tools/make_submission.py` reads the reference's dump format directly
  (per-subkey bz2), so it is drop-in.
