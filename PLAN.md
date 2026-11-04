# ARC Prize 2026 (ARC-AGI-2) — Battle Plan

**Goal:** Top-8 finish for a Progress Prize (last year's #1 = 24.03%, #3 = 12.64%).
85% grand prize is unsolved; don't plan around it. A strong write-up of a novel
component is the second lever (Grand Prize Writeup = $275k).

## Hard constraints (memorize)
- Offline submission, **4x NVIDIA L4**, single **12h** wall-clock window, no internet.
- 240 unseen tasks (120 semi-private + 120 private). ~3 min/task effective budget.
- Winning code must be open-sourced (CC0 / MIT-0).

## Hardware here + THE COMPUTE REALITY (see RESEARCH.md)
- Dev: RTX 4050 laptop, **6 GB VRAM**, Windows. Good for: synthesis engine,
  data pipeline, code, small sanity runs.
- **Every scoring neural approach needs rented cloud GPUs.** TRM (7M params, 8%)
  officially = 4x H100 for ~3 days; its deps target Linux/CUDA. Qwen3-4B TTT
  won't fit in 6 GB at all. => The neural arm trains on Lambda/RunPod/Vast, not here.
- **Budget: cloud is now OPTIONAL** (see THE SHORTCUT below). Baseline
  reproduction runs on Kaggle's free quota; cloud spend only buys upside.

## Storage budget (Eesh: "keep an eye on storage")
- Download ONE TRM checkpoint only (2.16 GB), never all 7 (15 GB).
- Augmented/synthetic data stays on Kaggle (attach as notebook input); do not
  mirror the 300 MB+ arrow files locally unless a local experiment needs them.
- The CUDA venv (torch cu128) is the biggest local item; `reference/` repos
  are code-only. Check free space before any new download.
- 2026-09-02: purged pip wheel caches (`pip cache purge`) -> reclaimed 6.1 GB.
  Free space now 76.6 GB. Re-purge after any large pip install.
- Scratch checkpoints (`scratch-trm/`) are deleted after each validation run.

## Repo layout
- `data-arc-agi-2/`  official public data (1000 train, 120 eval)
- `arc/grid.py`      grid primitives, D4 group, bbox/crop, background
- `arc/dataset.py`   Task loader
- `arc/engine.py`    solver registry + synthesis engine + eval harness (2-attempt, exact-match)
- `arc/solvers.py`   starter DSL (11 solvers) — the seed to expand
- `run_baseline.py`  scores a split honestly

## Current status (2026-09-02)
- Foundation built + validated. Baseline: **eval 0.0%**, training 1.86% (20/1076).
  The 0 on eval is correct and expected — proves the harness works and that
  trivial transforms don't touch ARC-AGI-2. Every future number is now honest.

## THE SHORTCUT (found in nvarc_2025.pdf, see RESEARCH.md)
NVARC published their synthetic data, augmented data, pretrained TRM checkpoints
and both submission notebooks on Kaggle. The multi-node-H100 pretraining is
already done. Reproducing ~10% (TRM) to ~20-29% (Qwen3) plausibly needs only
Kaggle's free 4xL4 x 12h at submission time. Cloud budget = optional upside.
Our edge: the ensemble/selection layer they admit they never tuned.

## Roadmap (revised)
- [x] Phase 0 — data + harness + baseline (DONE; symbolic ceiling measured = 0% eval)
- [ ] **Phase 1 — Reproduce NVARC on Kaggle, zero cloud spend.**
      Fork `cpmpml/arc2-trm-v31` (TRM TTFT, ~10%) and the Qwen3 notebook.
      Attach the public datasets/checkpoints. Get a real leaderboard number.
- [ ] **Phase 2 — Own the ensemble.** Build the selection layer that merges
      TRM candidates + Qwen candidates + our symbolic verifier. This is the
      untuned gap NVARC named. Measure on the 120 public eval tasks locally.
      - [x] `arc/ensemble.py`: structural-invariant prior + cross-arm diversity
            selection + per-source z-score fusion (built 2026-09-02).
      - [ ] Measure the prior's false-positive rate / discriminative power
            (`tools/test_invariants.py`).
      - [ ] Get REAL candidate dumps from both arms to tune against:
            run both public notebooks on Kaggle in local-eval mode (they
            already support it), dump Qwen's `/kaggle/inference_outputs`
            pickles + TRM's preds, download, tune selection offline.
            **Needs Eesh's OK: uses his Kaggle account + GPU quota
            (~30h/week; Qwen run ~6-12h, TRM run ~4h).**

## Local TRM TTFT feasibility (from the measured smoke run)
TRM's step count = epochs x total_groups x mean_puzzle_examples / batch, where
mean_puzzle_examples ~= augs+1 per puzzle. Notebook: 4000 ep x 120 x 129 / 128
~= 484k steps (~4h on 4xL4). On the 4050 (batch 16, real H=4/L=4/halt=10 config,
est. ~1.5 it/s):
- aug-128, 4000 ep: ~3.9M steps -> weeks. NO.
- aug-8, 1000 ep: ~67k steps -> ~12h overnight. YES (reduced fidelity).
- aug-16, 500 ep: ~64k steps -> ~12h. Alternative with more diversity.
=> Local plan: overnight reduced TTFT from the pretrained checkpoint gives
   REAL (weaker) TRM candidates for developing the selection layer, at zero
   Kaggle quota. Full-fidelity TRM still comes from the Kaggle run.
   Needs the 2.16 GB checkpoint (pending OK).

## Kaggle run plan (prepared, NOT launched)
1. Fork `cpmpml/arc2-trm-v31`; attach `cpmpml/arc-prize-trm-031` + TRM code;
   set `eval_save_outputs` to keep per-augmentation preds; run in eval mode.
2. Fork `sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue`; attach model
   `sorokin/qwen3_4b_grids15_sft139` + helper kernel; remove the 4-puzzle
   debug filter in `starter.py` so it runs all 120 eval puzzles; keep the
   `/kaggle/inference_outputs` pickles as an output artifact.
3. Download both artifacts -> `data-nvarc/candidates/`; tune `select_two`.
- [ ] **Phase 3 — Time-budget optimization** across arms inside 12h / 4xL4.
- [ ] **Phase 4 — (optional, cloud)** further pretraining on more synthetic data.

## Roadmap (original)
- [x] **Phase 0** — data + harness + baseline (DONE)
- [ ] **Phase 1 — Program-synthesis engine (local, plays to CP strength)**
      Expand the DSL (objects/connected-components, symmetry repair, gravity,
      recolor-by-rule, grid-split & per-panel ops, counting). Add a real SEARCH
      layer (typed beam / priority search composing primitives, hard budget).
      Target: get eval off zero and into mid-single-digits with pure synthesis.
- [ ] **Phase 2 — Test-time-training LLM half (cloud GPU)**
      Vendor & reproduce the NVARC / ARChitects Qwen3-4B TTT pipeline
      (github.com/1ytic/NVARC). Augmentation ensembles (D4 + color perms),
      per-task fine-tune, verify-against-train, vote. Target: reproduce ~15-20%.
- [ ] **Phase 3 — Ensemble + refinement loop**
      Combine synthesis + TTT + TRM (7M recursive refiner). The refinement loop
      (propose->verify->patch->re-verify) is what separated 2025 winners.
- [ ] **Phase 4 — Kaggle submission harness**
      Package into an offline notebook that provably runs inside 4xL4/12h.

## Key references
- NVARC (1st, 24%): https://github.com/1ytic/NVARC
- ARChitects report: https://lambdalabsml.github.io/ARC2025_Solution_by_the_ARChitects/
- ARC-AGI-2 paper: https://arxiv.org/abs/2505.11831
- 2025 results analysis: https://arcprize.org/blog/arc-prize-2025-results-analysis
