# ARC-AGI-2 Research Findings

Living document of what the literature + 2025 results actually say works, and
what that means for our constraints. Updated as research continues.

## REVISED (after reading nvarc_2025.pdf): the expensive parts are already public

NVARC's paper: "the core idea of our solution is the novel synthetic dataset."
Pretraining on public tasks alone does not work; test-time fine-tuning (TTFT)
is mandatory. And critically, **everything expensive is published on Kaggle**:
- 103k synthetic puzzles (`sorokin/nvarc-synthetic-puzzles`), 3.2M augmented
  (`sorokin/nvarc-augmented-puzzles`). Generated with gpt-oss-120b on 8xH100.
- TRM training data, 4073 puzzles x 256 aug (`cpmpml/arc-prize-trm-training-data`)
  and the **pretrained TRM checkpoints** (`cpmpml/arc-prize-trm-031`).
- Their submission notebooks are public (Qwen3: `sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue`;
  TRM: `cpmpml/arc2-trm-v31`). Pulled to `reference/kernels/`.
- **CONFIRMED via kernel metadata:** the fine-tuned Qwen3-4B weights are a public
  Kaggle *model*: `sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1`.
  The Qwen kernel also needs helper kernel `sorokin/pip-install-unsloth-flash-patch`
  (offline wheels). TRM kernel input: `cpmpml/arc-prize-trm-031` checkpoints,
  **2.16 GB each** (7 of them; only one needed, they evaluated `step_220708`).
- Sizes: TRM eval data ~40 MB (downloaded to `data-nvarc/trm-eval`), TRM training
  data ~120 MB, augmented `arc2_training` 300 MB, synthetic = 103k small JSONs.

Their compute (what we do NOT have to repeat):
- Qwen3-4B full fine-tune: 4 nodes x 8xH100, 27h. TRM pretrain: 8xH100, 24h.

What runs on Kaggle's free 4xL4 x 12h at submission time (what we DO run):
- TRM TTFT: 2000 epochs, 200 warmup, H_cycles=4, halt_max_steps=10 => ~2h.
  Scores: 2.08% (no TTFT) -> 7.5% (2k epochs) -> **10.0%** (4k epochs, <4h).
- Qwen3-VL-2B-Instruct: 22.22% LB in 6h10m. Qwen3-4B-Thinking: **29.72%** in 12h.

=> A ~20%+ reproduction likely needs **ZERO cloud spend** (download public
   checkpoints + data, run TTFT inside the Kaggle notebook). Cloud GPU becomes
   *optional* (for improvements), not mandatory for a baseline.

Pipeline facts from the two notebooks (reference/kernels/):
- **TRM** (`arc2-trm-v31`): build test set with 128 augs; `eval-arc.py` = TTFT
  4000 epochs, lr 1e-4, warmup 200, batch 128, H_cycles=4 L_cycles=4
  halt_max_steps=10, EMA, from `step_220708`; evaluator votes across augs and
  writes `submission.json` (`{task: [{attempt_1, attempt_2}, ...]}`). ~4h/4xL4.
- **Qwen** (`arc2-qwen3-...`): per puzzle LoRA r=256 TTFT on 16 augs (1 epoch,
  lr 5e-5) -> `turbo_dfs` decoding (max NLL = -log 0.2) over 8 augmented views
  -> inverse-augment -> re-score each candidate with `calc_scores` on 8 augs.
  Dumps `{beam_score, score_aug[8], solution}` per view. 20 min/puzzle cap,
  4 GPU workers on a queue, global stop at 12h-10min. Selection `score_kgmon`
  = DFS-hit-count - mean(aug NLL). Paper: post-deadline `count + mean log P`
  (geometric mean) was better.
- **NVARC ensemble** = append TRM's 10 attempts to Qwen's pool, rank with
  Qwen's scorer. => TRM-only solves lost when Qwen's scorer mis-ranks them.
  Our `arc/ensemble.py` fixes this with cross-arm diversity + invariant prior.

## Structural-invariant prior: measured (tools/test_invariants.py, 2026-09-02)
Invariants extracted from train pairs, applied as a WEIGHTED SOFT penalty on
candidate test outputs (never a hard veto).
| version | FP on true outputs (eval / train) | random grids vetoed | 1-cell recolour vetoed |
|---|---|---|---|
| naive | 16.8% / 5.4% | 98.2% | 59% / 70% |
| gated+weighted | **3.6% / 2.5%** | 98.2% / 96.4% | 52% / 68% |
Gating that fixed it: `shape_const` only when input shapes vary; `bg_same` and
`counts_same` only for same-shape tasks; symmetry only with >=3 pairs and not
inherited from symmetric inputs. Per-invariant reliability: `palette` and
`shape_same` have 0 FP over 1,243 outputs (weight 3.0); `bg_same`/`nz_nongrow`
~1-2% FP (1.0-1.5); `shape_const` weak (0.5). Shift / input-copy near-misses
are invisible to invariants by design; those are for the model scores.
Symbolic engine final: **0/167 eval** with all 15 solvers (566s). Ceiling.

## Local TRM pipeline validation (2026-09-02)
- `.venv` (torch 2.11.0+cu128, CUDA True on RTX 4050) + TRM deps
  (hydra-core 1.3.2, adam_atan2_pytorch 0.2.4, argdantic 1.3.3, coolname,
  numba, einops) install cleanly on Windows/Python 3.14. No triton needed
  when `DISABLE_COMPILE=1`.
- `tools/make_kaggle_combined.py` converts the 2026 per-task JSONs into the
  Kaggle "combined" layout the TRM builder expects (`kaggle/combined/`).
- `dataset.build_arc_dataset` ran on evaluation2 with `--num-aug 8`:
  120 puzzles -> 1081 ids, seq_len 900, vocab 12 (`data-trm/arc2eval-aug-8`,
  9.4 MB). Same command with `--num-aug 128` reproduces the notebook's test set.
- **Gotcha found:** hydra-core 1.3.2 crashes at import of its CLI parser on
  **Python 3.14** (`ValueError: badly formed help string` — 3.14's argparse
  validates help strings, hydra passes a `LazyCompletionHelp` object).
  Fix used: `reference/TRM/run_trm.py` builds the config with hydra's
  compose API and calls `launch.__wrapped__(cfg)`, skipping argparse.
  Fallback if more 3.14 issues appear: Python 3.12 is installed at
  `C:\Users\eeshs\AppData\Local\Programs\Python\Python312` (Kaggle uses 3.11/3.12).
- **Gotcha 2 (Windows):** the script's `DataLoader(num_workers=1,
  persistent_workers=True)` dies with "DataLoader worker exited unexpectedly"
  — spawned workers re-import the main module. `run_trm.py` patches
  `create_dataloader` to an in-process loader (`num_workers=0`) and guards
  the entrypoint with `__main__`. Irrelevant on Kaggle (Linux/fork).
- **Gotcha 3 (single process):** `evaluators/arc.py::result()` calls
  `dist.gather_object` unconditionally (notebook always uses torchrun x4).
  Patched with an `is_initialized()` guard. Also patched the evaluator to
  write `votes.json` (top-10 candidates per test with vote count + mean q)
  next to `submission.json`, for the selection layer. All local patches are
  marked `LOCAL PATCH` in the vendored file.
- **Smoke training run SUCCEEDED** (`reference/TRM/run_trm.py`): NVARC's
  `pretrain-no-eval.py`, arch=trm L_layers=2 H=2 L=2, batch 8, 1 epoch on the
  aug-8 eval set = 40 steps at ~5 it/s on the RTX 4050, checkpoint `step_40`
  (29.5 MB) written. => The neural arm's code is proven runnable locally.
  Implication: with the pretrained checkpoint, REAL TRM candidate dumps can be
  generated here (reduced augs/epochs overnight) for ensemble development,
  saving Kaggle quota for the Qwen arm.

## Selection benchmark harness (tools/bench_selection.py) — synthetic self-test
Synthetic arms (Qwen solves 20% but often ranks a wrong grid first; TRM solves
a disjoint 8%): qwen-only 18.9%, trm-only 16.2%, **NVARC-merged 18.9%** (TRM
solves lost because Qwen's pool is ranked first — exactly the failure the paper
describes), **ours 20.7%**. Illustrative only (I designed the arms), but it
verifies end-to-end that cross-arm diversity + agreement recovers the solves
NVARC dropped. Real tuning needs the Kaggle candidate dumps.

Where NVARC left points on the table (our openings):
1. **Ensemble never tuned.** TRM+Qwen added ~1 puzzle; "would require days if
   not weeks." Concrete, tractable, student-sized. Grand-Prize-writeup material.
2. **Time allocation.** They gave TRM only ~2h of the 12h. Same limits in 2026.
3. **Candidate selection.** Their post-deadline re-scoring (DFS count + geometric
   mean of log-probs over 8 augmentations) beat the in-competition method.
4. TRM's "7M params" hides a 512-param-per-puzzle embedding table; that is why
   they cut augmentations to 256 and samples to ~4k. A leaner embedding = more data.
5. BARC dataset was NOT useful for the 2D transformer; their own SDG data was.

## (Historical) first read of the compute picture, before the NVARC paper

Every approach that scores on ARC-AGI-2 requires serious training compute.
There is no known local-only-on-a-6GB-laptop path to a competitive score.

| Approach | ARC-AGI-2 score | Training compute to reproduce |
|---|---|---|
| Symbolic program synthesis (hand DSL + search) | ~0-2% | none (CPU) — but caps out low |
| **TRM** (Tiny Recursive Model, 7M params) | **8%** | **4x H100, ~3 days** (official recipe) |
| ARChitects TTT (Qwen3-4B, masked-diffusion) | ~16% | multi-GPU fine-tune + heavy TTT at inference |
| **NVARC** (1st, TTT + TRM ensemble + synth data) | **24%** | large; NVIDIA KGMoN team |

Implications for us:
- The **RTX 4050 (6GB)** is a *development* box: symbolic engine, data pipeline,
  code, small sanity runs. It cannot train the neural arm to competitive scores.
- **Found 2026-09-02:** the global torch is the **CPU-only build** (2.12.0+cpu),
  `torch.cuda.is_available() == False`, no WSL, no triton. The GPU was invisible
  to PyTorch. Fix: isolated venv at `arc-prize-2026/.venv` with a cu128 torch
  build (global env left untouched, reversible).
- TRM's 7M params *fit* in 6GB — the wall is **compute-time**, not memory. And its
  deps (triton, adam-atan2) target Linux/CUDA; Windows training is a bad idea.
- **Decision the user must make:** commit a cloud-GPU budget (rent 4xH100 or
  A100s on Lambda/RunPod/Vast for the neural arm) or accept a symbolic-only entry
  that will not medal. Rough cost: TRM ARC-2 run ~ a few hundred USD of GPU time.

## Structural diagnosis of the eval set (our own measurement, analyze.py)

| property | eval (120) | training (1000) | implication |
|---|---|---|---|
| same-shape in/out | **67.5%** | 68.0% | in-place cell edits are the MAJORITY family |
| >=6 input colours | **55.8%** | 22.4% | eval is far more colour-rich |
| max dim >= 25 | **31.7%** | 8.9% | eval grids are much bigger |
| max dim <= 10 | 2.5% | 36.7% | tiny grids basically absent from eval |
| multi-test tasks | **37.5%** | 6.9% | eval has 5x more multi-test tasks |
| output is a subgrid of input | **0.0%** | 5.2% | pure crop/extract tasks DO NOT EXIST in eval |
| output bigger than input | 2.5% | 8.1% | tile/upscale nearly absent |

Measured symbolic ceiling (2026-09-02):
- 11 shape-changing solvers: eval **0/167**, training 20/1076.
- + composition search + cell-local rules (first version): eval **0/167** (180s).
- This matches the literature: hand-DSL symbolic approaches score ~0-2% on
  ARC-AGI-2 eval. The eval tasks need multi-step compositional reasoning.
  => The symbolic arm is an ensemble *complement* and verifier, NOT the scorer.
  => Stop expanding the DSL by hand; the points are in the neural arm.

Conclusions:
- Our initial DSL (crop, tile, scale, extract-object) targets families that are
  essentially **absent** from eval. That is exactly why it scores 0.
- The winning symbolic investment is **same-shape, cell-level local rules**:
  recolour a cell from its neighbourhood/object context, fill regions, draw
  lines between markers, propagate patterns. Built as `arc/localrule.py`.
- Eval is **distributionally shifted** from training (bigger, more colours,
  multi-test). Tuning on training is a trap; measure on eval.

## What actually wins (2025 stack)
1. **Test-Time Training (TTT)** — per-task fine-tune at inference. Biggest lever.
2. **Program synthesis + verify** — emit a rule, execute, keep only exact-train-match.
3. **Augmentation ensembles** — D4 (8 symmetries) x color permutations; vote.
4. **Refinement loops** — propose -> verify -> patch -> re-verify. *This loop is
   what separated 2025 winners* (per ARC Prize analysis).
5. **Recursive tiny models (TRM)** — cheap ensemble arm; NVARC used it alongside TTT.

## TRM architecture (from paper 2510.04871)
- Single tiny net, **2 layers**, ~7M params. No hierarchy, no fixed-point theorem.
- Recursively updates latent z given (x question, y current answer, z), n times,
  then updates answer y from (y, z). Repeat up to K improvement steps.
- Data: each task augmented ~1000x (D4 + translation + color perm). Big data, tiny net.
- Newer follow-ups to watch: arxiv 2512.11847 (inductive biases / identity
  conditioning / test-time compute) and 2602.12078 (Mamba-2 attention hybrid).

## Our lever: the symbolic + refinement half
We can't out-compute NVIDIA. Edge = the search/verify half (CP strength):
- Deeper, smarter DSL search (typed, budgeted beam/priority) as one ensemble arm.
- A strong verifier + refinement loop that any arm's candidates flow through.
- Better synthetic-data generation aimed at ARC-AGI-2's compositional weaknesses.

## Key repos / papers
- NVARC (1st): https://github.com/1ytic/NVARC
- TRM: https://github.com/SamsungSAILMontreal/TinyRecursiveModels  (paper 2510.04871)
- Hodel arc-dsl (canonical 400-solver DSL): https://github.com/michaelhodel/arc-dsl
- ARChitects report: https://lambdalabsml.github.io/ARC2025_Solution_by_the_ARChitects/
- ARC-AGI-2 paper: https://arxiv.org/abs/2505.11831

## Session 2026-09-02b: local 4050 training for DEV (user: "kaggle gpu running low")
Prior `.venv` (cu128) was gone from disk (scratchpad, wiped). Rebuilt:
- **Global `py -3.12` already has torch 2.5.1+cu121, cuda True on RTX 4050**
  (user was right, "cuda is already here"). CUDA toolkit v13.2 present.
- New persistent venv `.venv312` created with `--system-site-packages` so it
  inherits that CUDA torch (no 2.5GB re-download). TRM pure-python deps
  (hydra 1.3.2, adam_atan2_pytorch, argdantic, coolname, numba, einops, kaggle)
  installing into it.
- Pretrained checkpoint = single file `cpmpml/arc-prize-trm-031/step_220708`
  (2.16 GB), downloading via Kaggle REST API + curl to `data-nvarc/trm-031/`.
- Runners ready: `run_eval_arc.py` (TTFT + submission.json, Windows-patched)
  and `run_trm.py`. TTFT overrides confirmed: `+load_checkpoint=<step_220708>
  +checkpoint_path=<out> arch.H_cycles=4 arch.L_cycles=4 arch.halt_max_steps=10
  ema=True lr_warmup_steps=200 lr=1e-4 global_batch_size=<8..16>`.

**Honest feasibility (important):** TTFT runs at *judge time* on the hidden
test set, so a locally-trained TTFT checkpoint is NOT the submission. The 4050's
role is **development**: tune TTFT configs + generate real candidate dumps for
the ensemble/selection layer WITHOUT spending Kaggle quota. Full-strength TRM
(4000 epochs, 128-aug, 4xL4 ~4h -> 10%) is beyond a 6GB card overnight; reduced
R&D runs (aug-8/32, ~100-300 epochs) land partial score but give real dumps.
Plan: (1) baseline eval of step_220708 (expect ~2.08%), (2) reduced TTFT, both
writing submission.json+votes.json for the ensemble work.

---

## Forum intel sweep — 2026-09-04 (discussion mined for edges)

**LB reality (revises our score expectation UP):**
- Public NVARC reproduction scores **~33.89%** on THIS year's LB ("the public
  33.89 notebook"); a faithful solo reproduction lands **~28-29%**. So a clean
  full reproduction ≈ **30-33%**, not last year's 24%. (thread 733930)
- BUT the LB leaders are FAR ahead: #1 team jumped **>70%** (70.42), CPMP's team
  (#2, NVARC authors) ~67-70%. "2nd team clearly moved beyond knob-fitting our
  last-year solution." (thread 724647). Gold requires beating ~70%.
- Adarsh (194th): "NVARC notebook is near-optimized. Almost zero low-hanging
  fruit. You need to get really lucky with seeds to get 33 with NVARC alone.
  Anything beyond needs enhancements more than hyperparams, or a completely
  different approach." => reproducing NVARC caps ~33%; ceiling-break needs a
  real edge. (thread 733930)

**Reproduction config that scores 28-29 (Koushik Rudra, 9th):**
  same model, **LoRA r=256 + rslora incl. embed/lm_head**, **DFS p>=0.2**,
  **1200s/puzzle**, **kgmon selection**. (thread 733930)
  => On the L4x4 submission env we can/should use r=256 (not our V100-forced
     r=64) and full 1200s/puzzle. Our local dumps UNDERSTATE the submission.

**Compute (submission env):**
- Submission runs on **L4x4 = 96GB** GPU memory (María Cruz, staff, 689054).
  bf16 full model + long seq + big LoRA + many augs all fit. H100 is ARC-AGI-3.
- Runtime budget ~**12h**; CPMP's full solution runs ~10h avg (max 10h30). They
  **time-gate after each puzzle** to avoid timeout. Occasional infra timeouts
  happen -> resubmit. Third-party runtime tracker:
  https://arc3.huikang.dev/leaderboard/?comp=arc2  (thread 738313)

**Models now fine-tunable (CPMP unlocked both):**
- sorokin/qwen3_4b_grids15_sft139  (ours, 4B)
- sorokin/qwen3_2b_grids15_sft141  (2B — smaller/faster; enables more augs/
  candidates per time budget, or a 2B+4B ensemble). No legal FT restriction;
  the "not fine-tunable" flag was just Kaggle's toggle, now off. (thread 735058)

**Data / the only documented path past 33%:**
- Continued-SFT on NEW synthetic data. THE TRAP (Ravindra, 147th): "my dataset
  is too easy for the model, so extra SFT isn't improving the harder
  arc-agi-2 tasks." => synthetic data must be HARD / filtered to what the model
  currently gets WRONG or low-confidence. Easy data = no gain. (thread 733930)
- Public generators: Russell Kirk `russcore/arc-generator-service` (450 linted
  generators; 1M tasks in ~45 min w/ multiprocessing). Also 2025 curriculum
  generator: arc-prize-2025/discussion/599277. (thread 737899)
- NVARC full source + writeup: github.com/1ytic/NVARC ;
  kaggle.com/competitions/arc-prize-2025/writeups/nvarc

**Strategic read for us:**
1. Our eval2 ~22-26% (single Qwen arm, V100-constrained) is consistent with a
   PARTIAL reproduction. A full 2-arm ensemble at r=256 / 1200s on L4x4 should
   reach the ~30-33% reproduction band. That's the realistic near-term target.
2. Our intended edge (cross-arm diversity + structural-invariant selection in
   select_two) must be A/B-benchmarked vs NVARC's "kgmon selection" on the same
   dumps to prove it adds points, not just difference.
3. The only evidenced route toward the 70% frontier is DIFFICULTY-FILTERED
   continued-SFT (generate hard tasks -> keep the ones the model fails ->
   SFT/TTFT on those). Expensive but that's where the headroom is.
