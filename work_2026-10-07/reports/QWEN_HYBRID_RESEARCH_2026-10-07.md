# NVARC + Qwen3.8-27B hybrid: research log, 2026-10-07

All measurements are on ARC-AGI-2 public eval2. "NVARC-failed" means NVARC's two attempts were both wrong, or it
produced no candidate at all (our V100 dumps: 33 solved, 82 failed, 57 blank out of 172 outputs).

## Throughput (rented Vast 4x L4, vLLM 0.27.1, Qwen3.8-27B-FP8, TP4, FP8 KV, TRITON_ATTN)

| Setup | Short context | ~32K context |
|---|---|---|
| MTP k=2, 24 parallel | 614 tok/s | **400 tok/s** |
| No speculation, 24 parallel | 419 | 270 |
| MTP k=2, 32 parallel | | 343 (KV 93% full, preemption) |
| MTP k=3, 24 parallel (by run phase) | 543 / 514 / 396 | k=2 at the same phases: 553 / 491 / 399. No gain. |

- Sustained in G2: 389 tok/s over an hour.
- **On Kaggle 4x L4:** 341 tok/s overall, 15.6 tok/s per sequence, about 372 tok/s at full load.

## Accuracy (single attempt, xhigh effort, forced commit at the cap)

- **G2, 45K cap, 98 NVARC-failed outputs: 26/98 = 26.5%.**
  - Without the forced commit only 13% are solved. That matches the forum's 8-14 for naive pure-Qwen notebooks.
  - Natural finishes: 16/25 correct (64%), averaging 33K tokens.
  - Forced commits: 9/72 correct (12%), but they use 79% of all tokens.
  - **By NVARC state:**

    | NVARC state | Qwen solves |
    |---|---|
    | No candidate | 7/39 = 18% |
    | Low-vote candidate | 19/59 = 32% |
    | ... exactly 1 vote | 8/17 = 47% |

    The gap holds in both prompt-size halves (<8K prompt: 20% vs 33%; >=8K: 17% vs 32%).
  - By solution size: grids over 400 cells 20%, smaller grids 30-33%.
- **G2c, 60K cap with saved traces, 48 outputs (36 not in G2), plus truncation replays.** Same traces, cut at
  each cap:

  | Cap | Solved | Avg tokens per output | Solves per 1M tokens |
  |---|---|---|---|
  | 24K | 6/48 (12.5%) | 25.5K | 4.9 |
  | 32K | 9/48 (19%) | 32.7K | 5.7 |
  | 40K | 9/48 (19%) | 39.5K | 4.8 |
  | 48K | 12/48 (25%) | 46.1K | 5.4 |
  | 55K | 12/47 (26%) | 50.5K | 5.1 |
  | 60K | 15/48 (31%) | 54.5K | 5.7 |

  - Solves per token are flat, while the solve rate per output rises with the cap.
  - Throughput is about 10% lower over the full-load hour when contexts run longer (60K cap, max-len 81920).

## Decisions

1. **Routing order (in v3 of the hybrid kernel).** NVARC low-vote candidates go first (fewest votes first), then
   no-candidate outputs, with the shortest prompt first inside each tier. Simulated on eval2 with 60 Qwen slots,
   expected solves rise from 11.7 to 20.4, about +2 LB points on the hidden set.
2. **Thinking cap (prepared for v4, not yet committed).** `--think-cap 61440`, with max-model-len kept at 65536
   (already tested on Kaggle). That gives about 55K effective for short prompts and about 45-50K for long ones.
   Expect roughly +5-10% Qwen solves (about +1 point). Commit and test it after the first hybrid LB score.
3. **NVARC cutoff stays at 330 minutes.** The model is flat at 47.6-49.6 expected solves out of 172 for any cutoff
   from 300 to 420 minutes; NVARC alone gets 33.
4. **MTP stays at k=2.**

## Kaggle environment fixes (all in `hybrid/build_hybrid.py`)

- **vLLM 0.27.1 needs Python 3.12 or newer** (`array.array[...]`), but the NVARC image runs 3.11. Fix: the
  bundle kernel `eeshsaxena/qwen38-vllm0271-py312` ships uv's standalone CPython 3.12.15 as a tarball plus cp312
  wheels. Offline venv install takes 166-229 s.
- **The unsloth utility-script directory is read-only.** Never `pip install` into the system Python; drop
  PYTHONPATH for the venv.
- **A kernel slug can get stuck failing at start** (empty log, ERROR within 30 s). Push the same notebook under a
  new slug.
- **CPU sessions can't attach the unsloth utility kernel.** Use short GPU runs to test the environment.

## Submissions

| Time (UTC) | What | Status |
|---|---|---|
| 10-07 10:34 | v3 (NVARC robustness + bounded pass B) | Pending |
| 10-08 00:03 | Hybrid `arc-agi2-hybrid-v4b` version 3 | Queued: scheduled task + in-session timer, both calling the duplicate-safe `hybrid/submit_hybrid.sh` |
