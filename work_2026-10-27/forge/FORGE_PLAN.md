# FORGE PLAN: research 2026-10-27 09:45-20:00 UTC and the shipping path to 11-01

Planner output of forge run wf_f31e13c3-f30. Inputs: 15 mined levers, 2 adversarial skeptics each, miner drop lists,
and the files cited inline (all paths relative to `work_2026-10-27/` unless they start with `work_`).
New file written by the planner: `forge/planner/expp_readout.py` (the G-P gate in code; selftest output
`forge/planner/expp_readout_selftest_output.txt`).

## 0. Bottom line

- **Two levers survive the skeptics.** `nvarc-rows8-dfs` was refuted by neither skeptic, only resized.
  `inline-commit-thinking-budget` was refuted by 1 of 2 and is fixable. The in-flight **v7.2 prefix caching (EXP-P)** is
  the third leg. Everything else is either dead or a zero-cost rider worth at most about 0.2.
- **Next candidate v7.3** = v7 + [PREFIX_CACHE if G-P] + [ROWS8 if G-R] + route r1 + [EOR-safe margins if PC] + logging.
  - Best branch (PC + rows8): central **+1.2 public pts**, range about -0.4 to +2.3.
  - Without rows8: about +0.75.
  - Probability-weighted over the EXP-P branches: about **+0.85**.
  - The top-100 line needs +1.39 over 34.72, so it is reachable but not likely.
- **Gating events today:**
  - EXP-P lands about 11:45-12:15 UTC; read it with `forge/planner/expp_readout.py`.
  - The rows8 bench lands about 13:30.
  - The TB functional test lands about 12:00.
  - S1 (the v7.3 submission) goes in about 15:30-16:30 UTC after its commit test.
- **The binding resource is Kaggle GPU quota, not slots.**
  - Quota is about 30 h/week and L4x4 bills 2x (`work_2026-10-24/gold/HANDOFF_GOLD.md` line 190).
  - Today's plan needs about 5.3 new quota h in branch P and about 10.3 in branch T.
  - **Eesh checks remaining quota and the reset time now.**
- **Final picks: Kaggle scores the better of the 2 selected submissions.**
  - Two healthy draws of the best config give E[max] of about mean + 0.93 (per-draw sd 1.65, HANDOFF line 329).
  - Best config + v7 gives at most that, and less once the config's edge d > 0.
  - So plan for **2 healthy draws of the final candidate**. Use v7 (34.72) as a pick only as a hedge against a
    correlated failure.

## 1. Conversions used (no new ones)

| Id | Conversion | Source |
|---|---|---|
| C1 | 1 tb3 sim solve (both halves) = 0.31 pts, x0.6 haircut on deltas = **0.19 pts** | tb5 calibration 24.82 + 0.31 x 30.7 = 34.34 vs LB 34.72 (`forge/time-budget/tb5_joint_tswitch_output.txt`); haircut rule `work_2026-10-23/ENDGAME_ADDENDUM_R2_2026-10-23.md` line 7 |
| C2 | +10% Qwen tokens = **+0.28 pts** (0.20-0.38) | `forge/engine-layout/el7_output.txt` (lambda 2.3-4.5 per 1M x 0.31) |
| C3 | 1 w-solve per half = **0.607 pts** (ro4 PTS = 100/120 x ALPHA 0.728) | `forge/routing-order/ro4_sim`, `forge/verify/routing-order-skeptic/v3_operating_points_output.txt` |
| C4 | NVARC speed-up k: bm4 E(k) at S420 x0.6, cross-checked with the gold-plan NVARC slope of 0.0075 pts/min | `forge/nvarc-stage/n5_output.txt`, `forge/verify/rows8/v2_points_output.txt` |

The task default (0.3-0.8 pts per hidden solve) is used only as a sanity bound.

## 2. Ranked table of surviving levers

"Surviving" means it ships, or it gets a decisive test. All gains are corrected, in public LB points.

| # | Lever | What ships | Corrected gain (central, range) | Confidence | Decisive experiment (where, cost, runtime, gate) | Ship effort |
|---|---|---|---|---|---|---|
| 1 | **nvarc-rows8-dfs** | `ROWS8=1`: 8 views per turbo-DFS batch when lane ctx <= 3,600; window = min(135 s x rows, 1740 - spend) | **+0.45** (+0.1..+0.8). Merged calls are T_A + T_D - L, not max (`forge/verify/rows8/v1_tree_zip_output.txt`): DFS x0.70-0.82, k 1.10-1.18 | Medium. P(G-R pass) about 0.6. Sign >= 0 unless c8/c4 > 1.40, because calls can never rise | **R0:** public NVARC telemetry fetch, $0, 5 min (gate c8/c4). **R2:** Kaggle 4xL4 paired bench, 8 tasks, about 50 min wall, about 1.7 quota h. **G-R** (section 3) | About 40 lines in cell 5 (arc_solver.py) + unit test; OOM split; per-task try/except; `ROWS8=0` stays byte-identical to v7 |
| 2 | *(in flight)* **v7.2 prefix caching (EXP-P)** | `PREFIX_CACHE=1`, **without** FP8CFG (EXP-F v2 showed no gain: 391.3 / 391.1 / 387.7 tok/s) | **+0.45** (-0.3..+0.8). tb3: +2.65 +- 0.18 solves = +0.50 (C1). el9: +13.3..17.6% gen tokens at real caps = +0.37..0.49 (C2) | Medium. The bench-to-real mapping is disputed (0.45x bench vs bench minus 40). Align+MTP race #53912 (fix #50729 not in 0.27.1) | EXP-P (running), then `expp_readout.py` = **G-P**. Garbage is checked in G-C, because bench_pc.py records no texts | Prebuilt (`v72_build/`); rebuild without FP8CFG |
| 3 | **inline-commit-thinking-budget** (TB) | `INLINE_COMMIT=1`: per-request `thinking_token_budget` + `--reasoning-config`. Uses the FIXED holder, which forces every phrase position. Runtime guard falls back per request to two-stage | **Branch T:** +0.5 if it works (sk2: +21..27% gen tokens vs v7 = +0.42..+1.03), EV about +0.3. **Branch P:** sim-only increment +0.16..+0.49 over v7.2, so it is parked | Low-medium. The as-specified holder is broken under MTP k=2: 0-65/96 phrases exact (`forge/verify/tb_skeptic/tb_spec_sim_output.txt`); FIXED gives 96/96 (`tb_spec_fix_output.txt`) | **G-TB0:** CPU, now. **G-TB1:** rental, about 45 min, about $1.3. **G-TB2:** Kaggle EXP-TB, about 80 min, 2.6 quota h, branch T only | About 50 lines + the 26 KB patched holder (sha-checked install) + guard; plain-restart fallback |
| 4 | **eor-retune, safe subset** (absorbs sweep-margin-with-prefix-cache) | Rerun mode only, after the guard: sweep 12 -> 6 min, admit 20 -> 10 min, cap factor **kept at 0.85**. Guard: >= 6 forced commits, median commit TTFT <= 15 s, prefix cache still on | **+0.08** (+0.04..+0.12). eor1: +0.381 +- 0.047 sim solves with 0 swept and 0 lost (`forge/verify/eor-retune/eor1_decompose_output.txt`). Branch P only | Medium-high on sign, small on size. The f1.0 part (+0.27 solves) depends on the untested sweep-under-saturation path, so it is left out | None separately. Log checks in G-C ('EOR on' or 'EOR off', TTFT values) | About 30 lines + mock-server test |
| 5 | **v0-single-test-first + cand-big-last** as route `r1` (long-single-test only inside r1) | `--route-order r1` (`forge/routing-order/route_patch.py`) | **Branch P: +0.2** (0..+0.6). V0WL SMOOTH +0.23..+0.42 at PC+EOR (+6 past the candidate tier per half), x0.6. **Branch T/N: +0.1** (the B part, cbl2 +0.15..0.20 at v7 speed; V0WL = 0 there) | Low-medium. The long group is n = 5, post hoc. B ratio estimate 0.44-0.50, break-even 0.71-0.77 | None affordable. Offline: order `v7` reproduces route() byte for byte. G-C: same routed count as v7 | About 12 lines + test; a per-output try/except falls back to the v7 key |
| 6 | **warm-compile-cache** (optional) | `qwen_cc.tar` from a builder kernel, final freeze only | **+0.05** (0..+0.07) | High that it is small | Builder (0.6 quota h) + the freeze commit. Gate: 'Directly load AOT compilation' for backbone AND eagle_head, ready <= 2.5 min, KV **accepted** at about 1,277,146 (not 'unchanged') | About 15 lines. Only after the flags freeze; skip if not built by 10-30 |
| 7 | **spec-verify-attn-3d** (cheap test #1, section 6) | Nothing unless G-S passes | EV **+0.05**; +0.2..+0.27 if it passes | Low. The Kaggle KV term is 32-35% of a step (`forge/verify/spec3d/v2_out.txt`; skeptic sk2) | Probe kernel, 1 L4, about 15 min, then G-S. Engine A/B only after a pass | About 40 lines, v7.4 only |
| 8 | **nccl-p2p-probe** (cheap test #2, section 6) | Env via the existing `--server-env` | EV **+0.04** | Low. Bus IDs 00:03.0-00:06.0 (flat virtual root bus) | Same probe kernel, about 5 min, then G-N | 0 lines |

**Dead: no more work on these (each was refuted with data, not opinion).**

| Lever | Why it is dead |
|---|---|
| grace-extension-at-cap | Counting bug: missing replay baselines were scored as wrong. Real gain is +1 in 59 units. The flag is not selective: flagged 0.069 vs unflagged 0.050 per unit, and 0/6 vs 3/27 at 55K. Net central about -0.2..+0.1 (`forge/verify/grace/`, `forge/skeptic-grace/`) |
| sweep-margin-with-prefix-cache | Subsumed by #4. Its 60 s wall-time guard never fires: a cached commit still decodes about 1.4K tokens = 69-130 s (`forge/skeptic-sweep-margin/sk1_output.txt`) |
| expp-real-cap-readout | Its 0.3x rule is miscalibrated. Its cold warmup-0 / 3000 s A/B sees 0 forced commits (first commit at about 61-69 min). Replaced by `forge/planner/expp_readout.py` |
| long-single-test-first (r2) | r2 - r1 is about +0.13 (`forge/verify/long-single-skeptic/ls5_expect_output.txt`). The 14K cut was post hoc; external easiness Spearman +0.005. Kept only as the head of the no-candidate tier inside r1 |
| v3plus-natural-only-tail | Positive only at >= +65% Qwen throughput. EXP-P real caps reach +4..18% (`forge/verify/v3plus_nat_tail/vt1_recheck_output.txt`) |
| int4-awq-c32 | At C32 the per-stream headroom is 46.2K, against v7's 51.3K, which already blocks in EXP-T. Block-unit demand reaches p99 107% of the pool. Both sims put it below v7 (`forge/skeptic-int4-awq-c32/sk1..sk3`). Accuracy is unmeasurable in time |
| half-cost-nvarc-buys-qwen-time | T260 needs q >= 0.957, but the Kaggle coverage bound is already q <= 0.898-0.913 (`forge/verify/half-cost-skeptic/hc2_output.txt`). The T420 variant rests on 7 tail outputs and an unmeasured TTT-64 loss, and one paired run measures q only to +-0.11 |

## 3. Pre-registered gates (fixed now, before any result)

**G-P: EXP-P -> v7.2.** Run `python forge/planner/expp_readout.py exp_p_kaggle/out/<dir with bench_pc.jsonl + server_*.log>`.

The script measures:
- the bench headline;
- the pure-decode step penalty p (10 s rows with prompt 0, waiting 0, running >= 20; trimmed medians; identical-arm
  noise on the EXP-F v2 logs is 0.1-1.3%);
- MTP acceptance;
- the 'Maximum concurrency' line.

It then projects the real-cap gain as real = (1 - p) / (1 - s x hit) - 1 - k_align, where:
- s = 0.155 / 0.17 / 0.183, the re-prefill share (`forge/verify/tb_skeptic/reprefill_c_sens_output.txt`);
- k_align = 1 / 5 / 9%, the extra 12-vs-9 GDN blocks per stream.

Outcomes:
- **SHIP v7.2 path (branch P):** all of these hold:
  - 0 errors in ON;
  - stage2_cached_frac >= 0.90;
  - ON beats BOTH OFF arms by >= +15% on gen tok/s AND outputs/h;
  - the central projection (s 0.17, k 5%) is >= +5%, which roughly means p <= 0.08.
  If p cannot be measured, the bench gain must be >= +35% instead.
- **TB TRIGGER (branch T), v7.2 not shipped:** any of these:
  - errors > 0, or the ON server does not start;
  - cached < 0.90;
  - bench gain >= +15% but central projection < +5%, meaning the no-async/align penalty would eat the real-cap gain.
    TB keeps async scheduling on and needs no align.
- **NO-GO for both (branch N):** cached >= 0.90 and bench gain < +15%. The re-prefill cost model itself is wrong, so TB
  is dropped too.
- Sanity check: ON should show about 14.3x max concurrency. 15.0x means align is not active, so recheck the flags.

**G-R: rows8.**
- **R0** ($0): parse the public NVARC forks' telemetry.jsonl (rows, ctx, dt, steps, ms/step).
  - c8/c4 = 8-row ms/step divided by 4-row ms/step at matched ctx <= 3.6K.
  - **Drop rows8 without a bench if c8/c4 > 1.20.** At m = 0.575 spine share, that alone gives a DFS ratio >= 0.855.
  - If c8/c4 <= 1.20, run R2.
- **R2 gate**, all of:
  - summed DFS-seconds ratio (2x8 / 4x4) **<= 0.82**;
  - per-call c8/c4 <= 1.15 on confident batches;
  - kgmon top-2 identical on >= 90% of outputs, with any differences only at near-ties;
  - 0 OOM and 0 exceptions;
  - peak memory <= 20 GB.
- **Booking:** +0.45 if the ratio is <= 0.75, +0.25 if it is 0.75-0.82, and drop rows8 if it is > 0.82.
- Why the cut is 0.82 and not the skeptics' 0.78: rows8 is exact up to bf16 numerics and its call count cannot rise.
  The remaining risk is implementation robustness, which R2 and G-C check. At 0.82 the gold-plan slope still gives
  about +0.30 (43 extra NVARC-min).

**G-TB0 (CPU):**
- Fold the `Fixed` class of `forge/verify/tb_skeptic/tb_spec_fix.py` into
  `forge/outside-in/thinking_budget_state_patched.py`.
- Extend `forge/outside-in/tb_patch_test.py` with:
  - num_spec_tokens = 2;
  - a natural `</think>` before the budget;
  - preempt/re-add (sync_batch removed + added);
  - row reuse.
- Pass: 96/96 exact, 0 exceptions, and the sha256 of the installed v0.27.1 file matches.

**G-TB1 (rental, TP1, v7 flags + MTP k=2):**
- Prompts: 48 G2c prompts at budget 4,096 + answer 2,048, C24.
- Arms:
  - A: two-stage, no budget;
  - B: TB phrase;
  - C: TB `</think>`-only;
  - D: B with `--num-gpu-blocks-override` set so that preemption happens.
- Pass, all of:
  - B and D: phrase exact at the budget in >= 47/48 forced outputs;
  - `</think>` missing in 0;
  - 0 engine errors;
  - pure-decode tok/s of B >= 0.97 x A (output-token tracking cost);
  - B parse rate >= A's minus 2.

**G-TB2 (Kaggle, branch T only):** `forge/outside-in/bench_tb.py`.
- Arms: OFF / TB-phrase / OFF_2, plus a `</think>`-only arm if quota allows.
- Settings: C24, cap 12,288, answer 2,048, 600 s warm-up, 1,500 s window.
- Pass, all of:
  - outputs/h >= +15% over both OFF arms (sim +36-40%);
  - phrase exact at the budget in >= 99% of forced records;
  - no phrase 4-grams outside budget positions (cross-row contamination);
  - 0 errors and 0 garbage;
  - forced-commit parse rate within 2 of OFF.

**G-S (spec3d microbench):**
- First switch the bench to vLLM's real KV cache layout and add a teacher-forced fp32 reference.
- Pass: patched/stock attention time **<= 0.60 at both 39K and 60K**, max|d| <= 3e-2, no NaN.
- Only then run the engine A/B: stock / patched / stock, bench_multi C24, 32K pad, 720 s warm-up, 300 s window.
  - Ship as v7.4 if >= +10% gen tok/s over both stock arms and acceptance is within +-0.02.
  - The greedy-identity gate is dropped: split-KV changes the reduction order.
- Otherwise close it.

**G-N (NCCL):**
- First add a rank-dependent all-reduce correctness assert.
- Close for good if `can_device_access_peer` is all 0 and NCCL says 'via SHM'.
- Close also if no variant cuts the 737 KB all-reduce by >= 30% AND the 7/21 MB all-reduces plus the 35.8 MB logits
  gather by >= 40%.
- Otherwise run an OFF/ON/OFF commit-loop A/B and ship at >= +7%.

**G-C: commit test of any v7.x.** Run `work_2026-10-27/v8_tests/v8_commit_readout.py` plus these checks:
- **Run:** completes; submission.json valid; pass-A-only NVARC score 3.0 as in v4-v7.
- **ROWS8:** 36a08778 DFS <= 680 s (0.82 x 832) and total < 1,000 s; the other 3 tasks within +-10% of v7.
- **Qwen:**
  - PROBE_STAGE2 OK and 24/24 parsed;
  - routed count equal to v7's, with 0 route() exceptions;
  - **garbage 0** ('!' x 32 or an empty stage-2) in qwen_records;
  - no 'sweep timed out';
  - hybrid >= NVARC-only.
- **PC:**
  - '14.3x' in the server log;
  - median commit TTFT <= 15 s;
  - plain-restart fallback not triggered.
- **TB:** the phrase is at the budget in every forced record.

**G-H: health of a scored draw.**
- Public >= 31.0 counts as healthy. The v7 family drew 34.44 and 34.72; with a rerun sd of 1.65-2.2, 31.0 is about
  2 sd below.
- Below 31.0, treat the draw as broken until explained, and never pick it.
- LB deltas are never used to adopt or reject a lever: resubmit noise is +-2-2.5.

## 4. Execution schedule, 2026-10-27 (UTC)

Resources: CPU agents (instant), Kaggle slots A and B (2 concurrent), the Vast rental (instance 57859829, stopped,
$12.9, guard stops it after 20:00 UTC), and Eesh (approvals, Kaggle CLI).

**Work packages to start NOW, in parallel:**
- **WP-A, rows8 (about 2.5 h, critical path):**
  - Add `ROWS8` to `work_2026-10-07/hybrid/build_hybrid.py`. Default 0 must give a notebook sha identical to the v7
    build.
  - Patch cell 5 per the lever spec: `length_batches` chunks of 8 when ctx <= 3600, the window argument, OOM split, and
    a per-task try/except.
  - Write a unit test of the batching on fake tokenized views.
  - Write a bench kernel builder under `forge/nvarc-stage/kaggle_bench/`:
    - clone notebook cells 1-6 (extracted copies: `forge/verify/rows8/cell5_arc_solver.py`, `cell6_starter.py`);
    - add a model-call counter in turbo_dfs;
    - per task: TTT once, then decode the same 16 views as 4x4 and as 2x8, with ABBA order across tasks;
    - log (rows, ctx, calls, s) per batch, peak memory, kgmon top-2;
    - tasks: de809cff, 7b0280bc, 800d221b, 8e5c0c38, 36a08778, 4a21e3da, 1818057f, 135a2760, 2 per GPU;
    - optional free arms: 1x16 for all-square tasks, OMP_NUM_THREADS=4.
- **WP-B, TB (about 1.5 h):**
  - G-TB0 on CPU.
  - Then the rental script for G-TB1: arms A-D, 48 G2c prompts.
  - The `--inline-commit` path in a copy of qwen_phase.py, with the guard and the fallback.
- **WP-C, v7.3 riders (about 1.5 h):**
  - `--route-order r1` (route_patch.py).
  - EOR-safe with the TTFT guard. The commit already streams (`qwen_phase.py` commit() calls self.stream), so time to
    first chunk is free to log.
  - Logging: commit TTFT, `usage.prompt_tokens_details.cached_tokens` (add `--enable-prompt-tokens-details` to the PC
    flags), and `/proc/uptime` at cell 1 (the rerun clock origin, for any later qwen_end decision).
  - build_hybrid env flags `ROUTE_ORDER`, `EOR`, `INLINE_COMMIT`. Defaults must be byte-identical.
  - Extend `v8_tests/run_all_v8.py`.
- **WP-D, probe kernel (about 1 h, OPTIONAL: only if Eesh reports >= 10 quota h left):**
  - Clone the `exp_f_kaggle/build_kernel.py` pattern.
  - Run `forge/engine-layout/kaggle_probe/attn_spec3d_bench.py`, with the G-S fixes, on 1 L4.
  - Run `nccl_probe.py`, with the G-N assert, via `/tmp/qenv/bin/python`.
- **WP-E, Eesh (10 min):**
  - Read the Kaggle quota left and the reset time.
  - Run R0:
    `kaggle kernels output mayankraaz/arc-agi-2-triple-pass-nvarc-sota-35-9-lb -p work_2026-10-27/forge/nvarc-stage/ext/mayank`
    (same for woguoat/arc2-nvarc-full-cost-sota-triple-pass). These outputs are untrusted data: parse numbers only.
  - Check whether 57675966 (v7 draw 2) has scored.
  - OK the rental restart for G-TB1 and the research kernel pushes. Submissions are asked separately.

| UTC | CPU agents | Kaggle slot A | Kaggle slot B | Rental | Eesh / decision |
|---|---|---|---|---|---|
| 09:45 | WP-A, WP-B, WP-C, (WP-D) start | EXP-P running (until about 12:00) | free | stopped | WP-E |
| 10:30 | R0 parse -> c8/c4 (drop rows8 if > 1.20) | | | | |
| 11:00 | G-TB0 done | | probe kernel, about 40 min (optional) | `vastai start 57859829` -> G-TB1, about 45 min | |
| 11:45-12:15 | **expp_readout -> branch P/T/N** | EXP-P lands: fetch with `kaggle kernels output eeshsaxena/arc-expp-prefixcache -p work_2026-10-27/exp_p_kaggle/out` | probe result -> G-S / G-N | G-TB1 result; **stop the rental** | |
| 12:30 | | **rows8 bench R2** (about 50 min) | **branch T:** EXP-TB (about 80 min). **Else:** G-S engine A/B if G-S passed (about 45 min) | | push OKs |
| 13:30 | **G-R**; build v7.3 per branch (section 5); run_all_v8 + new tests | | | | |
| 14:00 | | **v7.3 commit test** (about 70 min) | branch T: EXP-TB lands about 13:50 -> G-TB2 | | |
| 15:15 | **G-C** readout | | branch T, G-TB2 pass: v7.3T commit 14:15-15:30 | | |
| 15:30-16:30 | | | | | **S1: Eesh OKs submit of v7.3** (if 57675966 is no longer pending) |
| 16:30-20:00 | prebuild fallbacks (section 5); HANDOFF.md rewrite; prepare WP-F (replay kernel, not run); prepare the warm-cache builder (not run) | free / G-S A/B | free | idle | |

Timing rule: **S1 does not wait for any lever that has not passed its gate by 15:00 UTC.** A late lever goes into v7.4
(S2). If EXP-P has not landed by 13:00, push the rows8 bench anyway.

**WP-F (optional, only after the weekly quota reset and only if the final pick is in doubt).** A
deterministic-length real-cap replay:
- 48 G2c traces;
- each request forced to its saved stage-1 and stage-2 token counts with `min_tokens` = `max_tokens`;
- synchronized start at C24 and 61,440 caps;
- arms v7 vs the shipped engine config;
- at the end, cancel all in flight and re-commit (this tests the sweep path under saturated KV).

The token workload is identical across arms, so the makespan difference is pure engine, with no sampling noise.
That removes the ~28% per-pair sd of a free-running A/B. Cost: about 5.5 h wall, about 11 quota h. It is the only
real-cap check of PC/TB we can afford, and it is for the final pick, not for S1.

## 5. How the levers stack, the fallback, and the shipping path

| Branch (from G-P) | P(branch) | v7.3 = S1 candidate | Booked gain (central) | Fallback (one step back -> floor) |
|---|---|---|---|---|
| **P** (ship v7.2) | about 0.6 | v7 + PREFIX_CACHE=1 (no FP8CFG) + EOR-safe (guarded) + route r1 + ROWS8 (if G-R) + logging | +0.45 + 0.08 + 0.2 + 0.45 = **+1.2**; +0.75 without rows8 | v7.2 + r1 (no EOR, no ROWS8) -> v7 |
| **T** (TB trigger) | about 0.3 | v7 + r1 + ROWS8 (if G-R) + INLINE_COMMIT (if G-TB2 passes by 15:00; else TB goes in S2) + logging; v7 margins kept | +0.5 (TB) + 0.45 + 0.1 = **+1.05** if both pass | v7R = v7 + r1 + ROWS8 -> v7 |
| **N** (no-go) | about 0.1 | v7R = v7 + r1 + ROWS8 (if G-R) + logging | **+0.55** | v7 + r1 -> v7 |

Probability-weighted expected gain: about **+0.85**.

Build commands, run from `work_2026-10-07/hybrid/` (new flags from WP-A/WP-C):
- Branch P: `PREFIX_CACHE=1 EOR=1 ROUTE_ORDER=r1 ROWS8=1 T_SWITCH_MIN=420 MAX_BATCHED=0 python build_hybrid.py`
- Branch T: `INLINE_COMMIT=1 ROUTE_ORDER=r1 ROWS8=1 T_SWITCH_MIN=420 MAX_BATCHED=0 python build_hybrid.py`

Copy each build to `work_2026-10-27/v73_build/`. Prebuild the fallbacks the same evening into `v73fb_build/`.

**Fixed parameters:**
- **T_SWITCH stays 420 with rows8.** tb5 is flat within about 0.4 over 360-480 for every engine, and the gain stays
  attributable in the commit log.
- **qwen_end stays 12 h - 20 min.**

**Slot plan.** About 5 scored slots, one pending at a time, 19-21 h turnaround. Ask Eesh before every submission.

| Slot | When (UTC) | What | Condition |
|---|---|---|---|
| S1 | 10-27 15:30-16:30 | v7.3 (branch) | G-C pass; 57675966 has landed |
| S2 | 10-28, when S1 lands (about 11:00-13:00) | **v7.4** = v7.3 + a lever that passed after S1 (TB in branch T; spec3d if G-S + A/B pass; rows8 if it missed S1), after its own commit test. Otherwise **v7.3 draw 2** | S1 healthy (G-H). If S1 is unhealthy: diagnose from the logs and submit the fallback |
| S3 | 10-29 | 2nd draw of the leading candidate (needed for max-of-2) | |
| S4 | 10-30 | Freeze variant with the warm cache, only if built and commit-tested by 10-30. Otherwise another draw of the leader | No new component after **10-31 00:00 UTC** |
| S5 | 10-31 / 11-01 | Reserve: re-run of the leader after an infra failure; otherwise a draw | |
| Picks | 11-02 | The 2 submissions with the highest **offline** EV among healthy draws. Prefer 2 draws of the leader. v7 (57592836, 34.72) is a pick only if the leader has a single healthy draw or shows a failure signal | Never chosen by public score |

## 6. Refuted levers that deserve a cheap test anyway (2)

Both run in ONE probe kernel (WP-D): about 40 min wall, about 1.2 quota h, no slot. Run it only if quota >= 10 h.

1. **spec-verify-attn-3d.**
   - Refuted on Kaggle step-slope data: the KV term is 6.6-7.3 ms/GB, 32-35% of a 24 x 39K step, not 56%.
   - The decisive physical quantity was never measured on an L4: the bandwidth the split-KV 3D path reaches, against
     156 GB/s per pass-equivalent today. The only measured 3D rate (142 GB/s) is from a different GPU.
   - A 15-min microbench settles it. The kill gate is tightened to <= 0.60 (G-S), with the expected outcome 0.64-1.1.
   - The upside if it passes is +0.2..+0.27, and it compounds with PC and rows8.
2. **nccl-p2p-probe.**
   - Refuted on an assumption, not a measurement: "no P2P inside the GCP VM", inferred from bus IDs.
   - 5 min with a correctness assert closes the P2P question for good. Upside +0.1..+0.28 with P(P2P usable) 0.15-0.3.

Not chosen, with reasons:
- **half-cost-nvarc:** the q bound is already measured from Kaggle data (hc2: <= 0.91), and the T420 variant's TTT-64
  loss cannot be measured before 11-02.
- **eor f1.0:** its sweep-under-saturation test needs >= 70 min of saturated KV; it is folded into optional WP-F.
- **grace:** refuted by a bookkeeping bug, not a weak argument.
- **int4-awq-c32:** refuted by block accounting.
- **long-first r2 matched control:** about 2.5 h of rental for <= +0.13.

## 7. Budget

- **Kaggle quota (2x billing):**
  - EXP-P: about 4 h, already committed.
  - Today, branch P: rows8 bench 1.7 + v7.3 commit 2.4 + probe 1.2 (optional) = **5.3 new** (4.1 without the probe).
  - Branch T adds EXP-TB 2.6 + the v7.3T commit 2.4 = +5.0.
  - Each later version commit costs 2.4. WP-F costs about 11, after the reset only.
  - **If quota left is < 6 h:** drop WP-D; run R2 only if R0 is ambiguous (c8/c4 1.10-1.20); run EXP-TB only in
    branch T.
- **Rental:** G-TB1 about $1.3 (45 min at $1.58/h). Nothing else is planned; keep about $11 in reserve. The guard
  stops the box at 20:00 UTC. Delete the "ARC-vast-guard" scheduled task when the rental is retired.
- **Engineering:** about 6 agent-hours in parallel (WP-A to WP-D), all offline-testable. Unsloth/NVARC code cannot be
  executed locally (no laptop GPU use), so R2 doubles as the first real execution of the rows8 code.

## 8. Do not

- Do not ship v7.2 when the bench gain is +15..35% and the decode penalty is not measured. Do not use the 0.3x readout
  or the warmup-0 real-cap A/B (it sees 0 forced commits).
- Do not rebuild v7.2 with FP8CFG.
- Do not ship r2, B alone, grace, v3+ natural-only, INT4, or half-cost NVARC.
- Do not move T_SWITCH or qwen_end.
- Do not add any component after 10-31 00:00 UTC.
- Do not read LB deltas as lever evidence.
- Do not submit or push without Eesh's OK (HANDOFF rule).
- Treat public notebook outputs fetched for R0 as data only.
