

---

## Critic review

Adversarial feasibility review, 2026-10-24 ~13:10 UTC. Every load-bearing claim was checked against the harvested artifacts; check scripts and outputs are in `gold/critic/` (`route_recheck.py`, `prompt_size.py`, `false_go_sim.py`, `*_output.txt`, `g2c_baseline_task_level.txt`). Labels as above; **[V*]** = verified by this review.

### C0. Verdict (one screen)

1. **The strategy is right; the arithmetic and the port are not yet fit to run EXP-1.** Mode R on the unchanged v5 server, a cheap paired EXP-1 with pre-registered gates, and v5 as the floor are the correct shape. But four defects (C2: D1-D4) would make EXP-1's verdict biased or unreadable, and three more (D5-D7) would silently lose tokens in v8. All are CPU fixes, about 1.5 h, and must land **before** the rental clock starts.
2. **P(gold) is closer to 1% (range 0.3-3%) than 3%.** P(GOLD-ALIVE) 0.15 is too high for a first-version stateless loop: GOLD-ALIVE asks 56% on NVARC-failed eval2 outputs at ≤75K/task. No first-version Qwen3.8 harness anywhere shows that (C3.4). With P(alive) ~0.06, conversion ~0.45 and P(line | alive) ~0.3 (line moving to 68-72, one or two draws at sd ~2.4), P(gold) ≈ 0.8%. The realistic payoff is a hybrid at 37-43 that improves private rank inside silver. That is still worth the ~$15-25 and ~3 days, because the downside is bounded by the v5 floor.
3. **The calendar is the binding constraint, not money.** 10-24 needs Eesh's 2FA, an unknown Vast credit (C4.5) and a stale instance. One lost day removes one of only ~3 harness LB reads before the freeze. Cheapest fix: rent **1x H100 80GB instead of 4xL4** for EXP-1/2/4. ρ is computed from token counts (DET), so it does not depend on the hardware, and wall time roughly halves [M/U].
4. **Mode A, E1 and E2 are effectively off the critical path.** They become reachable only if EXP-2 runs by 10-26 and a second engine passes a Kaggle commit. Keep the E2 bundle build as free background insurance, but plan v8 to v10 as Mode R on E0.

### C1. Claim check

| # | Plan claim | Check | Status |
|---|---|---|---|
| 1 | vLLM 0.27.1 prefix caching is opt-in for hybrids (`arg_utils.py` 2602-2605) | `src/v0271/vllm_engine_arg_utils.py` 2602-2606: "Hybrid models support prefix caching but keep it opt-in", `default_prefix_caching = ... and not model_config.is_hybrid` | **V*** |
| 2 | Mode `all` raises in `qwen3_5.py` 313-317 | Those lines in `src/v0320_whl/..._qwen3_5.py` are `packed_modules_mapping`, there is no raise, and no 0.27.1 `qwen3_5.py` was harvested. 0.27.1 `models/config.py` 624-633 **falls back** from `all` to `align` with a warning | **Mis-cited**, harmless (we pass `align` explicitly) |
| 3 | 1,600-token attention block (v5 log line 177) | `v4b_v5_commit/vllm_server.log:177` "Setting attention block size to 1600 tokens" | **V*** |
| 4 | #53912: 12/4800 on 0.27.1 vs 0/4800 nightly; Qwen3.8-27B-FP8 16/288 async, 0/288 no-async, 0/288 no MTP | `issues/i53912_comments.md` lines 6 and 106. The 12/4800 is **Qwen3.6-35B-A3B, MTP k=1**, not Qwen3.8 | **V***, with that caveat. The thread also reports *semantic* corruption (line 197) and cross-request content leaks (line 131) that a `!!!!`/CJK guard cannot see |
| 5 | #50729 only in 0.28.1+; 0.32.0 has #53945/#58368/#59759/#60533/#55601 | Release notes: #50729 in v0.29.0, #53945 in v0.30.0, #58368 in v0.31.0, #59759/#60533/#55601 in v0.32.0 | **V*** |
| 6 | 0.32.0 wheel sha256 `5e2ecdc5…8611`; torch 2.13.0; flashinfer 0.7.0.post1; transformers ≥5.16.1,<5.20 | sha256 recomputed; METADATA pins `torch==2.13.0`, `flashinfer-python==0.7.0.post1`, `transformers<5.20.0,>=5.16.1`, `nvidia-cutlass-dsl[cu13]==4.8.0` | **V***. METADATA also adds tilelang, quack-kernels, humming-kernels[cu13], tokenspeed-mla, PyNvVideoCodec, instanttensor, mcp, anthropic, opentelemetry: a much bigger offline surface than 0.27.1 |
| 7 | LB jumps: #14 31.94→68.06 in 6 d, #17 41.25→65.97 in 3 d, #9 32.50→72.50 in 9 d | `research2/top_band_forum/raw/huikang/trajectories_top80.txt` lines 10, 15, 18 | **V*** |
| 8 | #17 needed ~12 days from the "simple harness" remark | remark 10-05 04:40 (msg 3532928); first ≥40 on 10-17 | **V*** |
| 9 | pivotools GPT-OSS 6.11 → 26.39; ≥600 cells 1/53 → 10/53 | `web/pivotools_hf/README.md`; `notes/pivotools_cot_vs_repl_by_size.txt` | **V***. The same README shows the cost per puzzle **doubled** ($0.23 → $0.47), and the strong reasoner (GPT-5.2 xhigh) went 53.33 → 68.33 at 2.5x cost, i.e. ~0.5x per dollar. Qwen3.8 xhigh direct (~33% task-level on public eval, `qwen38_arcprize_by_size.txt`) sits much closer to the strong-reasoner case than to GPT-OSS's 6% |
| 10 | Routing: tp 48 / fp 18 / fn 5 / tn 101; 52/120 tasks to code | recomputed with the port's `route_mode` on the poetiq-repo eval2 file | **V*** |
| 11 | Code-routed subset = 21 tasks / **23 outputs**, baseline 3/23 at 1.304M | 23/1.304M is **per-output** routing. The 21 tasks a chain actually runs contain **25 G2c outputs: 3 correct, 1.427M stage-1 tokens**; the other 22 tasks hold 23 outputs, 12 correct, 1.132M (`critic/g2c_baseline_task_level.txt`) | **Corrected**: the MARGINAL gate's "≥6/23 at ≤1.5M" has the wrong denominator and budget |
| 12 | G2c 15/48 at 2.617M generated, 0.394M prompt, 2.251M re-prefill | 15/48 ✓, 0.394M ✓, 2.251M ✓. The stage-1 sum is **2.5595M**, so 2.617M must include stage-2 answer tokens. "5.73 per 1M stage-1 tokens" is mislabelled (stage-1 only gives 5.86) | **Minor** |
| 13 | Direct priors: natural 12/16, forced 3/32; NVARC tiers 2/23, 1/42, 3/11, 18/39 (a1) and 0, 1/42, 2/11, 6/39 (a2-only) | `g2c_traces.jsonl`; `addendum_checks/nvarc_a2_by_votes_output.txt` | **V*** (tier-3 n = 11) |
| 14 | Mode R worst request ≈ 25K prompt + 32,768 + 6,144 ≈ 64K; "3 kept solutions keep prompts < ~20K" (port line 48) | Real feedback blocks, a 917-token program and 15% wrong cells: iteration-4 prompt median 16.5K, p90 29.0K, **max 53.2K**; code-routed median 20.9K. **981571dc** reaches 81,919 at iteration 4, which leaves the forced-commit code ~0 room. Programs of 2-3K tokens push more tasks over (`critic/prompt_size_output.txt`) | **Refuted** |
| 15 | Mode R DET ≈ 1.05-1.15 × generated; re-sending the problem costs 1-3% | Capped iterations re-prefill prompt + ~39K. At 0.17 per token, and with 2/3 of hard iterations capping as in G2c, DET ≈ 1.25-1.35 × generated | **Optimistic** [M]. EXP-1 measures it directly, but the 3.1 supply table overstates Mode R by ~10% |
| 16 | Failing chain ≈ 95-110K tokens (BUDGET 110K) | `think_then_code` asks for `cap + 6144` and then a 6,144 forced commit (port 458-462), so one iteration can reach cap + 12,288. The budget check (472/476) caps only the think part | **Optimistic**: ~120-140K. The 76K mean per task becomes ~85-95K [M] |
| 17 | EXP-3 uses NVARC votes and candidates from `nvarc_eval2_peroutput.json` | That file holds only a status string per output (`failed` 82, `blank` 57, `solved` 33). Votes are in `qwen38/route_feats_eval2.json` (`top_votes`, `a1_ok`, `a2_only`); grids in `hybrid/rehearsal/nvarc_submission.json` | **Corrected** source |
| 18 | Vast credit $9-11 | Memory: ~$11.3 on 10-07 and ~$9 on 10-08. On 10-08 Eesh moved that credit to RSNA ("use the full Vast credit"), and RSNA rented 2xA100 on 10-15. Instance 54604662 has sat stopped (storage billed) since 10-07 | **Unverified, probably stale** |
| 19 | v7 57592836 pending | `kaggle competitions submissions`: PENDING since 10-24 11:33 UTC (the 10-24 slot is used) | **V*** |
| 20 | Gold ~66.5 at rank ~16 | 10-23 LB CSV: #16 matu997 66.53 | **V*** |

### C2. Defects to fix before EXP-1 / v8 (port: `duck_harness/port/arc_code_harness.py`)

- **D1. H is not the deployable score.**
  - `run_eval` counts `top2_correct` over the top 2 `code_ranked` groups (line 887). That includes unverified programs.
  - `merge_attempts` admits an unverified grid only if it ranks first and has train score ≥0.97, at prior 0.05 (lines 835-836). So H overstates what v8 would submit.
  - Fix: compute **H_deploy** by running `merge_attempts` with the real NVARC attempt grids (`rehearsal/nvarc_submission.json`) and votes (`route_feats_eval2.json`). Gate on H_deploy, and report H@1, H@2 and H_deploy side by side.
- **D2. Wrong denominators in the pre-registration.** Code-routed is 25 outputs (3 correct, 1.427M), not 23 (row 11 above). Re-register the MARGINAL rule as "≥6/25 at ≤1.6M generated" or as a per-1M rate.
- **D3. Phase B cannot run from what is logged.**
  - The cap replay needs raw iteration-1 completions. `run_eval` saves only code, scores and log lines, and `http_gen` returns no `prompt_tokens` (lines 846-862).
  - Fix: log the prompt hash, raw text, `usage.prompt_tokens`, `completion_tokens` and finish reason for every request (pre-flight item 1 lists the usage fields, not the text).
- **D4. A hidden concurrency cap.**
  - `http_gen` is blocking urllib inside `asyncio.to_thread` (line 861). It shares the default executor (`min(32, cpu+4)` workers) with `evaluate`.
  - On a box that reports ≤19 CPUs, fewer than 24 requests run at once. Sandbox calls then queue behind HTTP calls that last ~40 minutes each.
  - Fix: a dedicated `ThreadPoolExecutor(64)` for HTTP and a separate one for the sandbox, or aiohttp as in `Runner.stream`.
- **D5. Feedback blow-up on large grids (row 14).** For tasks above ~400 cells, use one of:
  - compact digits in the feedback diffs (0.35x the tokens of JSON rows, per `grid_format_tokens.txt`);
  - wrong rows only;
  - K = 2 kept programs.

  Then clamp every request so that `prompt + cap + 12,288 ≤ 81,904` before sending, rather than relying on the adapter's room clamp, which starves the forced commit.
- **D6. No time-aware caps and no sweep for code chains.**
  - `solve_refine` checks the deadline only between iterations (line 472).
  - The adapter's `gen` keeps partial text in a local `st`, so cancelling at `sweep_at` throws away every in-flight iteration. That is up to 24 × ~30K ≈ 0.7M tokens, about 13% of C1's budget [M].
  - The pseudocode's sweep ("force-commit code for chains still thinking") does not exist in the port.
  - Fix: port `Runner.solve`'s `cap_time = remaining × rate × 0.85` and an `inflight` registry that `sweep()` can force-commit and evaluate.
- **D7. Errors propagate.** `Runner.stream` raises on HTTP ≠200 and neither `solve_refine` nor `solve_code_task` catches it, so one 400 kills the chain. The per-job try/except in 1.9 must wrap each iteration, not just the chain.
- **D8. The scheduler is unwritten.** v8 needs an iteration-major priority queue that mixes chains and direct jobs, `merge_attempts` replacing `merge()` while keeping A3 and the atomic writes, and `--harness off` byte-identical to v7. The adapter is a 60-line sketch, not a design. Budget 5-7 h including a mock-server rehearsal of the *notebook* path, not only `--eval`. "Build v8 on 10-25 and push by ~20:00" fits only if EXP-1 is read by 10-25 ~10:00.

### C3. Decision-rule and model issues

1. **The false-GO rate is ~0.21-0.23, not 0.10-0.15.**
   - The plan's binomial treats the 15/48 baseline as the truth. Adding its own sampling noise (Beta(15.5, 33.5)) gives P(HYBRID-GO | harness exactly as efficient as direct) = 0.21-0.23 across DET_H 2.5-3.6M [V* `false_go_sim_output.txt`].
   - The plan also says a false GO "is caught by the v8 LB at G4", but G4 (≥33.0) catches only breakage: a no-gain v8 scores ~34.5 and passes. So nothing catches a false GO.
   - Fix: a paired bootstrap over the 48 outputs for ρ, with HYBRID-GO requiring the 80% lower bound of ρ to be ≥1.0 as well as the point estimate ≥1.25.
2. **KILL overrides the bucket logic it should defer to.**
   - In v8 a code chain replaces direct CoT only on code-routed tasks, where direct earns just 3/25 per 1.43M ≈ **2.1 solves per 1M**. On the other tasks it earns 12/23 per 1.13M ≈ 10.6 per 1M.
   - So v8 wins whenever the harness beats ~2.1 per 1M DET on code tasks, even if its overall ρ is below 1.0. Yet "KILL: ρ < 1.0" ends the track first.
   - Fix: decide v8 by the **code-bucket ρ**; use the overall ρ only for choosing code-everywhere and C2-C4.
3. **C1 cannot use refinement.**
   - With ~100 code tasks on the hidden set (52/120 on eval2) at ~35K for iteration 1, plus direct outputs at ~55K, C1's ~5.3M runs out during iteration 1. Iterations 2-4 effectively never run in v8 [M].
   - Fix: pre-register **ρ_it1** (iteration-1 candidates only) as the v8 metric, and keep ρ_all for C2-C4.
4. **The evidence base is weaker than §1.1 reads.**
   - The closest analogues are all unscored or unconverted:
     - madarshbb's REPL mode was never submitted; his direct mode scored 15.69 [V].
     - abisheksrivastav's code-only verify-and-repair notebook, a Mode R twin (49K first program, 2 repairs of 16K), was never scored [V `kaggle_assets_extract_1024.json`].
     - Kris Dreemurr (#101, LB 34.31 [V CSV]) claims a Qwen harness at **45% of all 120 eval2 tasks at a median 70K tokens per task** [C 10-18], i.e. below GOLD-ALIVE on an easier mix.
     - Daniel Franzen, the Duck-lineage M2 winner with his own SGLang fork, is #28 at 57.64 on ARC-AGI-2 [V].
   - The one fast converter, mikelou1, went 25 → 36 → 66 over 10-11..10-18 with his own iterating harness [V quotes].
   - So the prior for a one-shot Mode R reaching ρ ≥ 1.25 is ~0.3-0.4, and for GOLD-ALIVE ~0.05-0.08.
5. **Calibration is one point.**
   - The 0.174 coefficient reproduces v5 (34.44) by construction: one LB draw at sd ~2.4. Its uncertainty is roughly ±35%, so the e-table cells are ±2-4 points [M].
   - α for a pure harness is also wide: mikelou1 CV 60 → LB 66 (α > 1), Bushi "LB harder than CV", #17 α ≈ 0.8.
   - Eval2 contamination of Qwen3.8 could inflate code mode more than CoT, if solution programs leaked. That is [U], but it argues for keeping the α 0.6 shrink on harness gains.
6. **The precision gate double-counts.** H already counts correctness. Precision matters only for displacing correct NVARC attempts, which EXP-1 cannot see because all 48 outputs are NVARC-failed. Replace the gate with a displacement estimate, P(verified wrong) × P(NVARC right | tier). Run EXP-1b on NVARC-*solved* outputs from tiers 1-3 whenever v8 lets code grids displace NVARC (tier 3: a1 3/11, a2-only 2/11).
7. **The final-pick rule is biased toward v5.** "Gold-track ≥ best v5-family + 2" compares one gold-track draw with the **max** of several v5 draws. A harness with a true +3 fails it ~40% of the time [M, sd 2.4]. Compare against the **mean** of the v5-family draws, plus the eval2 rehearsal.

### C4. Engineering and schedule risks

1. **Offline bundling of a new engine (E2).**
   - `build312.py` does a plain `pip download vllm==…` from PyPI. For 0.32.0 that does **not** fetch the FlashInfer 0.7 per-arch JIT cache (`flashinfer-jit-cache-sm89`, flashinfer.ai index, `+cu130` local tag).
   - jsday96's README says Kaggle strips `+` from uploaded filenames, so those wheels must be renamed and installed by path [V `datasets/jsday96_vllm-0-32-0/README.md`].
   - Without the cache, any FlashInfer path JIT-compiles at start-up. It needs nvcc and may fail offline [U].
   - The new kernel packages (tilelang, quack, humming, cutlass-dsl) may also JIT-compile on first use, so the cold compile time is unknown.
   - jsday96 validated on an RTX 5090, not an L4.
   - Expect at least 2 Kaggle commits for E2 alone.
2. **Start-up failures.**
   - v8 on E0 keeps v7's exact server command: no new start-up risk, which is Mode R's main asset.
   - E1 changes memory layout (align mode, `mamba_block_size` = block size, `models/config.py` 646-649) and the async path, so it needs its own commit.
   - The storage incident still costs 20-60+ min, and "Notebook Threw Exception" runs are not refunded.
   - **C4 (no NVARC) removes the floor.** If vLLM fails to start there is no `submission.json` on disk: score ~0. Any C4 version must keep a fallback: launch NVARC if the server is not healthy by T+30 min, or keep a short NVARC pass first.
3. **Sandboxing on Kaggle.**
   - `SANDBOX_PYTHON` defaults to `sys.executable` (line 61), which on Kaggle is `/tmp/qenv/bin/python`: numpy (a vLLM dependency) but **no scipy**. The prompt says numpy-only, so this is consistent; keep it.
   - Alternatively, set `ARC_SANDBOX_PYTHON=/usr/bin/python3` (Kaggle 3.11, with scipy and skimage) and say so in the prompt. Qwen reaches for `scipy.ndimage.label` often [U]. Decide before EXP-1, because EXP-1 must use the same interpreter as Kaggle.
   - The port sets RLIMIT_FSIZE to 10 MB (line 248), not 1 MB, and has no RLIMIT_CPU, RLIMIT_NOFILE, semaphore or `nice` yet (pre-flight item 3).
   - Programs run as the notebook user with absolute-path access to `/kaggle/working`. A stray write or delete of `submission.json` is possible though unlikely. The end-of-phase atomic rewrite from in-memory state covers it, provided the final merge always rewrites.
4. **The 12 h limit.**
   - At the sweep, forced commits re-prefill up to 24 × 50-80K = 1.2-1.9M tokens at 2-6.5K tok/s, i.e. **3-16 min**. v5 allows 12 min (sweep margin) with an `end − 90 s` timeout.
   - With D6's time-aware caps few chains are in flight at the sweep. Without them the sweep times out and loses those chains. Keep `admit_margin` at 20 min or more for chains.
5. **Money and access.**
   - The credit is unknown (row 18). Vast restarts of a long-stopped instance often fail or come back without the model, so budget a fresh instance plus ~1 h for setup and the 30 GB weights.
   - EXP-1 + EXP-2 at realistic durations (5 h + 4 h, plus ~1 h setup each) is ~$12-14 on 4xL4, above the planned $9-11. Top up before EXP-1 rather than after G1, so EXP-2 is not blocked on 10-25.
6. **Kaggle quota.**
   - L4x4 bills 2x (~15 h of L4x4 per week [V memory 10-07]), and the v6/v7 commits on 10-23/24 already used ~4-5 h.
   - The plan's 4 commits (~8-9 h) plus the 2FA-failure fallback (~5 h) exceed what is left unless the week resets first.
   - Check the remaining quota and the reset time now. If the fallback is needed, cut EXP-1 to the 21 code tasks only.
7. **Licence.** No blocker.
   - Poetiq and pivotools are MIT; the Nemotron prompt text is CC BY 4.0, so attribute it in any published notebook or writeup.
   - Duck has no licence: ideas only, which the port respects.
   - Imbue's AGPL `darwinian_evolver` is in `repos/` but unused. Keep it that way.
8. **Config drift.** `engine/recommended_flags.txt` R1 and 2b still carry `--max-num-batched-tokens 8192`, which the v6 commit rejected. Strip it from any E1/E2 command built from that file.

### C5. Cheapest de-risking steps (in order)

| # | Step | Cost | Removes |
|---|---|---|---|
| 1 | **Eesh, now:** `vastai` 2FA login; read the credit and top up to ≥$20 if below; check Kaggle quota left and reset time | 10 min | C4.5, C4.6; the 10-24 slip |
| 2 | Fix D1-D5 and D7 in the port: H_deploy, denominators, raw-text logging, thread pools, feedback-size clamp, per-iteration try/except. Re-run `--selftest` plus a mock-server `--eval` on 3 tasks | ~1.5 h CPU | EXP-1 verdict bias; wasted rental hours |
| 3 | Rent **1x H100 80GB** (vLLM 0.27.1 via pip, same FP8 checkpoint, MTP 2) for EXP-1, EXP-2 and EXP-4. Keep 4xL4 only if timing realism is needed (EXP-3 can be token-truncated instead). First 15 min: confirm TP1 FP8 + MTP serves [U] | ≈ the 4xL4 cost, ~half the wall | calendar |
| 4 | **Pilot gate** in the first ~45 min, on 10 code tasks: code blocks ≥90%, forced-commit code compiles ≥80%, ≥1 verified program, 0 sandbox crashes. Otherwise stop and fix | in EXP-1 | a full wasted run |
| 5 | Pre-register ρ_it1 (v8 metric), code-bucket ρ (v8 go/kill), the ρ bootstrap lower bound, and H_deploy *before* the first token | 15 min | false GO; a wrong KILL |
| 6 | Implement D6 (time-aware caps plus an inflight registry for sweep) before the v8 commit; it is a v8 requirement, not EXP-1 | ~1 h | ~13% token loss in v8 |
| 7 | Aim the v8 commit at 10-25 ~18:00 so that, if it passes, **10-26 00:05** carries v8, one extra harness LB read before the freeze. A v5-family draw adds public luck but no private expectation | 0 | one LB read |
| 8 | Build the E2 bundle kernel now as insurance, but add the FlashInfer `-sm89` JIT-cache wheels (rename `+cu130`) and an offline `vllm serve` start test inside the builder kernel (CPU only: import check plus `--help`; the GPU start waits for the rental) | CPU kernel, ~1 h | C4.1 surprises later |
| 9 | Any C4 version keeps the NVARC fallback (C4.2); the final-pick rule uses the v5-family **mean** (C3.7) | 0 | the zero-score tail; selection bias |

**Bottom line of the review.** Run EXP-1, but only after steps 1-5, which take about 2 h of CPU and 10 minutes of Eesh's time. Treat GOLD-ALIVE as a ~5% branch. Plan the next 7 days around a Mode R hybrid on E0 whose success test is the code-bucket ρ, and keep v5 as final pick B whatever happens.
