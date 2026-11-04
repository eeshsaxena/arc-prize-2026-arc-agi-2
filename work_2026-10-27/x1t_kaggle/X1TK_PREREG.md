# X1-T-K pre-registration: temperature 1.0 vs version 7's 0.6, a same-box A/B on Kaggle 4x L4

Written 2026-10-28 ~05:30 UTC on the laptop (CPU only), before any X1-T-K token. Nothing has been pushed: the Kaggle
GPU quota is exhausted until the weekly reset (about Sat 10-31 00:00 UTC). This is the Kaggle-native version of X1-T
(gold_rental/kit_x1t/X1T_PREREG.md), which cannot run on Vast (2FA block). The rule below is fixed now and is never
tuned after a result.

## Why
v7 hard-codes `temperature 0.6` (top_p 0.95, top_k 20) for every Qwen request. Both Qwen3.8 model cards and the
shipped generation_config.json say thinking mode is T 1.0 / top_p 0.95 / top_k 20 (the server log of every 27B run
prints that generation_config override: `{'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}`). No run has varied T.
See GOLD2_PLAN.md critic 5.2.1 and X1T_PREREG.md.

## What exactly is tested: what QWEN_TEMP will ship
- work_2026-10-07/hybrid/qwen_phase.py (sha256 `2c8e552c...`) has ONE hard-coded temperature: line 554, the body of
  `Runner.stream()`.
- Every Qwen request goes through that one body:
  - stage 1 (`stream`, or `stream_tb` -> `stream` with TB);
  - the two-stage commit (`commit()` -> `stream`);
  - the sweep and abort commits.
- So QWEN_TEMP changes stage 1 and the forced commit alike. X1-T-K applies each arm's temperature to every request of a
  key, through v7's own code:
  - the T 0.6 arm uses the shipped module untouched;
  - the T 1.0 arm uses a copy in which that single site `"temperature": 0.6,` is replaced. The runner refuses to start
    if the site is not there exactly once.
- No other request field changes. No seeds: v7 sends none, and per-request seeded sampling with MTP is a path v7 never
  ran.

## Protocol (the 15/48 G2c baseline's, through version 7's server and client)
- **Keys, tasks, prompt, parser:** as in X1-T (kit_x1t copies, sha-checked by build_kernel.py).
  - The 48 G2c keys in the baseline's order (g2c_targets.json = qwen_box's).
  - The kaggle/combined eval2 copy, so all 48 rows pair with the baseline (pairing note in g2c_baseline_per_output.json).
  - Prompt: qwen_phase's `build_text` through the model's own chat template with `enable_thinking=True` and
    `reasoning_effort="xhigh"` (v7's), and qwen_phase's `parse_grid` / `FORCE_COMMIT`.
  - X1TK_PROMPT_CHECK logs whether all 48 prompt token counts equal the baseline's. A mismatch only marks the historical
    lines as unpaired; the same-box gate does not depend on it.
- **Caps and commit (g2c.py's):**
  - think cap = min(61,440, 81,920 - prompt - 4,096 - 64); answer cap 4,096;
  - on finish 'length', a second request: the trace + FORCE_COMMIT if it is still thinking (forced), else the trace
    alone (continued); no clamp.
- **Server = version 7's plain server, started by the shipped qwen_phase.py:**
  - `start_server()` with qwen_phase's own argparse defaults, read from its parser (never retyped): TP 4, FP8 KV cache,
    TRITON_ATTN, max-model-len 81,920, `--max-num-seqs 24`, `--gpu-memory-utilization 0.94`, `--reasoning-parser
    qwen3`, `--language-model-only`, MTP k=2;
  - no `--reasoning-config` (no TB), no prefix caching, no `--max-num-batched-tokens`; v7's env
    (VLLM_ATTENTION_BACKEND=TRITON_ATTN, VLLM_USE_FLASHINFER_SAMPLER=0, PYTORCH_ALLOC_CONF=expandable_segments:True);
  - vLLM 0.27.1 from `eeshsaxena/qwen38-vllm0271-py312`, installed exactly as v7's cell 1 does it;
  - weights: v7's mirror `mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1`, found by qwen_phase's own `find_model`.
    They are served from /kaggle/input directly. v7 first copies them to /tmp/qwen: the same bytes, a load-speed
    difference only.
  - Docker image and machine shape are v73_build's. The 10-07 baseline ran MTP k=3 on a rental; X1-T-K runs v7's k=2.
    Both are speed-only differences.
- **Client:**
  - v7's `Runner.stream()`: streamed /v1/completions with the body {model, prompt, max_tokens, temperature, top_p 0.95,
    top_k 20, skip_special_tokens false, stream true, stream_options include_usage};
  - the watchdog flag is on, so a vLLM error event or a stream without a finish_reason raises instead of being booked
    'natural';
  - a request that raised while the server stayed up is retried once (`retried` in its record).
- **Arms and order (the default asked for): both arms on ONE server, interleaved.**
  - Per key in target order, the T 1.0 and the T 0.6 request are adjacent, and which one goes first alternates.
  - Both arms therefore see the same server, the same time window and the same load. A cut, if it ever happened,
    would hit both arms alike.
- **At most 18 requests in flight (the server keeps v7's `--max-num-seqs 24`):**
  - This is a speed choice only. A request's token distribution does not depend on its batch.
  - Reason (x1tk_walltime.py): with a full queue, 24 x the 61K cap overloads the 1,219,399-token KV pool, so vLLM keeps
    preempting and recomputing. At 18 the modelled run has no preemption, even with a 7,500-token per-request KV
    overhead.
- **Time box (kernel clock T0 = script start):**
  - no new key after T0 + 5.9 h;
  - at T0 + 6.75 h every in-flight request is cancelled and recorded as `cut`, the server is stopped and the outputs are
    written;
  - the kernel backstop SIGTERMs the runner at T0 + 6.92 h (the runner still writes its summary);
  - the readout runs in a `finally`, so the kernel always ends with outputs, near 6.8 h at worst, far from Kaggle's
    12 h limit.
- **Engine death:**
  - the runner watches the server process every 5 s;
  - a server exit, or a request failing while /health is down, logs X1TK_ENGINE_DEATH and stops the run;
  - there is no restart: an engine death is INVALID.

## The gate (x1tk_readout.py; adapted from X1T_PREREG.md design AB)
A key is **scored** in an arm when its final record is complete: not cut, no error, and a mode of natural, forced or
continued.

**INVALID** (no decision; v7 keeps T 0.6) if any of:
1. Either arm has fewer than 44 scored keys.
2. An engine death, i.e. any of:
   - X1TK_ENGINE_DEATH;
   - the server process gone before the runner stopped it;
   - a record marked engine_dead;
   - X1TK_SERVER_FAILED;
   - a fatal line in vllm_server.log before the stop (ERROR level, EngineDeadError, a non-WARNING Traceback, "EngineCore
     encountered a fatal error"). The WARNING-level deep_gemm import traceback does not count.
3. A server or config mismatch, asserted from the logs:
   - vLLM is not 0.27.1;
   - the server's "non-default args" dict is not exactly version 7's plain server (any extra key, such as
     reasoning_config, enable_prefix_caching or max_num_batched_tokens, or any other value);
   - the model path is not the 27B FP8 mirror;
   - X1TK_SERVER_CMD is not v7's argv, or X1TK_SERVER_ENV is not v7's env;
   - no MTP acceptance line, or one above 3 (not k=2);
   - qwen_phase.py is not sha `2c8e552c...`;
   - the caps are not 61,440 / 4,096 / 81,920 (in the summary and in every record).
4. A sampling mismatch:
   - a request body of arm T without temperature 1.0, or of arm C without 0.6;
   - top_p not 0.95 or top_k not 20;
   - any other body key (seed, penalties, ...);
   - the runner's per-request body check counted any mismatch;
   - a record's fields disagree with its arm.
5. No runner output at all.

Otherwise, on K = the keys scored in both arms (DET, rho and lb80 are exp_t_score.py's; parity with x1t_score.py is
selftested):
- DET = generated + 0.17 x (prompt + re-prefill);
- rho = (H_T / DET_T) / (H_C / DET_C);
- lb80 = the 20th percentile of rho over 4,000 paired task-level resamples (random.Random(7)).

**GO** only if all hold:
1. H_T >= 14;
2. H_T >= H_C - 1;
3. rho (T 1.0 against the same-box T 0.6 control) >= 1.25;
4. lb80 >= 1.00;
5. if a key is scored in one arm only, gates 1-4 also hold on the union, with each missing record imputed as an
   unsolved forced commit at its cap (stage 2 = that arm's median forced stage-2 tokens). With 48/48 in both arms this
   is the same as 1-4.

Anything else is **NO-GO**.

- **Why 44:** at most 4 of 48 missing per arm keeps the paired set within ~8 % of the design. The union check stops a
  cut from hiding a control win: a cut key is almost surely a long forced trace, and forced commits solve 3/32 at the
  baseline.
- **Secondary readouts (never gates):**
  - T 1.0 against the 15/48 historical baseline, and T 0.6 against it (the host check, expected rho near 1);
  - code / direct lines, modes, mean stage-1 tokens, unparsed;
  - tok/s, KV, preemption signs (stat lines with requests waiting), MTP acceptance.
- **No peeking:**
  - the kernel log prints each record's ok= while it runs, but the verdict is read only from the finished output;
  - the kernel is cancelled only for a hang or an infra failure, which makes the run INVALID;
  - never cancel it because of interim results.

## Power (x1tk_power.py; x1t_power.py's model, n = 48; output in x1tk_power_output.txt)
| true effect of T 1.0 | AB-48 (this design) | AB-44 (a cut, union check on) | A-48 (T only vs 10-07), host x0.85 / x1.00 / x1.15 |
|---|---|---|---|
| x0.80 (harm) | 0.03 | 0.02 | 0.00 / 0.01 / 0.06 |
| none | 0.16 | 0.11 | 0.03 / 0.12 / 0.31 |
| x1.25 | 0.45 | 0.35 | 0.19 / 0.44 / 0.68 |
| x1.50 | 0.68 | 0.59 | 0.48 / 0.76 / 0.91 |

- **What a verdict means at n = 48:**
  - A GO means "T 1.0 is not worse and plausibly better", not "+25 % proven".
  - The gate's real job is to block harm (P(GO | x0.8) = 0.03).
  - A false GO is cheap: T 1.0 is the model's own default, and every QWEN_TEMP build still faces its own G-C commit
    test.
- **Why not design A (T 1.0 only against the 10-07 baseline):**
  - It would halve the decode (~2.9 h), but its error rates depend on how Kaggle's 4x L4 + k=2 compares with the 10-07
    rental's k=3.
  - At a 15 % host difference, its false GO rises to 0.31 or its power falls to 0.19. The same-box design is
    host-proof.
  - It fits the time box, so A is not needed.

## Wall time and quota (x1tk_walltime.py; output in x1tk_walltime_output.txt)
**Admission, as EXP-T's real log shows it:**
- This is not "a request is admitted only when its whole sequence fits".
- vLLM V1 admitted all 24 at once (Running 24, KV 44 % five minutes in). It grows each request's KV as it goes. When
  the 1,219,399-token pool is full, it preempts the most recently admitted request, which recomputes its whole context
  later.
- EXP-T, at 24 with 48 keys, hit exactly this at 50-85 min: KV 97-99 %, 3-6 waiting, ~30 tok/s.

**The model:**
- a step-level V1 scheduler simulation;
- the decode cost fitted to EXP-T's 576 decode-only stat lines (median error 2.9 %);
- prefill at the MEASURED Kaggle rate (1,335-1,558 tok/s);
- real token counts per request.
- It over-charges thrash: 181 min against EXP-T's real 155. Runs with no preemption carry no thrash error.

| A/B, 96 requests, interleaved | 24 in flight | 20 | **18 (chosen)** | 16 |
|---|---|---|---|---|
| T arm with the baseline's lengths | 674 min (2,284 preemptions) | 320 | **330** | 346 |
| T arm with EXP-T's lengths | 479 | 310 | **326** | 339 |
| T arm with +15 % stage 1 | 668 | 330 | **343** | 358 |
| baseline lengths, KV overhead 7,500 / 10,000 per request | - | 395 / 540 | **346 / 383** | 362 / 367 |

- **Kernel wall** = setup ~10 min (EXP-T: install 2.5 + cold server 7.3) + run + ~3 min.
  - Central: **5.6-5.9 h** wall = **11.3-11.9 quota h** (4x L4 bills double).
  - Pessimistic (10k KV overhead): 6.6 h = 13.2 quota h.
  - Hard ceiling at the time box: ~6.9 h = ~13.8 quota h.
- **Spare quota after the reset:** about 20 of 30 h (Saturday plan K1 + K2 + K4 ~ 9 h), so it fits. The binding
  constraint is the calendar.
- **Result timing:** it lands about 6 h after the push. On GO, a v73t/v74t build still needs its own ~3 h G-C, so a T 1.0
  draw can be S2 (Sunday) at the earliest. S1 never waits for X1-T-K.
- **GPU sessions [U]:**
  - If Kaggle runs only 2 GPU sessions at once, X1-T-K must not take a session that S1's commit (K4/K2) needs.
  - Push it when K1 (the rows8 bench, ~1.2-1.4 h wall) frees its session, or at once if a third session runs.

## What follows
- **GO:** QWEN_TEMP=1.0 builds (v73t / v74t / v73notbt / v74notbt from make_saturday_builds.py) become eligible. Each
  still needs its own G-C commit test and the speed rule (appended below), and Eesh decides before any submission.
- **NO-GO:** nothing changes. v7 keeps T 0.6.
- **INVALID:** no decision. A rerun happens only if quota and calendar allow, and that is Eesh's call.

## Runbook (Saturday; nothing here has been executed)
1. `python work_2026-10-27/x1t_kaggle/build_kernel.py --check` must print `CHECK OK` (push/ is byte-identical to a
   fresh build).
2. `python work_2026-10-27/inputs_check.py` (v7's sources; X1-T-K uses two of them: the 27B mirror and the vLLM bundle).
3. `kaggle kernels push -p work_2026-10-27/x1t_kaggle/push` (kernel eeshsaxena/arc-x1t-temp, private, no internet).
4. `kaggle kernels status eeshsaxena/arc-x1t-temp` until it is complete, then
   `kaggle kernels output eeshsaxena/arc-x1t-temp -p work_2026-10-27/x1t_kaggle/out`.
5. `python work_2026-10-27/x1t_kaggle/x1tk_readout.py work_2026-10-27/x1t_kaggle/out`. The last line is the verdict.
   Log it and the MANIFEST shas in HANDOFF.

## Files
| File | Role |
|---|---|
| X1TK_PREREG.md | this pre-registration (embedded in the kernel; its sha is in push/MANIFEST.sha256) |
| build_kernel.py | writes push/ (x1tk.py, kernel-metadata.json, MANIFEST.sha256); `--check` verifies push/ |
| x1tk_runner.py | the A/B runner (venv python; owns the server) |
| x1tk_readout.py | the verdict, plus `--selftest` (synthetic GO / NO-GO / INVALID, a parse test on exp_t_kaggle/out/ and on EXP-1's real 27B server log) |
| x1tk_walltime.py / _output.txt | the wall-time model |
| x1tk_power.py / _output.txt | the power simulation |
| tests/fake_vllm.py, tests/test_x1tk_mock.py | the CPU mock of the whole kernel against a fake vLLM (v8_common.FakeServer) |
| push/ | exactly what is pushed |

## Speed rule (appended 2026-10-28 ~09:40 UTC, before any X1-T-K or T-build result; nothing pushed yet)
The gate above is unchanged. This section adds a condition on what a GO is allowed to ship.

**Why.** rho counts tokens only, and T 1.0 also changes how fast those tokens come out:
- The MTP drafts are greedy, so a hotter target accepts fewer of them. EXP-T's Kaggle server log at T 0.6 (MTP k=2,
  24 seqs) shows a mean acceptance length of 2.540 over its 475 stat lines with >= 20 running, at 299 tok/s.
- The fresh-levers model (work_2026-10-27/fresh_levers/) predicts 2.26-2.42 at T 1.0: 4-11 % fewer tokens per second,
  about -0.1 to -0.3 points that the X1-T-K gate cannot see.

**Rule.** A T 1.0 build (v73t, v74t, v73notb_t, v74notb_t) replaces its T 0.6 twin only if all three hold:
- (a) X1TK VERDICT GO;
- (b) the T build's own G-C commit passes (v8_commit_readout.py, the ROWS8 check where it applies, and the log's
  `QWEN_TEMP: temperature 1.0` line);
- (c) **speed-adjusted rho = X1-T-K rho x Q >= 1.10**, where:
  - X1-T-K rho is the paired rho printed on the X1TK VERDICT line;
  - Q = the T build's G-C commit run / its T 0.6 twin's G-C commit run (the same smoke queue, the same build apart
    from the temperature), read from each run's vllm_server.log:
    1. Qwen decode tok/s: "Avg generation throughput" on the decode-only stat lines (prompt throughput 0.0, 0 waiting,
       >= 8 running), matched by the number running. Q = the geometric mean of G_T(R) / G_C(R), each R weighted by the
       smaller of the two runs' line counts at R. Comparable only with >= 12 matched lines.
    2. If tok/s is not comparable: the MTP mean acceptance length, token-weighted (1 + k x accepted / drafted) over the
       "SpecDecoding metrics" lines logged with >= 8 running. Each run needs >= 12 such lines and the same k.
    3. Neither: INVALID, and the twin stays at T 0.6.
  - At the GO floor (rho 1.25), (c) tolerates Q >= 0.88, just below the model's pessimistic 0.89.
- Info only, never gates: the kernel log's final-merge tok/s, the qwen_phase timing file's commit decode rate, the
  key overlap of the two queues, and the simple mean acceptance over lines with >= 20 running (EXP-T's 2.540).

**EV booking.** A T build's T 1.0 part is booked at its speed-adjusted rho, linear through GOLD2 5.2.1's +0.70 at rho
1.25: EV_T = 0.70 x (rho_adj - 1) / 0.25. It is 0 without a GO or without a speed measure.

**The X1-T-K verdict does not change.** x1tk_readout.py also prints the server-level MTP mean acceptance length (both
arms mixed on one server) against EXP-T's 2.540, for information only.

**Tools:**
- `python work_2026-10-27/v8_tests/t_speed_check.py <T build's commit out> <twin's commit out> --rho R`; the last line is
  `T SPEED: PASS|FAIL|INVALID`.
- `--selftest` runs it on version 7's real commit output (work_2026-10-23/v4b_v7_commit); it is item (p) of
  run_all_v8.py.
- saturday_go.py applies (a)-(c) in `decide` (twin_overlay) and books the EV (ev_t).
