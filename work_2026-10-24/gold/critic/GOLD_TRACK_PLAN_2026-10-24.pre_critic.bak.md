# GOLD TRACK PLAN, ARC Prize 2026 (ARC-AGI-2)

Written 2026-10-24 ~13:30 UTC. It draws on the four harvest tracks of 10-24: `gold/duck_harness`, `gold/kaggle_assets`, `gold/engine` and `gold/forum_harness`.

Read it with `work_2026-10-23/ENDGAME_ADDENDUM_R2_2026-10-23.md`. Where the two conflict, this file wins. In particular it corrects the addendum's statement that a multi-turn REPL is "dead on our stack" (section 2).

**Labels:**
- **[V]** verified from a primary source: a file, log, source code or API.
- **[C]** someone's claim.
- **[M]** our own model or arithmetic.
- **[U]** unconfirmed inference.

**Standing decisions:**
- Eesh approves every submission.
- Pushes and commit tests are OK.
- The v5 family is the safety floor and the final-pick fallback: v5 57568191 is scored at 34.44 (#105/3,252), and v7 57592836 is pending.
- Nothing in this plan submits anything by itself.

---

## 0. Bottom line (one screen)

1. **P(gold) is about 3% (range 1-6%).**
   - The gold line today is about 66.5 public (rank ~16), and it will probably rise to ~68-72 by 11-02 [U]. We are at 34.44.
   - Gold needs a harness that solves roughly twice as many hard outputs per token as our direct CoT, *and* that harness running for most of the 12 h.
   - Three teams did comparable jumps within days: #14 went 31.94 → 68.06 in 6 days, #17 went 41.25 → 65.97 in 3 days, and #9 went 32.50 → 72.50 in 9 days [V LB history]. But they built on harnesses and engines they had worked on for weeks, and no top-band ARC-AGI-2 harness code is public [V kaggle_assets, duck_harness].
2. **What we build: a train-pair-verified code harness on the unchanged v5 server.**
   - **Mode R** (stateless, Poetiq-style) is the default. The loop: write `transform()`, run it on every train pair, feed back the cell diff, retry. It needs no engine change.
   - **Mode A** (multi-turn python REPL + `submit_transform`, Duck/NVIDIA lineage) is a gated upgrade. It needs prefix caching.
3. **Engine correction [V source].** vLLM 0.27.1 already supports prefix caching for the hybrid Qwen3.8. It is opt-in for hybrids (`arg_utils.py` 2602-2605); our 0% hit rate came from never passing `--enable-prefix-caching`.
   - 0.27.1 with MTP and align-mode caching has an open garbage-output race (#53912). Its main fix, #50729, only ships in 0.28.1+.
   - Therefore:
     - Mode R uses no engine change.
     - Flags-only caching with a garbage guard is used only if Mode A wins EXP-2.
     - A vLLM 0.32.0 bundle is the fallback for Mode A.
4. **First experiment (EXP-1): one rental day, about $6.**
   - Mode R runs on the 43 eval2 tasks (48 NVARC-failed outputs) for which we already have direct-CoT traces. The baseline is G2c: 15/48 at 2.617M generated tokens.
   - Pre-registered thresholds decide KILL, MARGINAL, HYBRID-GO or GOLD-ALIVE (section 5).
5. **NVARC stays first in every version.**
   - Its time slot (T_switch) shrinks from 420 min only when the measured harness efficiency pays for the NVARC solves lost (section 3.4).
   - A pure harness with no NVARC is used only if the time-scaled eval2 rehearsal (EXP-3) shows it beating the hybrid.
6. **Realistic outcomes [M]:**

   | Outcome | P | Public score |
   |---|---|---|
   | Harness does not beat direct CoT; we finish on the v5 family | ~50% | 34-37 |
   | Hybrid with a harness | ~35% | 37-43 |
   | Strong enough for a near-pure push | ~15% | 45-60; gold only at the very top |

---

## 1. Recommended harness

### 1.1 What we port, and why Mode R first

| Piece | Source and licence | Role |
|---|---|---|
| `gold/duck_harness/port/arc_code_harness.py` (982 lines, `--selftest` passes offline) | our own re-implementation; no downloaded code was executed or copied verbatim | the core: prompts, sandbox, feedback, Mode R, Mode A, routing, merge, `--eval` CLI |
| `gold/duck_harness/port/qwen_phase_adapter.py` | ours (sketch, not run) | glue: `Runner.stream` becomes the generator, `tok.apply_chat_template` the renderer |
| Poetiq loop: fresh prompt + best earlier programs with pred/expected diffs, stop at the first train-passing program, vote | poetiq-ai/poetiq-arc-agi-solver (MIT) | Mode R |
| NVIDIA Nemotron-ARC protocol: one tool call per turn, "Round k/R" messages, commit accepted only at 100% train | HF dataset card + 82 sampled traces (CC BY 4.0; metadata says "pending legal review") | Mode A protocol |
| Stateful python REPL | gutfeeling/arc-agi-2-submission, pivotools (MIT) | Mode A `python` tool |
| Tool-call recovery, kept reasoning, trim hysteresis | Tufalabs/duck-harness (**no licence**: ideas only); da-fr WRITEUP (Apache-2.0) | Mode A details |
| Prompt rules, anti-stall, function retention | madarshbb/arc-qwen-3-8-27b-agent (licence not checked: ideas only) | Mode A details |

**Why Mode R first:**
- **No engine change.** It runs on the v5 server as it is. Each iteration is one fresh single-turn request. Re-sending the problem costs about 1-3% typically, and about 15% in the worst case, which is the forced-commit re-prefill [M].
- **It targets our measured failure mode [V addendum §2]:**
  - 25 of the 33 failed G2c traces hit the cap without ever writing a full-size grid.
  - 55% of thinking characters are cell bookkeeping.
  - Direct CoT solves 1/20 outputs of ≥600 cells, against 14/28 of smaller ones.
  - Qwen3.8 xhigh shows the same gradient on arcprize public eval: 49% / 27% / 19% of tasks at <300 / 300-599 / ≥600 cells [V].
- **Evidence that code plus verification helps open models.** pivotools GPT-OSS-120B went from 6.11 to 26.39 public-eval pass@2 (plain CoT vs REPL). The largest gain is on large outputs: at ≥600 cells, 1/53 → 10/53 [V released runs].
- **Counter-evidence we take seriously:**
  - Public Qwen3.8 REPL/agent notebooks score only 10-21 [V].
  - madarshbb built a REPL agent but submitted only direct mode. His failed REPL attempts burned 30-73K tokens without ever submitting [C].
  - Train-verified GPT-OSS programs were right on test only 38/113 = 34% of the time [V].
  - External REPL-vs-CoT studies lose per unit cost for strong reasoners (median 0.55x) [V round 2].

**Mode A** is the shape the top band most likely runs: every working Qwen3.8 agent stack on Kaggle relies on multi-turn state reuse [V forum]. It is the upgrade for the gold path, but only after EXP-2 shows it beating Mode R per engine-hour on our own stack.

### 1.2 Notebook pipeline (v8 onwards; built on the v7 sources)

| Time | Step | Status |
|---|---|---|
| 0 → T_switch | NVARC exactly as in v7 (Qwen3-4B TTT on 4 GPUs) writes `submission.json` and the votes | unchanged |
| T_switch | stop NVARC, start the v5 vLLM server (7-8 min, plus the v6/v7 storage-insurance copy) | unchanged |
| T_switch + 8 → sweep_at | harness phase (Mode R chains), plus v5 direct CoT for the outputs the router keeps on direct | **new** |
| sweep_at | cancel streams; force-commit code for chains still thinking; evaluate; final `merge_attempts` | **new** |
| end − 12 min | everything written atomically | unchanged |

**T_switch:**
- v8 keeps 420 (same as v5).
- v9+ moves to 300 or 240 only if EXP-1 and EXP-3 measure the efficiency that section 3.4 says pays for the lost NVARC solves.
- NVARC reaches 30/33 of its eval2 solves at 50% of its work and 32/33 at 70% [V 10-07 desk].

**Routing.** The default is below. The final rule comes from EXP-1's per-bucket results.
- **NVARC top votes ≥4:** v8 gives these no Qwen time. NVARC's attempt_1 is right 18/39 and attempt_2-only 6/39 at this tier [V]. In v9+, these tasks get a harness chain only after every lower tier has had its first iteration.
- **Votes 0-3:** a harness chain if the task is routed to code, otherwise the v5 direct path for each output.
- **Code route:** a task goes to code if any test output is expected to have ≥600 cells, using the `expected_shape` rules (same as input, constant, or ratio).
  - On eval2 this catches 48 of the 53 large outputs and sends 52 of the 120 tasks to code (tp 48, fp 18, fn 5, tn 101) [V route_check_eval2.txt].
  - If EXP-1 shows Mode R also beating direct on <600-cell outputs (per 1M DET, section 5), everything goes to code.
- **One chain per task.** A code chain covers all test inputs of its task; eval2 averages 1.43 outputs per task [V]. Direct CoT runs once per output.

### 1.3 Harness phase loop (pseudocode)

```python
# Priority = (iteration, tier, -best_train_score, prompt_tokens): iteration-major, so every routed task gets
# iteration 1 before any task gets iteration 2 (coverage first, then compute toward tasks that show progress).
TIER  = {1: 0, 2: 1, 3: 2, 0: 3, 4: 4}      # v5 order: low votes first (Qwen 32% there vs 18% on blanks), blanks, 3, 4+
CAPS  = (32768, 24576, 24576, 16384)        # thinking cap per iteration; EXP-1 phase B may lower them
BUDGET = 110_000                            # generated tokens per task (Mode R)
C = 24                                      # streams in flight = --max-num-seqs

q = PriorityQueue()
for tid in code_tasks:     q.push(Chain(tid, it=1), key=(1, TIER[min(top_votes(tid), 4)], 0, ptoks(tid)))
for k in direct_outputs:   q.push(Direct(k),        key=(1, TIER[min(votes[k], 4)], 0, ptoks(k)))   # v5 solve()

while now() < sweep_at:
    while len(inflight) < C and now() < admit_until and q:
        job = q.pop()
        if job.is_chain:
            s = state[job.tid]
            prompt = render([{"role": "user",
                              "content": R_PROMPT.format(problem=problem_text(task))
                                         + feedback_block(top3_by_score(s.candidates))}])
            inflight.add(spawn(think_then_code(gen, prompt, min(CAPS[job.it - 1], BUDGET - s.tokens))))
        else:
            inflight.add(spawn(direct_solve(job.key)))                       # unchanged v5 path
    for res in await first_completed(inflight, timeout=30):
        if res.is_chain:
            s = state[res.tid]; s.tokens += res.tokens; s.it = res.it
            code = extract_code(answer_part(res.text))
            cand = await to_thread(evaluate, code, task) if code else grid_fallback(res.text)  # sandbox, sem(16)
            s.add(cand)
            if cand and cand.verified:
                s.done = True                                                # stop at the first verified program
            elif s.it < len(CAPS) and s.tokens + CAPS[s.it] // 2 <= BUDGET:
                q.push(Chain(res.tid, it=s.it + 1), key=(s.it + 1, tier(res.tid), -s.best_score, ptoks(res.tid)))
        merge_if_due()                                    # every 5 min or 10 new answers, atomic os.replace
    if not q and CONFIRM_CHAINS and budget_left():        # v9+ only: agreement chains (seed 2, T 0.8)
        for tid in one_verified_program_lowest_votes_first(): q.push(Chain(tid, it=1, variant="confirm"))

sweep(): cancel all streams; any chain still inside <think> -> prompt + text + FORCE_COMMIT_CODE, 3,072 tokens,
         evaluate; then merge_attempts() over every output and write the submission atomically
```

`think_then_code` is in the port.
- It sends one request with `max_tokens = cap + 6144`.
- If the request stops on length without `</think>`, it re-requests `prompt + text + FORCE_COMMIT_CODE` with 6,144 tokens.
- `FORCE_COMMIT_CODE` is `"\n\nI am out of thinking time, so I will now write my best transform function.\n</think>\n\n```python\n"`.

The priority rule "iteration 2 for task X vs iteration 1 for task Y" is a placeholder. EXP-1 measures the conditional solve rate of each iteration. If the measured "next iteration of a task with best train score ≥0.9" beats "iteration 1 of the next tier" per token, refinements of near-misses jump ahead in the queue.

### 1.4 Mode R prompt (port `R_PROMPT`, verbatim)

```
You are an expert at solving ARC-AGI puzzles by writing Python code.

Each puzzle has a few training examples (input grid -> output grid) and one or more test inputs. Grids are 2D lists of integers 0-9 (colors; the number-to-color mapping is arbitrary), 1x1 to 30x30. The same hidden rule maps every input to its output. Rules feel natural to humans: objects, colors, symmetry, counting small numbers, containment, lines, gravity, copying and recoloring shapes; often several simple rules composed, a rule that depends on a visually clear feature, symbols whose meaning is defined inside the grid, or a step repeated a few times.

Your job: find the rule and implement it as a Python function

    def transform(grid: list[list[int]]) -> list[list[int]]

that maps EVERY training input exactly to its training output and generalizes to the test input(s).

How to work:
1. Study the examples: grid sizes, objects (connected components), colors, positions, what changes and what stays.
2. Form the simplest hypothesis that explains ALL examples. Check it against each example before coding.
3. Write general code: no hardcoded example outputs, no special cases per example, no constants tuned to the training grids (sizes, coordinates, offsets) unless the rule really fixes them. Handle any orientation, size and color the rule implies; the test inputs may be larger or arranged differently.
4. Do not compute or write out the output grids by hand; the program does that. Your code will be executed on all training inputs and checked cell by cell.

Allowed: Python standard library and numpy (import numpy as np). The input is a list of lists; return a list of lists of ints (numpy arrays are accepted).

Answer format (strict): after your reasoning, reply with ONE ```python code block that defines transform (and any helpers and imports it needs). Nothing after the code block.

# Puzzle

{problem}
```

**Problem block.** It lists `## Training examples`, then `### Example i` with `Input (RxC):` and `Output (RxC):` as JSON rows, one row per line (same as `qwen_phase.jgrid`). Then `## Test input(s)` with `### Test j`.
- EXP-1 keeps JSON rows (median 7,453 prompt tokens per task, p90 13,662 [V]), so that only one variable changes against the baseline.
- Space-separated digits cost 0.66x the tokens [V]. That is a later A/B.

**Feedback block (`R_FEEDBACK`, Poetiq format).**
- Up to 3 earlier programs are shown, worst to best, each as `<attempt_k>` with its code, a `<result>` and a `<score>`.
- The result is reported per example as one of:
  - `correct`;
  - `ERROR` plus the last 1,200 characters of the traceback;
  - `wrong output shape: yours RxC, expected RxC`;
  - `k of n cells wrong (accuracy a)` plus a diff with wrong cells shown as `pred/expected`. Up to 900 cells the full grid is shown; above that, only the rows with errors.
- The score is the mean cell accuracy, with 0 for a shape mismatch or an error.
- If a program passes train but fails on a test input, the failure is appended and the program counts as unverified.
- The block's preamble tells the model to reconsider from scratch when a hypothesis keeps failing the same way.

**Sampling and transport.** Same as v5: T 0.6, top_p 0.95, top_k 20, `reasoning_effort` xhigh. Requests go to `/v1/completions` with the Qwen3.8 chat template rendered locally and `skip_special_tokens=false`. The local rendering was verified byte-identical to HF `apply_chat_template` [V check_render].

### 1.5 Mode A (gated by EXP-2)

**Tools.** Calls use the Qwen3 XML tool-call format through raw `/v1/completions`, with `stop_token_ids` [248059 `</tool_call>`, 248046 `<|im_end|>`] [V tokenizer]. One tool call per turn.
- **`python(code)`:**
  - Runs in a persistent per-task session, preloaded with `train`, `test`, `np`, `check(fn)` (per-example OK/FAIL/accuracy), `show(grid)` and `diff(a, b)`.
  - 20 s per call. Output is capped at 4,000 characters, keeping head and tail. The session restarts on a hang.
  - Model-written top-level functions are retained: 30-38% of madarshbb's model code re-defined old functions [C].
- **`submit_transform(code)`:**
  - Runs in the fresh sandbox (1.6).
  - It is **accepted** only if every train pair passes and every test input yields a valid grid. Acceptance ends the episode.
  - Otherwise it returns the Poetiq feedback (1.4).

**System prompt.** The port's `A_SYSTEM` (NVIDIA's rules plus pivotools' REPL rules, with the tools renamed), plus two rules in our own words:
- "Submit early: a failing submission costs nothing and tells you exactly which examples and cells are wrong."
- "Never count, index or copy grid cells in your reasoning. The grids are loaded in Python; inspect them with code."

**Turn rules:**
- At most 12 turns, ≤16,384 tokens per turn, and 96K generated tokens per task.
- Every tool response ends with `[Round k/R done; n rounds and ~xK tokens left]`.
- A reply without a tool call gets an explicit "your last reply contained no tool call" message, never the same text twice in a row. On ARC3, repeating one nudge caused a "no tool call" collapse in 1,474 of 4,767 turns [C].
- A turn cut mid-thought is forced with `"\n\nI need to act now.\n</think>\n\n"` and given 3,072 tokens.
- After 6 python calls without a submit, the next turn must call `submit_transform`: madarshbb found text nudges were ignored [C].
- The final turn has thinking off (`<think>\n\n</think>`), demands a submit, and gets 6,144 tokens.

**Context:**
- The prompt is the raw growing transcript, so the prefix is byte-identical between turns. Reasoning is kept by sending `reasoning_content` with `preserve_thinking` true [V template]; removing it is "a large regression" on ARC3 [C da-fr].
- Trimming uses hysteresis: when the context exceeds 48K, reasoning is dropped from all but the last 2 assistant turns in one cut, which costs one re-prefill. Never trim one turn at a time.
- 20 conversations at `--max-model-len 81920` gives a worst case of 20 × 48K = 0.96M tokens, under the 1.23M pool.

**Server.** E1 or E2 (section 2). Without prefix caching Mode A costs +40-110% prefill [M] and is not used.

### 1.6 Sandbox

- **One fresh process per evaluation.** `python -I` runs all train and test inputs in a single process.
- **Limits:**
  - SIGALRM 5 s per input;
  - 30 s wall in total, then process-group SIGKILL;
  - RLIMIT_AS 4 GB;
  - add RLIMIT_CPU 35 s, RLIMIT_FSIZE 1 MB and RLIMIT_NOFILE 64 (russcore/Duck values [V]).
- **Environment:**
  - temporary cwd and a minimal env;
  - OMP/OPENBLAS/MKL threads set to 1;
  - stdout and stderr swallowed.
- **Output contract.** A rectangular 2D list (numpy accepted) of ints 0-9, at most 30×30. A load error (syntax error, or no `transform`) is reported for every input.
- **Imports.** numpy and the standard library only; scipy is not guaranteed in the py3.12 venv.
- **Scheduling.** Calls go through `asyncio.to_thread` with a semaphore of 16 and `nice -n 10`, so model code cannot starve the vLLM processes. Kaggle's 46 CPUs are idle during the Qwen phase [V].
- **Open check.** The Windows selftest exercised only the overall timeout. SIGALRM, the rlimits and the process-group kill must be checked on Linux in pre-flight (1.10).

### 1.7 Train-pair verification and overfit guards

- **Definition.** A program is *verified* when it reproduces every train output exactly **and** gives a valid grid on every test input. A chain stops at its first verified program.
- **Precision is the weak point.** Verified GPT-OSS programs were right on test 34% of the time, and 84 of the 97 wrong outputs had the right shape [V]. EXP-1 measures Qwen3.8's own P(correct | verified), and that measurement replaces the placeholder prior.
- **Cheap guards** (each adopted only if EXP-1 shows it separates verified-right from verified-wrong programs):
  - **(a) Numeric literals.** More than 14.5 numeric literals in the program means "suspect" (SOAR-NVARC paper notebook [C]).
  - **(b) Test-output sanity:**
    - the shape equals `expected_shape` whenever the train shapes follow a rule;
    - the output is not the test input unchanged, unless some train pair is identity-like;
    - the palette is a subset of the train-output palette plus the test-input palette. These invariants measured a 3.6% false-positive rate on eval in `arc/ensemble.py` [V 09-02].
  - **(c) Agreement (v9+ only).** Two independent verified chains with the same test grid. On GPT-OSS, agreeing pairs were right 10/13, while disagreeing first programs were right 3/30 [V]. It costs a second chain.

### 1.8 Attempt and answer selection

For each test output, the submission takes the two distinct grids with the highest estimated P(correct). Under pass@2 the slot order does not matter. Agreeing sources are combined by noisy-OR (port `merge_attempts`).

**Priors:**

| Source | Prior |
|---|---|
| NVARC attempt_1, by top-vote tier 1 / 2 / 3 / 4+ | 2/23, 1/42, 3/11, 18/39 [V] |
| NVARC attempt_2-only, same tiers | 0, 1/42, 2/11, 6/39 [V] |
| Qwen direct CoT, natural finish | 12/16 [V] |
| Qwen direct CoT, forced commit | 3/32 [V] |
| Verified program | the Jeffreys mean of EXP-1's measured P(correct \| verified) (placeholder 0.41) |
| Two agreeing verified programs | 0.77 placeholder until EXP-3 measures it |
| Conflicting verified programs | prior halved |
| Unverified program with train score ≥0.97 | 0.05 |

What these rules imply:
- **Votes ≤2:** both NVARC attempts are ~3% right, so any verified program with precision ≥0.1 takes a slot.
- **Votes ≥4:** NVARC's attempt_1 (46%) keeps its slot, and a verified program displaces attempt_2 (15%).
- **Votes 3:** the A3 rule from v6/v7 is unchanged for direct answers (a forced Qwen grid never replaces attempt_2).

### 1.9 Failure isolation

- **Three levels of try/except:** per job, per phase, and around the whole Qwen phase. Any exception falls back to the v5 direct path for the remaining time. The NVARC submission is always on disk first.
- **Atomic writes.** `submission.json` is rewritten atomically after every merge, as in v5.
- **Regression switch.** `--harness off` must reproduce v7 exactly. The v8 commit checks this: same server command, same records schema for direct jobs.
- **Commit mode.** It caps chains at 6,144 thinking tokens, so the sandbox and merge paths run inside the ~1 h commit.

### 1.10 Pre-flight fixes to the port before EXP-1 (~2 h, CPU)

1. **Per-request records:** timestamp, `usage.prompt_tokens`, `completion_tokens`, finish reason, iteration, and the cumulative task tokens at each candidate. EXP-1 needs these for DET and for the solves-vs-tokens curve.
2. **Linux sandbox test on the rental:**
   - an infinite loop is killed at 5 s;
   - a 5 GB allocation fails cleanly;
   - 10 forked children die with the process group;
   - 1 MB of stdout is swallowed.
3. **Limits and throttling:** add RLIMIT_CPU, RLIMIT_FSIZE and RLIMIT_NOFILE, the semaphore and the `nice`.
4. **Grid fallback.** An answer with no code block but a valid grid is kept as an unverified direct candidate.
5. **Garbage detector** (needed only for E1/E2):
   - Trigger: ≥32 consecutive `!`, or more than 30% CJK characters outside code.
   - Action: drop the response and retry once with a random `cache_salt` [V field in 0.27.1].
6. **Mock-server dry run** of `--eval` with canned completions on 3 tasks.

---

## 2. Engine stack

### 2.1 E0: the default for Mode R and for v8, exactly v5/v7

- **Bundle.** Our private kernel output `eeshsaxena/qwen38-vllm0271-py312`: uv standalone CPython 3.12 plus cp312 wheels; vLLM 0.27.1, torch 2.13.0+cu130 (Kaggle driver 580 / CUDA 13.0) [V v5 commit].
- **Command** (`qwen_phase.start_server`, unchanged):

  ```
  vllm serve $QWEN --served-model-name qwen38 --tensor-parallel-size 4 --kv-cache-dtype fp8 \
    --attention-backend TRITON_ATTN --max-model-len 81920 --max-num-seqs 24 --gpu-memory-utilization 0.94 \
    --reasoning-parser qwen3 --port 8000 --language-model-only \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2,"attention_backend":"TRITON_ATTN"}'
  ```

  Env: `VLLM_ATTENTION_BACKEND=TRITON_ATTN`, `VLLM_USE_FLASHINFER_SAMPLER=0`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, plus the offline flags.
- **No `--max-num-batched-tokens 8192`.** It was rejected in the v6 commit [V].
- **Measured on Kaggle [V]:**
  - KV pool 1,231,485 tokens, 15.03x concurrency at 81,920;
  - 340-342 tok/s over the full run, with a pure-decode median of 476.6;
  - prefill 1.7-2.1K tok/s under load.
- **Context fit.** The worst Mode R request is about 25K prompt + 32,768 + 6,144 ≈ 64K, under 81,920. The client clamps `prompt + max_tokens ≤ max_model_len − 16`, as `Runner.length_cap` does.

### 2.2 E1: prefix caching by flags only, on the bundle we already ship (Mode A; optional for Mode R)

- **Command.** E0 plus `--enable-prefix-caching --mamba-cache-mode align --no-async-scheduling`.
  - MTP 2 stays on ("2b").
  - Chunked prefill stays on; the default `MambaModelConfig` asserts it.
  - `Qwen3_5ForConditionalGeneration` selects mode `align`; mode `all` raises (`qwen3_5.py` 313-317) [V source].
- **Cache behaviour.** Granularity is the 1,600-token attention block [V v5 log line 177]. Each turn re-prefills its new tokens plus about 2.4K, because of the partial block and the whole block dropped for EAGLE (#52371) [M].
- **For Mode R** it also reuses the prefix of the forced-commit continuation, which is an exact extension of the prompt. That saves up to about 10-15% of Mode R's engine time [M].
- **Known risk [V issue #53912]:**
  - 0.27.1 gave 12 malformed responses in 4,800, against 0 in 4,800 on a later nightly.
  - Qwen3.8-27B-FP8 gave 16/288 bad responses with async scheduling, 0/288 with `--no-async-scheduling`, and 0/288 without MTP.
  - The #50729 race fix is not in 0.27.1, and its backport fails 1 of 4 hunks [V static dry-run]. We do not patch; the garbage guard plus a `cache_salt` retry handles single bad responses.
- **Adoption gates (EXP-2), all required:**
  - the log shows `Mamba cache mode is set to align`;
  - `Prefix cache hit rate` ≥60% on Mode A traffic from turn 2 (80% is the target);
  - unrecovered garbage 0, and ≤0.5% of responses need a retry;
  - KV pool ≥1.1M tokens;
  - generation tok/s ≥0.85x E0 at equal concurrency;
  - no engine errors.
- **Fallback "2a" (MTP off).** It is correct in three independent reports, but decode drops to 0.68x [V rental MTP2 1.46-1.48x]. Use it only if Mode A beats Mode R by more than 1.5x, which is unlikely.

### 2.3 E2: a vLLM 0.32.0 bundle (fallback for Mode A when E1 fails its correctness gate)

- **Versions [V wheel and PyPI metadata]:**
  - vllm 0.32.0 (released 2026-10-18). Wheel `vllm-0.32.0-cp38-abi3-manylinux_2_28_x86_64.whl`, sha256 `5e2ecdc5b0baf72921c288486417ca82778456a448e4fe60b62ee43c0dfc8611`, with sm_89 code, linking `libcudart.so.13`.
  - torch 2.13.0 (the same as today).
  - flashinfer-python 0.7.0.post1.
  - transformers ≥5.16.1,<5.20.
  - nvidia-cutlass-dsl[cu13] 4.8.0.
  - Python 3.12 (uv standalone, as today).
- **What it contains [V source]:**
  - #50729 and the 0.29-0.32 MTP+align fixes (#53945, #58368, #59759, #60533, #55601).
  - Prefix caching on by default for hybrids.
  - The fused CUDA GDN MTP decode kernel (`VLLM_GDN_DECODE_KERNEL=cuda`; Qwen3.8-27B meets its eligibility rules).
- **Bundle steps:**
  1. Copy `work_2026-10-07/wheelhouse312/build312.py` to `build312_v032.py`. Replace `vllm==0.27.1` with `vllm==0.32.0` on lines 19 and 32 and in the import check. Keep the `array.array[int]` import test.
  2. Push it as a private CPU+internet kernel, `eeshsaxena/qwen38-vllm0320-py312`. It uses no GPU quota; expect ~5-6 GB of wheels.
  3. On the rental: `pip install vllm==0.32.0` in a py3.12 venv, then run the E2 server, the 20-min garbage probe and a Mode A pilot.
  4. Kaggle commit smoke: a v8 copy pointed at the new bundle.
- **Command.** Same as E1. In 0.32 the flags are defaults, but keep them explicit. Expect the log lines `GDN spec decode kernel: cuda` and `Mamba cache mode is set to align`, and a KV pool ≥1.1M at 81,920.
- **Risks:**
  - It is 6 days old.
  - MRV2 is the default runner.
  - transformers 5.16-5.19 must parse the Qwen3.8 config.
  - Compile time is unknown.
  - #53919 and #48375 are still unmerged, so keep `--no-async-scheduling`.
- **Avoid 0.31.0**, including the public `eneskulak` wheelhouse: it predates #59759 and #60533 [V].

### 2.4 Rejected for this deadline

| Option | Why not |
|---|---|
| SGLang 0.5.21 | Needs a new client, server and bundle. fp32 GDN state slots cap concurrency at about 16-19. #17 lost submissions to 45-min startups [V] |
| llama.cpp, 4 replicas of Q4_K_M | Only 2-3 long sequences per L4. Q4 accuracy unmeasured. Third-party binary. 143-213 tok/s [M] |
| Merlin wheels (vLLM 0.30 fork) | Built by others, `gpu_tested=false`, Ada profiles untested |
| DFlash2 / DSpark drafters | 0.85-0.93x of MTP-2 on L4 [V round 2] |
| Flash-Next W4A16 | 0.9-1.0x tokens per byte; KV fits 12-14 sequences; licence unanswered [V round 2] |
| TP1 replicas of the 27B | FP8 does not fit 24 GB; W4 leaves about 4-5 GB of KV per GPU |

### 2.5 Fallback ladder

| Failure | Fallback |
|---|---|
| E2 fails | E1 |
| E1 fails its gates | Mode A off; Mode R on E0 |
| The harness fails at runtime | v5 direct path, in the same notebook |
| v8 fails on the LB | v7 family |

---

## 3. Budget math on 4xL4 in 12 h (~240 tasks, ~344 test outputs)

### 3.1 Token supply on Kaggle

**Rates:**
- **Mode R: plan at 340 tok/s.** That is the measured v5 full-run average, and Mode R requests have the same shape as v5's [V].
  - Mode R contexts are shorter: mostly 15-40K, at most ~64K.
  - Short-context decode is faster: on the rental, a plain decode step took 57.3 ms at short context vs 88.8 ms at 32K [V].
  - So 340-400 is possible [M].
- **Mode A on E1/E2: 270-300 tok/s** [M, engine `mt_throughput_model`].

| Config | NVARC | Harness/Qwen phase | Generated tokens, Mode R @340 | Mode A @285 |
|---|---|---|---|---|
| C1 (v8) | 420 min | ~261 min | 5.3-5.5M | 4.5M |
| C2 | 300 min | ~381 min | 7.8M | 6.5M |
| C3 | 240 min | ~441 min | 9.0M | 7.5M |
| C4 (pure) | 0 | ~690 min (10 min server, 12 min sweep, 8 min storage guard) | 14.1M | 11.8M |

The storage incident (loads of 20-60+ min reported 10-20..10-24 [V forum]) costs ~0.6M tokens per lost 30 min. The v6/v7 insurance copy is kept.

### 3.2 Conversations in flight and KV

- **Mode R: 24 chains in flight.**
  - Live context per chain = prompt (median ~8K, ≤25K with 3 earlier programs) + thinking so far (≤32K). The mean is ~25-30K and the maximum ~64K.
  - 24 × 28K ≈ 0.67M tokens, or 55% of the pool. The 24 × 64K worst case would preempt; v5 already carries that risk (15.03 full sequences vs 24 slots) [V]. Expect only rare tail preemptions.
- **Wall time per chain.** At 15.6 tok/s per sequence with 24 running [V], a 32K iteration takes ~35 min, and a failing 4-iteration chain ~1.8 h.
- **Mode A: 20 conversations,** trimmed at 48K, so ≤0.96M tokens.
- **Sandbox:** ≤16 concurrent processes, each 0.2-2 s; negligible against the engine [M].

### 3.3 Tokens per task (Mode R) [M; EXP-1 replaces these]

- **Per iteration:**
  - verified at iteration 1: ~15-35K generated, plus ~8K of prompt prefill;
  - each later iteration: ~15-30K generated, plus 10-25K of prompt prefill (no cache).
- **A failing chain** runs 4 iterations, about 95-110K generated (the budget is 110K).
- **Example mean.** If 30% of tasks verify at iteration 1, 15% at iterations 2-4 and 55% never: 0.30 × 28K + 0.15 × 65K + 0.55 × 105K ≈ **76K per routed task**.
- **DET (decode-equivalent tokens)** = generated + 0.17 × prompt tokens prefilled. Under load, prefill runs at ~2K tok/s against 340 tok/s decode, so one prefilled token costs about 0.17 of a generated one [V rates].
  - Mode R: DET ≈ 1.05-1.15 × generated [M].
  - G2c direct CoT: 3.07M DET for 2.617M generated tokens. The difference is 0.394M of prompts plus 2.251M of re-prefill for 32 forced commits [V traces].
- **Coverage:**
  - C1's 5.5M buys iteration 1 for ~150-180 tasks and almost no refinement.
  - C4's 14.1M buys iteration 1 for all 240 tasks (~7-8M) plus ~200 refinement iterations.

### 3.4 Score model and what it implies

**Calibration on v5 [M]:**
- Formula: public ≈ NVARC(T_switch) + 0.174 × S.
  - S = expected output-solves over the whole hidden run, at eval2 rates.
  - 0.174 = 0.58 public points per output (0.83 per task ÷ 1.43 outputs per task) × ½ (the public half) × α 0.6 (eval2-to-hidden shrink).
- Check: v5 = NVARC(420) 29.0 + 0.174 × (5.5M × 5.73 per 1M = 31.5) = **34.5**, against **34.44** actual [V].
- Short form: at direct-CoT efficiency, each 1M Qwen tokens is worth about **1.0 public point**.
- NVARC(300) ≈ 28.1 and NVARC(240) ≈ 27.0.
- Tokens beyond 5.5M go to harder outputs at about 0.55x the rate (blank-tier λ 2.3-4.5 per 1M vs 5.73 [V addendum]). This reproduces the addendum's finding that T420 vs T330 is a wash for direct CoT.

**e** = harness solves per DET ÷ direct-CoT solves per DET on the same outputs. EXP-1 measures it on G2c.

| Config | e = 1.0 | 1.25 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|
| C1, T420 (v8) | 34.5 | 35.9 | 37.3 | 40.0 | 45.5 |
| C2, T300 | 34.9 | 36.6 | 38.3 | 41.6 | 48.4 |
| C3, T240 | 34.4 | 36.3 | 38.1 | 41.9 | 49.3 |

- **Reading the table:** T_switch should drop below 420 only when e ≥ ~1.25.
- **Saturation:** the hybrid stays linear in e only while Qwen solves are well below the ~275 NVARC-failed hidden outputs. At e = 3, C3 implies 128 extra output-solves (47% of that pool), so the right-hand column is optimistic. **The hybrid tops out around 45-50.**

**What gold (~66.5-70) needs:**
- **Top-down.** Pure direct Qwen3.8-27B CoT over 12 h scores about 23 on the LB (#17: 22.50 / 23.33 with a forced commit at 49K [V]). Gold needs about 2.9-3.0x that in the same 12 h, so e ≈ 2.9 over the whole task distribution, in a near-pure harness (C4).
- **Bottom-up [M]:**
  - Score_pure ≈ α_p × 100 × (0.29 × f_easy + 0.71 × f_hard).
    - f_easy = fraction of NVARC-solvable outputs solved, at ≤20K tokens per task.
    - f_hard = fraction of NVARC-failed outputs solved, at ≤75K tokens per task.
  - With α_p = 1, gold needs f_easy ≈ 0.9 and f_hard ≈ 0.57.
  - With the α_p ≈ 0.8 that reproduces #17's 23 from our direct rates, it needs f_easy ≈ 0.95 and f_hard ≈ 0.75.
  - Our direct CoT gets f_hard = 0.31 on G2c at ~55K per output.
- **Both views agree:** gold needs the harness to solve **~2x as many hard outputs as direct CoT at about the same tokens per task**, solve almost all easy tasks cheaply, and run for nearly the full 12 h without NVARC. On G2c that means **≥27/48 at ≤3.2M generated tokens** as a minimum, and ~36/48 to be comfortable.
- **Other conditions:** a storage-incident-free run (#9 lost ~10 points to slow storage [V]), Kaggle throughput ≥340 tok/s for Mode R, and a private score that holds up. Bushi Liu: "the harness may be a little bit overfit to eval set" [V quote].

### 3.5 Probabilities (honest, subjective, anchored on the evidence above) [M]

| EXP-1 outcome | P | What follows | Expected best public by 11-01 |
|---|---|---|---|
| KILL (e < 1 or H ≤ 12) | 0.50 | Gold track ends 10-25; v5-family draws | 34-37 |
| MARGINAL / HYBRID-GO (e 1.0-2) | 0.35 | v8/v9 hybrid at C1-C3 | 36-43 |
| GOLD-ALIVE (H ≥ 27/48 within 3.2M) | 0.15 | v9/v10 near-pure (C4) | 45-60 |

- **P(gold) ≈ 0.15 × P(converted by 10-31 without a Kaggle failure, ~0.5) × P(the score reaches the moving line, given GOLD-ALIVE, ~0.4) ≈ 0.03.**
- P(some scored run ≥40) ≈ 0.25. P(≥45) ≈ 0.10.
- For scale, the LB on 10-23 had 64 teams at ≥40 and 48 at ≥45 [V]. Bronze/silver are already safe at 34.44: silver was ~32.64 on 10-24.

---

## 4. Day-by-day plan, 10-24 to 11-01 (UTC), with hard gates

**Resources:**
- **Rental 4xL4** (Vast, ~$1.12-1.30/h). About 18 h are needed in total: EXP-1 ~5 h, EXP-2 ~4 h, EXP-3 ~6 h, EXP-4 ~3 h, i.e. ~$20-24.
  - The current credit of $9-11 covers EXP-1 + EXP-2.
  - **Eesh:** redo `vastai tfa login` now. If G1 passes HYBRID-GO, top up ~$15.
  - Every rental session runs under an auto-stop watcher (the `scratchpad/watch_chain.sh` pattern: time cap plus credit floor). Rental throughput is ~1.15x Kaggle (400 vs 340-372 tok/s [V]); scale rental timings by 0.87.
- **Kaggle quota.** The v8, v9 and v10 commits plus one recommit come to about 8 quota hours (L4x4 is billed 2x). Check the remaining weekly quota first.
- **Submissions** (Eesh approves each one; submit at 00:05 UTC so results land ~15:00 the same day):
  - 10-25 and 10-26 stay v5-family: the gold track is not ready yet.
  - 10-27 to 10-31 go to gold-track versions only when their gates pass; otherwise v5-family draws.
  - 11-01 is the last safe slot.

| Date | Work | Hard gate |
|---|---|---|
| **Sat 10-24** | <ul><li>**Eesh:** `vastai tfa login`.</li><li>Pre-flight fixes (1.10) and mock dry run (CPU, ~2 h).</li><li>Rental up on E0: restart instance 54604662 if it still holds the model, else a fresh 4xL4 with `work_2026-10-07/qwen_box/setup.sh` + `serve.sh`.</li><li>Linux sandbox test, then a 3-task smoke.</li><li>EXP-1 phase A (~3-3.5 h), then phase B (~0.7 h).</li><li>In parallel, on CPU: push the vLLM 0.32.0 bundle-builder kernel (E2 insurance, no GPU quota).</li></ul> | **G0 smoke:** 3/3 tasks give a parsed code block, the sandbox evaluates, usage is counted, no HTTP errors. Otherwise fix before EXP-1. |
| **Sun 10-25** | <ul><li>Score EXP-1 offline and decide G1.</li><li>If HYBRID-GO or better: EXP-2 on the rental (~4 h). First the E1 probe (20 min: 96 G2c prompts × 2 rounds at a 16K cap, garbage counter, hit rate), then Mode A on the 43 tasks.</li><li>Build v8 = v7 + Mode R harness phase (C1: T420, code route per G1). CPU dry run, then push the v8 commit by ~20:00.</li><li>Slot: a v5-family draw if Eesh approves.</li></ul> | **G1** (section 5): KILL / MARGINAL / HYBRID-GO / GOLD-ALIVE. **KILL** stops the gold track; return to the addendum plan (A1 etc.). |
| **Mon 10-26** | <ul><li>Read the v8 commit; fix and recommit if needed.</li><li>Decide G2 (engine and mode) from EXP-2.</li><li>If GOLD-ALIVE, or HYBRID-GO with e ≥1.5: **EXP-3 rehearsal** on the rental (section 4.1).</li><li>Ask Eesh to approve v8 for 10-27 00:05.</li><li>Slot: a v5-family draw.</li></ul> | **G2:** Mode A replaces Mode R only if ρ_A ≥ 1.2 × ρ_R, H_A ≥ H_R and every E1/E2 gate in 2.2 passes. **G3 (v8 commit):**<ul><li>v7's criteria: 24/24 records, no `error` fields, hybrid ≥ NVARC-only, storage line present;</li><li>≥1 code chain finished with a sandbox result;</li><li>0 sandbox failures that killed the phase;</li><li>harness-phase generation ≥0.9x v7's tok/s;</li><li>final merge written ≥12 min before the end;</li><li>`--harness off` server command identical to v7's.</li></ul> |
| **Tue 10-27** | <ul><li>00:05: submit v8 (if approved).</li><li>Build v9 = the EXP-3 winner: T_switch 300, 240 or 0; confirm chains; Mode A if G2 chose it; engine per G2.</li><li>Push the v9 commit.</li><li>~15:00: read the v8 LB.</li></ul> | **G4 (v8 LB):** ≥33.0 with no error means the harness mechanics work on hidden data. <31 or an error: diagnose from the output logs; v9 is blocked until fixed. One draw has sd ~2.4, so G4 only catches breakage. |
| **Wed 10-28** | <ul><li>00:05: submit v9 (if approved and its commit passed).</li><li>EXP-4 on the rental: tune budgets, caps and routing for v10 (parameters only, no new code paths).</li><li>~15:00: read the v9 LB.</li></ul> | **G5 (v9 LB):**<ul><li>≥38: v10 scales up (more harness time; C4 if EXP-3 favoured it).</li><li>34-38: v10 = tuned v9.</li><li><34: v10 = the v8 config, or stop the gold track.</li></ul> |
| **Thu 10-29** | <ul><li>00:05: submit a v9 second draw (or a v5-family draw).</li><li>Push the v10 commit.</li></ul> | **G6:** the v10 commit meets the G3 criteria. |
| **Fri 10-30** | <ul><li>00:05: submit v10 (if approved).</li><li>~15:00: read the LB.</li></ul> | |
| **Sat 10-31** | **CODE FREEZE 23:59.** Bug fixes only. 00:05: second draw of the best gold-track config, if it leads. | No new code paths after 10-31 00:00. |
| **Sun 11-01** | Last safe slot, 00:05: a draw of whichever family has the higher expected private score. Results ~15:00. | |
| **Mon 11-02** | Pick two finals by hand before 23:59:<ul><li>**A** = the best scored gold-track run if its public score is ≥ the best v5-family run + 2; otherwise the second v5-family run.</li><li>**B** = the best scored v5-family run (34.44 or better).</li></ul> | Finals must be scored runs. |

### 4.1 EXP-2, EXP-3 and EXP-4 in one paragraph each

- **EXP-2** (rental, ~4 h; only after HYBRID-GO):
  - Start the E1 server, check the startup log lines, then run the 20-min correctness probe: 96 G2c prompts × 2 rounds at a 16K cap. The first round warms the cache and the second hits it. Count garbage.
  - Run a Mode A pilot on 10 tasks and read the hit rate from `/metrics`.
  - If the gates in 2.2 hold, run Mode A on the same 43 tasks. If E1 fails correctness, swap in E2 from the 0.32.0 bundle and repeat the probe.
- **EXP-3** (rental, ~6 h): one run of the v9 harness phase on all 120 eval2 tasks (172 outputs), in tier order.
  - NVARC votes and candidates come from `work_2026-10-07/qwen38/nvarc_eval2_peroutput.json`.
  - The run gets 345 rental-minutes × 0.87, which is the C4 budget scaled to half the hidden set.
  - Truncating the log at the C1, C2 and C3 token budgets gives the hybrid estimates. Scoring the harness grids alone gives the pure-C4 estimate.
  - Each estimate is scored on eval2 against the v5-equivalent: NVARC dumps plus G2/G2c direct results in v5 routing order.
  - **Adoption rules:**
    - The pure harness replaces the hybrid only if C4's eval2 score is ≥ the best hybrid + 3.
    - T_switch < 420 is adopted only if its eval2 score is ≥ C1's + 1.
- **EXP-4** (rental, ~3 h): parameter sweeps on the 43 + 20 tasks, using logged replays where possible: caps, BUDGET, iteration-vs-new-task priority, and spaced digits vs JSON.

---

## 5. EXP-1: the smallest first experiment (≤1 day)

**Question.** Per GPU-hour on eval2, does a train-verified code harness (Mode R) beat our single-sample long CoT?

**Set.** The 43 eval2 tasks behind the 48 NVARC-failed outputs with G2c traces (`gold/duck_harness/port/meas_g2c_tasks.txt`). Order them so the 21 code-routed tasks (23 outputs, `meas_g2c_tasks_routed_code.txt`) run first; that allows a partial read after ~1.5 h.

**Baseline (paired, same model, same vLLM 0.27.1, same sampling; 60K think cap + forced commit) [V G2c traces]:**
- **15/48 correct:** natural finishes 12/16, forced commits 3/32.
- **Tokens:** 2.617M generated, 0.394M prompt tokens, and 2.251M forced-commit re-prefill tokens, so 3.07M DET [M].
- **Rates:** 4.9 correct per 1M DET (5.73 per 1M stage-1 tokens).
- **Subsets:** code-routed 3/23 at 1.304M; direct-routed 12/25 at 1.255M.
- **Engine time:** about 2.1 full-load engine-hours on the rental at ~400 tok/s, i.e. about 7.0 correct per engine-hour.

**Server.** E0 with the exact v5 flags, 24 in flight, on a rented 4xL4.

**Commands:**

```
# phase A (~3-3.5 h)
python -I arc_code_harness.py --eval --mode R --base-url http://127.0.0.1:8000/v1 --model qwen38 \
  --template $QWEN/chat_template.jinja --challenges arc-agi_evaluation_challenges.json \
  --solutions arc-agi_evaluation_solutions.json --task-list meas_g2c_tasks_ordered.txt \
  --concurrency 24 --hours 4 --out exp1_R.jsonl
# plus vLLM /metrics every 10 s -> exp1_metrics.jsonl (generation/prompt token counters, running/waiting, KV use)
```

**Phase B (~0.7 h): cap replay.** Every iteration-1 trace that ran past 8K, 16K or 24K thinking tokens is replayed with the trace truncated at that point + `FORCE_COMMIT_CODE` (6,144 tokens), then evaluated.
- This gives the code-mode cap curve that sets CAPS for v8/v9.
- It also answers the addendum's A2 question (code-commit at the forced point) for free.

**Cost.** At most 4.7M generated tokens; expected 2.5-3.5M. About 5 h with setup, ~$6-7.

**Metrics:**
- **H** = correct test outputs from the harness alone: pass@2 over its two top-ranked distinct grids (`code_ranked`).
- **DET_H** = generated tokens + 0.17 × prompt tokens, from `usage`.
- **ρ** = (H / DET_H) ÷ (15 / 3.07M). This is the per-GPU-hour ratio; it is tail-free because the run's own full-occupancy tok/s cancels.
- **Secondary:**
  - verified precision P(correct | verified);
  - ρ per bucket (≥600 vs <600 expected cells);
  - conditional solve rate of each iteration;
  - tokens per verified solve;
  - whether the literal count separates right from wrong verified programs;
  - sandbox errors;
  - full-occupancy tok/s against G1/G2's 389-400.

**Pre-registered thresholds (G1):**

| Verdict | Condition | Action |
|---|---|---|
| **KILL** | ρ < 1.0, or H ≤ 12 | Gold track over |
| **MARGINAL** | 1.0 ≤ ρ < 1.25 | Ship code only for buckets with bucket ρ ≥ 1.5, and only if the code-routed subset reaches ≥6/23 at ≤1.5M (the harvest gate); otherwise KILL |
| **HYBRID-GO** | ρ ≥ 1.25, H ≥ 15, verified precision ≥0.5, and no sandbox failure that lost a result | Build v8 (C1); choose C2/C3 for v9 from the 3.4 table |
| **GOLD-ALIVE** | H ≥ 27/48 within ≤3.2M generated tokens (≤75K per task), and precision ≥0.6 | Also run **EXP-1b**: 20 NVARC-solved eval2 tasks; pass = ≥18/20 outputs at a mean of ≤25K tokens per task. Plan C4/near-pure for v9/v10 |

**Error rates [M, binomial on 48 outputs]:**
- If the harness is really no better (true rate 31%): P(passing HYBRID-GO) ≈ 0.10-0.15. A false GO is then caught by the v8 LB at G4.
- If its true rate is 60%: P(GOLD-ALIVE) ≈ 0.75.

**If the Vast 2FA cannot be done.** Run the same script in a Kaggle measurement notebook (v5 bundle server, internet off). Limit it to the 21 code-routed tasks + 11 direct-routed tasks (32 tasks, ~2.5 h wall, ~5 quota hours). The verdict then uses the same thresholds scaled to that subset (baseline on those 32 recomputed from the G2c traces).

---

## 6. Risks and kill switches

1. **No public top-band ARC-AGI-2 harness exists.**
   - Duck and the Milestone-2 solutions are ARC-AGI-3 game harnesses, and Tufa's ARC-AGI-2 entry is private [V].
   - We are designing from the ARC3 lineage, Poetiq and one #97 notebook.
   - Kill switch: G1.
2. **Low verified precision.** A train-passing but wrong program can push out a correct NVARC attempt.
   - Kill switch: the measured prior in `merge_attempts`, plus guards adopted only on evidence (1.7).
3. **Forced-commit code is poor.** Direct forced-commit precision is only 3/32 [V].
   - Kill switch: the phase B cap curve; caps are lowered if early commits verify better per token.
4. **Mode A garbage on E1** (#53912).
   - Kill switch: the 2.2 gates, the garbage guard, and E2 as the fallback. Mode R never depends on it.
5. **Model code competing with vLLM for CPU.**
   - Kill switch: semaphore 16, `nice`, rlimits. The Linux check runs in pre-flight.
6. **Kaggle-side failures.** The storage incident is still active, and "Notebook Threw Exception" runs are not refunded.
   - Kill switch: v6/v7 storage insurance, try/except at three levels, and the `--harness off` regression path.
7. **Time.** About 7 days remain to the freeze, and #17 needed ~12 days from his "simple harness" remark to a first harness score [V].
   - Kill switch: every version is one parameter set away from the v7 code path. The v5 family keeps one final pick.
8. **Eval2 overfit.** Thresholds are fixed now (pre-registered). The private LB decides medals, and the final picks follow the 4 rule.

---

## 7. Evidence index

| Item | Location |
|---|---|
| Harness port, adapter, task lists, rendered prompts | `gold/duck_harness/port/`, `gold/duck_harness/notes/rendered_examples/` |
| pivotools stats (precision, agreement, by size) | `gold/duck_harness/web/pivotools_hf/gpt_oss/`, `notes/pivotools_cot_vs_repl_by_size.txt` |
| Qwen3.8 by output size; G2c baseline by route; routing check; prompt tokens by format | `gold/duck_harness/notes/` |
| Source licences and loops | `gold/duck_harness/notes/sources.json`, `notes/repo_commits.txt` |
| Engine launch configs and throughput model | `gold/engine/recommended_flags.txt`, `mt_throughput_model.py`, `mt_throughput_model_output.txt` |
| vLLM 0.27.1 / 0.32.0 source, wheel files, issue #53912, backport results | `gold/engine/src/`, `src/v0320_whl/`, `issues/`, `backport/` |
| Kaggle code-agent notebooks and engine assets | `gold/kaggle_assets/kaggle_assets_extract_1024.json`, `pulled_prev/`, `logs/`, `datasets/` |
| Forum synthesis and verified quotes | `gold/forum_harness/analysis/forum_harness_synthesis.json`, `harness_quotes_verified.json` |
| G2c traces (baseline) and NVARC eval2 per-output data | `work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl`, `work_2026-10-07/qwen38/nvarc_eval2_peroutput.json` |
| Current client and builder (v7 sources) | `work_2026-10-07/hybrid/qwen_phase.py`, `build_hybrid.py`; bundle builder `work_2026-10-07/wheelhouse312/build312.py` |
| Rental scripts | `work_2026-10-07/qwen_box/` (`setup.sh`, `serve.sh`, `g2c.py`, `bench.py`) |
| Round-2 addendum (A1/A3, MEAS-1, v5/v6/v7 specs) | `work_2026-10-23/ENDGAME_ADDENDUM_R2_2026-10-23.md` |
