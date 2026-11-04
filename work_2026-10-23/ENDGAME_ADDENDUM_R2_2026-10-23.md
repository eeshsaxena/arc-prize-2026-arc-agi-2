# ENDGAME PLAN ADDENDUM (round 2), ARC Prize 2026 (ARC-AGI-2)

Written 2026-10-23 ~16:50 UTC. Read with `ENDGAME_PLAN_2026-10-23.md`; this file overrides it where they conflict.

**Labels.** Same as the first plan:
- **[V]** verified from a primary source this session: file, log, API or source code.
- **[M]** output of our own budget model. Its deltas get the ×0.6 shrink unless stated.
- **[U]** unconfirmed: forum hearsay, third-party, or not yet observed in a run.

**User decision (10-23), respected throughout:**
- No resubmissions.
- We only push new versions and commit-test them.
- Any submission happens only if Eesh approves it later.

Nothing below submits anything. Where a submission would matter, the text says "if Eesh approves".

---

## 0. What changed since the first plan (one screen)

1. **v5 (`eeshsaxena/arc-agi2-hybrid-v4b` version 5) passed every commit criterion [V].** Source: our own kernel output, fetched 16:31 UTC into `research2/addendum_checks/v5_commit/`.
   - Commit eval: NVARC only 3 → hybrid 4. NVARC debug 2.5/4.
   - Server up in 7.3 min. KV pool 1,231,485 tokens. Maximum concurrency at 81,920 tokens: 15.03x.
   - `PROBE_STAGE2 OK`: 64,740-token prompt + trace, 444-token answer, 64 s.
   - 24/24 records parsed, 0 errors, 49/49 HTTP 200. 342 tok/s. Weights loaded in 34.9 s. Total run 51 min.
   - v5 is now a ready candidate **if Eesh approves a submission**. Nothing else is needed.
2. **v5's expected true mean is about 34.5 (90% band about 32-37), not 35-37** (section 4.1). The two adversarial checks disagree on where v5's gain comes from:
   - `adv_v5` gives +2.0 over v3, mostly from T420.
   - `adv_tswitch` finds T420 a wash once v5 has its 60K cap.
3. **Round 2 found one lever that survives and one gated option.**
   - **A1, abort-if-no-progress at 32K** (an adaptive thinking cap): about +0.4 (range -0.3 to +1.0).
   - **A2, code-commit at the forced-commit point:** expected value +0.3. It is worth +1.5 to +2.5 if its gate passes, but P(pass) is about 0.15-0.25.
   - Two small free items: **A3**, a merge rule for 3-vote outputs, and **A4**, the commit wording A/B.
   - Every other round-2 lever is dead (table in 3.7).
4. **One measurement session, MEAS-1, settles A1, A2, A4 and the 60K-cap question together.**
   - It costs about 3.3 h of 4xL4: about $4-5 on Vast (Eesh must redo `vastai tfa login`), or about 7 Kaggle quota hours.
   - v6 can be commit-tested by 10-25/26, and v7 (A2) only if its gate passes.
   - The code freeze stays at 10-29.
5. **What the 40-88 band most likely runs.** Code-executing agent harnesses on Qwen3.8 (27B or Flash-Next), on newer serving stacks, for the full 12 h, without NVARC; at the very top, trained or distilled models.
   - Confidence about 0.6.
   - None of it can be ported by 10-29.
6. **Verdict.** Beating 36-38 **in expectation** is not realistic:
   - P(true mean of our best buildable config ≥36) is about 0.27-0.33, and ≥38 about 0.04-0.08.
   - A public 36-38 is possible only as a lucky draw: about 0.36-0.40 per v6 draw for ≥36, about 0.15-0.18 for ≥38.
   - Draws require submissions, which are Eesh's call.

---

## 1. What the 40-88 band most likely does, and how far that is from us

### 1.1 Facts (verified)

| Fact | Source |
|---|---|
| Of the 64 top-80 teams that ever reached 40, **60 got there after 10-01**: 9 in 10-01..10-07 and 51 from 10-08 on. Only nvbanana, rabbithole, Tufa and Yi-Chia were above 40 before. The ARC-AGI-3 Milestone-2 solutions (Tufa's Duck Python-REPL harness on Qwen3.8-Flash-Next) went public 09-30/10-01 | [V] `research2/top_band_forum/analysis/jump_dates.txt` (huikang LB history); ARC3 topic 744792 |
| Public Kaggle assets of top teams show three model recipes: **27B FP8 + DFlash2/DSpark drafters** (#9 amn, 72.50); a **27B Q4_K_M GGUF for llama.cpp on sm89** with an imatrix built on ARC train tasks (#14 Sakayori, 68.06); **Flash-Next W4A16** (#17 ~180 GB read at start, #28 dfranzen, #35 codjjj). #2 Yi-Chia has an on-policy-distilled 32B with its own DFlash drafter | [V] `research2/top_band_forum/raw/owner_assets.json`, `analysis/team_map_top100.csv` |
| Team codjjj (#35, 53.47; member gravity20) runs Flash-Next on a **private custom vLLM build** ("0.30.0+merlin252.sm89", PP2×TP2, max_num_seqs 8, built on a Vast 4xL4 on 10-18/19), not public vLLM. Its compile-cache dataset describes itself as being for "hybrid v47"; what the hybrid combines is [U] | [V] `research2/top_band_forum/raw/assets/g_cache/KEYS.txt` lines 1-3; `raw/assets/gravity20_qwen38-flash-next-merlin-compile-cache/dataset-metadata.json` |
| #17 scored 22.50 / 23.33 with **our harness class**: single-pass Qwen3.8-27B with a forced commit after about 49K tokens. He then called pure reasoning token-inefficient, said a simple harness would solve many more tasks, and reached 65.97 | [V] forum 745787 msg 3532928 |
| nvbanana (#3) had 70+ before Qwen3.8 existed and iterates on trained checkpoints | [V] 745787 msg 3532725; 747088 msg 3534923 |
| mikelou1 (#12) is not an NVARC ensemble; Bushi Liu (#14) runs as many attempts as fit in 12 h; top runtimes are 700-735 min | [V] 748082, 749415; huikang runtimes |
| Identical reruns of #20 vary by only about ±0.4 (ours about ±2.4), and the storage slowdown cost #20 6.3-7.0 points, #9 about 10, Tufa 5-10. So these methods are **throughput-bound and aggregate over many samples** | [V] 751344 posts |
| Counter-evidence. Public Qwen3.8 tool and REPL notebooks score only 10-21, and madarshbb's Duck-style REPL agent was never submitted (in his probes, failed attempts burned 30-73K tokens without submitting). Hieu Vy scored 8.61 with Qwen Flash vs 26.81 with 27B. External REPL-vs-CoT studies **lose** per unit cost for strong reasoners (median 0.55x) | [V] `research2/notebooks_new/`, `research/c5_verify/nb/madarshbb_*`, 748082 msg 3536521, `skeptic_codemode/sk_codemode_output.txt` |
| Our serving stack cannot run a multi-turn agent cheaply: `enable_prefix_caching=False` on the hybrid GDN model, prefix-cache hit rate 0.0%, re-prefill at about 2K tok/s. A 10-turn REPL would cost about 1.85x per output | [V] v4 and v5 `vllm_server.log` line 22; `skeptic_codemode` |

### 1.2 Inference (with confidence)

| Recipe | LB band | Confidence | Can we copy it by 10-29? |
|---|---|---|---|
| **R1.** Qwen3.8 (27B FP8/INT4 or Flash-Next) behind a code-executing harness (REPL or train-pair verification), many attempts, full 12 h, no NVARC, on a newer or custom engine where multi-turn prefix reuse works | 55-75 | ~0.6 | **No.** It needs a new engine stack (vLLM ≥0.31 / SGLang / custom sm89 build) plus a REPL harness: 1-2 weeks, high start-failure risk |
| **R3.** Trained or distilled models with custom drafters (#2, #3, likely #1) | 75-88 | ~0.5 | No |
| **R2.** Several single-L4 quantized 27B replicas (no TP all-reduce) with many attempts | part of 55-70 | ~0.35 | No: a llama.cpp/GGUF stack is unverified on our image, with Q4 accuracy loss unmeasured |
| **R4.** NVARC + Qwen3.8 hybrid, our class (Anil "35 → 45" [U]; codjjj's "hybrid v47" Flash-Next/Merlin stack at 53.47 [U]) | 40-53 | ~0.6 | Partly. We run the 27B version; the gap is harness efficiency and engine |

### 1.3 Distance from us

| Quantity | Value |
|---|---|
| Our standing | 31.53 public, #442 of 3,214 at 15:36 UTC |
| True mean of the 31.53 config [M] | ~33 |
| v5 expected [M] | ~34.5 |
| Public lines at 15:36 [V] (LB CSV) | bronze cutoff 31.81 (rank 321), silver 32.64 (rank 159), top-100 34.44 |
| Teams at ≥35 / ≥36 / ≥38 / ≥40 / ≥45 [V] | 94 / 86 / 70 / 64 / 48 |

- **To 40:** our hybrid needs DEEP ×1.24 (better per-sample solving) or FAST ×1.52 (more tokens) at α 0.73. At α 0.6 that becomes ×1.5 or ×2.1 [M, `budget_math/bm6_requirements_output.txt`]. bm6 counts from its own 37.25 base, so from a 34.5 base the true requirement is a bit larger.
- **To 45:** DEEP ×1.69 or FAST ×3.06 at α 0.73. At α 0.6: DEEP ×2.95 or FAST ×5.2.
- **To about 65 as pure Qwen:** about 2-2.5x per-sample accuracy **and** about 2x or more throughput [M].
- Our Qwen phase gets about 5.5M tokens in about 261 min at T420. R1 implies about 25-35M [U].

Bottom line: the band is not one trick away. The gap is the harness and the engine together.

---

## 2. Trace-mining results (48 G2c traces, 60K cap, plus round-2 re-checks)

Data:
- traces: `work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl`
- replays: `g2c_replay.jsonl`
- scripts: `research2/trace_mining/`, `research2/budget_math/`, `research2/methods_external/`
- my re-checks: `research2/addendum_checks/`

**Re-check of the token positions [V].** Trace mining estimated token positions from character offsets because it found no tokenizer. The real Qwen3.8 tokenizer is at `work_2026-10-23/qwen38_tokenizer/`. Re-tokenizing every `stage1_text` matches the recorded `stage1_tokens` to within 2 tokens (min -2, max 0, median 0). With exact positions, the headline abort rule is unchanged (`addendum_checks/trace_mining_exact.py`, `trace_mining_output.txt`).

| # | Finding | Number | Status |
|---|---|---|---|
| 1 | Extractor sanity: it recovers the harness answer on natural finishes, and finds gold in the answer of every natural-correct trace | 16/16; 12/12 | [V] |
| 2 | Gold grid written anywhere in a **failing** trace | **0/33** | [V] |
| 3 | Gold written in the reasoning of solved traces | 11/15 | [V] |
| 4 | Where natural-correct traces first write gold (fraction of the trace, exact tokens) | min 0.69, median 0.93, max 0.97 | [V] |
| 5 | Verification tail after the first gold write | 20.7K tokens = 0.8% of stage-1 tokens | [V] |
| 6 | Forced commits: share of tokens and solves at 60K | 76-77% of tokens, 3 of 15 solves (natural finishes: 12 of 16 correct) | [V] |
| 7 | Replace the forced commit with the last full-size grid in the trace (deployable shape) | 13 vs 15 at 60K; 7 vs 12 at 48K | [V] refuted |
| 8 | Early stop after K identical full-size grids | K=2: -7 solves for -11.8% tokens; K=3: -6 for -8.2% | [V] refuted |
| 9 | Second attempt taken from the trace (when NVARC has no candidate) | +0 at 40K, 48K and 60K | [V] refuted |
| 10 | Checkpoint commits (32K + 60K as two attempts) | +1 of 48 (981571dc, sampling noise); hindsight best over all 6 commit points 16 vs 15 | [V] not worth it |
| 11 | Failure taxonomy at 60K (33 failures) | 25 cap-hit and never wrote a full-size candidate; 3 cap-hit with far candidates (14-31 cells off); 1 near miss (35ab12c3, 2 cells); 2 natural with the right shape but 18/76 cells wrong; 1 natural with the wrong shape; 1 natural malformed | [V] |
| 12 | Gold rows that differ from the input and were ever written | solved traces ≥0.76; 22 of 29 failing cap-hit traces wrote none | [V] |
| 13 | Output size: solved at ≥600 cells vs smaller | G2c 1/20 vs 14/28; G2 (45K) 6/31 vs 20/67 | [V]; routing on it is low-confidence (mixed-sign reorder sims) |
| 14 | Share of thinking characters that is manual grid bookkeeping (≥2 coordinate/row/col references per line) | 55% (forced 59%, natural 48%); higher share at 24K predicts failure, AUC 0.31 | [V] regex heuristic |
| 15 | **Abort-if-no-progress at 32K, M=1** (in-sample, exact tokens) | fires on 20 traces; solves 14 vs 15 (loses 80a900e0); tokens 2.050M vs 2.617M (**-21.7%**) | [V] |
| 16 | Same rule, measured in engine-seconds (throughput falls with context, 1/(a+b·ctx) fitted to the rental bench) | **-26.3%** with a 32K commit, **-33.3%** with no commit; solves per engine-hour **1.27x / 1.40x** | [M] `addendum_checks/abort_gputime_output.txt` |
| 17 | Same rule on the **low-vote tier** (votes 1-3, n 21, which is v5's whole Qwen budget) | 9 aborts, **0** of them would have solved by 60K; the tier's base is 8 solves | [V] `abort_cv_output.txt` |
| 18 | Same rule on NVARC-blank outputs (n 22) | 11 aborts, 1 would have solved (80a900e0) | [V] |
| 19 | Leave-one-out CV over 12 rules plus "off". Net = solves change + λ·tokens saved, where λ is the reinvested solves per token | +0.65 / +2.22 / +1.20 / +2.13 solves per 48 at λ 2.3 / 4.5 / 5.73 / 7.0 per 1M; the 32K/M3 rule is picked 44-46 times | [M] `abort_cv_output.txt` |
| 20 | Pre-registered 32K/M1, bootstrap of its net | P(net < 0) = 0.30 / 0.08 / 0.04 / 0.01 at λ 2.3 / 4.5 / 5.73 / 7.0 | [M] |
| 21 | Break-even rate for the rule (P(solve by 60K given the rule fires)) | 6.5% at λ 2.3, 12.8% at λ 4.5, 16.2% at λ 5.73; observed 1/20 (Jeffreys P(true rate > break-even) = 0.45 / 0.15 / 0.07) | [M] |
| 22 | NVARC attempt_2-only correct, by top-vote tier (V100 eval2 dumps) | 1 vote 0/23; 2 votes 1/42 (2.4%); **3 votes 2/11 (18.2%)**; 4+ 6/39 | [V] `addendum_checks/nvarc_a2_by_votes_output.txt` |
| 23 | Qwen forced-commit precision vs natural finish | forced 9/72 (G2), 3/32 (G2c); natural 16/25, 12/16 | [V] |

**What the traces mean:**
- Once a trace fails, nothing inside it can be salvaged: rows 2, 7, 8 and 9.
- The forced commit is already the best way to extract an answer from a stuck trace.
- The only budget lever the traces support is **stopping stuck traces early and spending their engine time on other outputs** (rows 15-21).
- The only quality lever they suggest is **letting code do the grid bookkeeping** (rows 11, 13 and 14). That one is untested for Qwen3.8 (A2).

---

## 3. Ranked new levers that survived verification

Unit costs:
- One Kaggle commit is about 51-70 min of L4x4, i.e. 2-2.3 quota hours.
- The rental is about $1.1-1.5/h for 4xL4.
- "Ready" means a commit test can run within 1-3 days.

### 3.1 A1. Abort-if-no-progress at 32K (adaptive cap): **+0.4 (range -0.3 to +1.0), P(gain > 0) ≈ 0.7. Ready: yes, 1-2 days**

**Rule (frozen, exactly as simulated).** At 32,768 generated thinking tokens, a trace that is still thinking is checked once. It is aborted if it has written **0 distinct new rows** of the expected output width, where:
- **New rows** are rows not found in any prompt grid, with at least 2 cells, parsed by `grid_extract.parse_row_line`.
- **Expected output width** comes from the train-pair shape rule (same-as-input / constant / ratio). If the shape is unknown, rows of any width count, so the rule almost never fires.

On abort:
- **votes ≥1:** close the stream and keep NVARC's attempts.
- **votes = 0:** close the stream, then force-commit with `--sweep-answer-cap`, which costs little.

**Why the gain is corrected down from the round-2 +0.5 to +0.9:**
- In v5 the freed time buys outputs past the low-vote tier. v5 covers about 56 outputs per half against about 55 low-vote outputs per half [M, bm4/bm9], so λ is the blank-tier rate, about 2.3-4.5 per 1M.
- At that λ, the in-sample net is +0.3 to +1.55 solves per 48, and LOO gives +0.65 to +2.2.
- The engine-time saving (26-33%) is larger than the token saving (22%), which pushes the estimate back up by ×1.2-1.5.
- Converted with bm's 0.31 points per hidden solve: +0.2 to +1.0, central **+0.4**.
- Side benefit, not priced: shorter average contexts relieve the 81,920 KV pool, which holds 15.03 full sequences against 24 concurrent, and so reduce preemption risk. That is the main unmeasured risk of the 60K cap (`adv_v5`).

**Implementation against `work_2026-10-07/hybrid/qwen_phase.py` (v5 text), about 80 lines, default off:**
1. **Top of the file (after line 34).** Vendor `parse_row_line` and its regex constants from `research2/trace_mining/grid_extract.py` (lines 1-67), and `expected_shape` from `research2/trace_mining/trace_mining.py` (lines 40-56). Add `def new_rows(text, W, prow)`, which returns the set of row tuples from `parse_row_line` over `text.split("</think>")[0]`, excluding rows in `prow`, keeping only `len ≥ 2` and `len == W` when `W` is set.
2. **`Runner.__init__` (lines 196-200).** Add `self.modes = {}` and `self.n_abort = 0`.
3. **`stream()` (lines 213-234).** Add a parameter `watch=None`.
   - In the request body (line 215), use `"stream_options": {"include_usage": True, "continuous_usage_stats": True}`. vLLM 0.27.1 supports this [V, `research/c4_skeptic/raw/v0271/vllm_entrypoints_openai_engine_protocol.py` line 286], so `st["tokens"]` updates on every chunk through the existing line 228-229.
   - After line 231, add:
     `if watch and not st.get("checked") and st["tokens"] >= self.a.abort_at: st["checked"] = True; if not watch(st["text"]): return "abort"`
   - Returning inside `async with` closes the HTTP stream, and vLLM aborts the request on disconnect. This is the same mechanism our deadline sweep already relies on [V, `vllm_entrypoints_serve_utils_api_utils.py` lines 37-82].
   - Fallback if usage is missing: once `len(text) > 1.7 × abort_at` characters, tokenize locally with `self.tok`. Characters per token vary from 1.76 to 3.35 across traces (mean 2.54) [V], so a fixed character threshold cannot be used.
4. **`solve()` (lines 260-287).**
   - Build the watch before line 269, only if `self.a.abort_at > 0`: compute `(W, prow)` once per key (expected-shape width, and the set of all prompt-grid rows), then `watch = lambda t: "</think>" in t or len(new_rows(t, W, prow)) >= self.a.abort_min_rows`.
   - Pass `watch` to `stream`.
   - After line 270, add: `if fin == "abort": self.n_abort += 1; rec.update(mode="aborted"); self.inflight.pop(key, None)`. Then, if `rec["votes"] == 0`, call `commit(prompt, st, self.a.sweep_answer_cap)` and `finish`; otherwise `self.records.append(rec)`. Return.
5. **`finish()` (line 253).** Add `self.modes[key] = rec.get("mode")`, which A3 uses.
6. **argparse (lines 370-398).** Add `--abort-at` (int, default 0 = off), `--abort-min-rows` (int, default 1) and `--no-abort-commit-blank`.
7. **Final log (line 361).** Add `aborted {run.n_abort}`.
8. **`build_hybrid.py` cell 10 (line 97).** For commit mode, add `--abort-at 6144` to `qwen_extra`, so the 14-17K smoke caps exercise the path. For rerun mode, add `--abort-at 32768` **only if MEAS-1 passes**.

**Cheapest decisive test: MEAS-1** (3.6). Apply the frozen rule offline to about 56 new holdout traces.
- **Adopt if all of:**
  - at most 2 of the shadow aborts would have solved by 60K;
  - at least 15% of generated tokens saved;
  - the pooled G2c + holdout net at λ = 3 per 1M is above 0.
- **Power:** with about 23 expected aborts, P(adopt | true false-abort rate 5%) = 0.89 and P(adopt | 16%) = 0.26.
- **Kaggle commit (mechanics only):** at least 1 `aborted` record, no `error` fields, 24/24 records, and the server's Running count drops after the abort.

### 3.2 A2. Code-commit at the forced-commit point (single turn, verified on the train pairs): **EV +0.3 (range -0.3 to +1.0); +1.5 to +2.5 if the gate passes; P(pass) ≈ 0.15-0.25. Ready: 2-3 days, gated**

**Why it could work:**
- 25 of the 33 failures hit the cap without ever writing a full-size grid.
- Outputs of 600+ cells solve 1 in 20.
- 55% of the thinking is cell bookkeeping.
- `skeptic_codemode` read the tails of 15 large cap-hit traces: about 7-8 had a rule in hand and were applying it by hand.

**Why it may not:**
- About half the stuck traces are still searching for the rule.
- Forced precision is about 10%, so many of the rules in hand are wrong.
- External code harnesses lose per unit cost for strong reasoners (median 0.55x).
- Qwen3.8 has never been measured writing ARC code with no further thinking.
- The multi-turn REPL variant is dead on our stack (no prefix cache; ×1.34-2.84 cost).

**Implementation (v7, against `qwen_phase.py`):**
- Add `CODE_COMMIT` next to `FORCE_COMMIT` (line 33): a closing sentence that asks for a Python `def transform(grid)` implementing the best hypothesis so far, then the output grid, ending in `</think>\n\n`.
- In `commit()` (line 239), use `CODE_COMMIT` when `--code-commit` is set; the answer cap stays 6,144.
- In `finish()` (line 253):
  1. Take the last fenced python block.
  2. Run it with `asyncio.to_thread(verify, code, task, test_input)`. `verify` calls `subprocess.run([sys.executable, "-I", "-c", RUNNER], input=json, timeout=10, preexec_fn=RLIMIT_AS 2 GiB)`. RUNNER `exec`s the code in a fresh dict and prints `transform(x)` for every train input and the test input as JSON.
  3. If every train output matches exactly and the test output passes `valid_grid`, answer with the program's output and set `rec["code"] = "pass"`.
  4. Otherwise answer with `parse_grid` of the direct grid in the same answer and set `rec["code"] = "fail" | "none"`.
- Optional, from `neomiemgn/paper-track-soar-nvarc`'s MIT-0 code: reject a "verified" program that has more than 14.5 numeric literals.
- About 60 lines. Every new step must sit inside try/except (Notebook Threw Exception is not refunded).

**Cheapest decisive test (no new reasoning needed):**
1. **Free CPU pre-screen first.** Dry-run the sandbox and parser on a mock answer.
2. **Commit-stage replay inside MEAS-1.** Use the same truncated traces with paired arms: control FORCE_COMMIT vs CODE_COMMIT. Truncations:
   - the 32 G2c forced traces at their cap;
   - the 20 G2c abort candidates at 32K;
   - all new holdout cap-hit and abort traces.

   That is about 100 paired cases.
3. **Go** if all of: at least 3 net rescues; at most 1 false override (a verified program wrong where the control was right); 0 sandbox crashes; median answer no more than +2K tokens.
4. **Kill** if net rescues are 1 or fewer. Track B then dies entirely, including the REPL.

The rest of the plan's 10-27 98-output A/B gate is replaced by this cheaper and better-powered test (the old gate passes a null lever about 1 time in 7; `skeptic_codemode`).

### 3.3 A3. Finish-mode-aware merge for 3-vote outputs: **+0 to +0.1, free. Ready: yes (fold into v6)**

Evidence [V]:
- NVARC's attempt_2 alone is right on **18.2%** of 3-vote outputs (2/11), against 0-2.4% at 1-2 votes.
- A Qwen forced commit is right about 10% of the time; a natural finish 64-75%.
- So on a 3-vote output, a forced Qwen grid should **not** replace NVARC's attempt_2, while a natural one should.
- This only matters if Qwen reaches the 3-vote tier, which A1 makes more likely. In v5 alone, rv3 is worth about +0.08 (critic).

Implementation:
- `merge()` (line 124) takes `modes`, and adds `if v >= 3 and modes.get(k) != "natural": continue` inside the `votes > 0` branch (line 136).
- Pass `run.modes` at lines 348 and 358.
- About 6 lines.

Test: offline unit test on a synthetic submission, plus the v6 commit (24/24, no errors).

### 3.4 A4. Forced-commit wording A/B (Qwen's documented budget-stop sentence): **+0.1, sign unknown. Ready: rides on MEAS-1**

- The Qwen3 technical report (2505.09388) documents a fixed "limited time, answer from the thinking so far" sentence followed by `</think>`, which the model was trained to stop on; our FORCE_COMMIT uses different wording.
- It runs as a third arm of the MEAS-1 replay (paired).
- Adopt only if it nets +3 or more on the paired forced replays; otherwise keep our text.

### 3.5 Storage insurance (already in the v6 spec): **+0.1 to +0.3 expected per hidden run. Keep**

New forum evidence [V, 751344 and 747515] shows the incident continued after the admin's "stable" note:
- #20 drew 65.56, then 59.31 and 58.61 on identical code.
- amn got a third 0.00.
- 747515 at 14:18 UTC 10-23 says submissions are being lost daily.

Our v5 commit loaded the weights in 34.9 s from NFS [V], so the normal case is fine. The insurance only covers the tail.

### 3.6 MEAS-1: one measurement session that decides A1, A2, A4 and the 60K cap

- **Where:**
  - **Preferred:** a Vast 4xL4 with the G1/G2c stack. Eesh must redo `vastai tfa login`; credit is about $9-11.
  - **Fallback:** a Kaggle commit of a measurement notebook, about 7 quota hours. The weekly L4x4 quota is about 15 h wall; v4 + v5 used about 2 h, and v6/v7 need about 2 h each. Check the quota first.
- **Server:** exactly v5 (vLLM 0.27.1, TP4, FP8 KV, TRITON_ATTN, MTP k=2, C24, `--max-model-len 81920`, gpu-mem 0.94). Log vLLM metrics every 10 s.
- **Phase A, generation (~2.3 h).**
  - Command: `qwen_box/g2c.py run --targets research2/addendum_checks/holdout_targets.json --max-outputs 56 --think-cap 61440 --answer-cap 6144`.
  - Targets: the 86 G2 keys without traces, in v5 routing order. The first 56 are 43 low-vote and 13 blank. G2 at 45K solved 15 of those 56, which gives an independent-sample reference.
  - Save all traces.
- **Phase B, replay (~1 h).**
  - Command: `g2c.py replay` with a new `--commit-text` option for the arms (control / budget-stop / code).
  - Holdout traces at 32,768 and 45,056.
  - G2c traces at 32,768 (abort candidates) and at the cap (forced).
  - Answer cap 6,144.
- **Offline scoring on CPU:**
  - `addendum_checks/trace_mining_exact.py` adapted to the holdout file, with the A1 rule frozen at c0 32,768 and M = 1;
  - the A2 sandbox with `python -I`, 10 s and 2 GiB;
  - long-context tok/s by context bucket.
- **60K-cap decision.** Choose among {45,056, 61,440} × {A1 on, A1 off} the configuration with the highest holdout solves per engine-hour. Engine-hours come from MEAS-1's own measured tok/s by context bucket. Ties keep the shipped v5 setting (61,440, A1 off). This replaces `adv_v5`'s separate cap test, because with A1 on, the 60K tail runs only on traces that are making progress.
- **Cost:** about 3.3 h of 4xL4, about $4-5. It answers four questions, with zero submissions.

### 3.7 Round-2 levers that died, and why (do not revisit)

| Lever | Verified result | Gain |
|---|---|---|
| DFlash2 / DSpark drafter on a newer vLLM | On L4 the cost of verifying extra draft positions dominates: each draft position costs 0.37-0.38x a plain decode step. MTP k=3 gained +21% acceptance length and no throughput. Calibrated step model: DFlash2 is 0.85-0.93x of MTP-2. #9 was still at 32.50 / 36.53 after uploading the drafters, and nischaydnk's DFlash2 is at 31.39. Source: `research2/adv_dflash/` | **0** (about -0.3 if adopted blind) |
| Flash-Next W4A16 port | The 946-1,159 tok/s figures are peaks on one RTX Pro 6000. On 4xL4 the bandwidth model gives 0.90-1.02x our tokens per byte, and KV fits only about 12-14 sequences. The only 4xL4 deployment uses a private vLLM build. The one head-to-head result is 8.61 vs 26.81. Licence unanswered. Source: `skeptic_flashnext/fn_check_output.txt` | **+0.15** EV |
| Full Track B / multi-turn REPL | No prefix cache, so ×1.34-2.84 cost. The old gate passes a null lever about 1 time in 7. External studies lose per unit cost | **~0** |
| k shorter samples + vote (2×24K, 2×32K, 3×16K) or 1×45K | ρ = 0.40 (CI 0.25-0.55). On arcprize's own per-attempt data, one longer sample beats two shorter ones in 17 of 20 matched-token comparisons | -1.8 to -5.7 |
| Early stop on a stable grid | 15 → 7 solves | **-5.4** |
| Harvesting a grid or a second attempt from the trace | 0 added solves, 0/33 | 0 |
| NoWait / reflection suppression | -6 to -17 points on Qwen3 reasoning benchmarks; only 5-6 "Wait" per 10K tokens in our traces | -0.5 |
| Product-of-experts or augmentation voting on Qwen grids | Needs 3+ samples per output; NVARC's scorer is uninformative exactly where NVARC failed | 0 |
| Route every output to Qwen / pure Qwen / a 2nd sample on blanks | Measured on the budget model | -0.1 to -13 |
| Single-L4 Q4 replicas (R2) | Unmeasured; needs a new engine | not ready |
| T_switch above 420 | 480 vs 420 is -0.5 to -1.7 in every variant | negative |
| T_switch 420 vs 330 as a **gain** | Kaggle per-task NVARC times hold up, but the scored-set labels give 4.0 task-solves in the window, not 5.5. In v5 context the result is ±1 around 0 | **~0 to +0.2**; keep 420 as insurance |

---

## 4. Changes to the v5 / v6 / v7 specs

### 4.1 v5 (version 5): no code change. It is commit-tested and is the candidate if Eesh approves a submission

- **All five section-4 pass criteria met [V]** (section 0, item 1).
- The critic's concern B3 did materialise: commit-mode caps were time-bound at 14,255-14,256 tokens because commit mode inherits the 720 s sweep margin. It was harmless this time (3 → 4, with one Qwen solve on b0039139_0 at 14K).
- The probe used the longest *routed* commit prompt (faa9f03d_1, 64,740 tokens). That exercises the 61,440-cap path at max-len 81,920, but not the max-len-bound branch for prompts above about 14.2K tokens. The offline check covers that branch (161/167 outputs get the full cap; worst stage-2 room 6,256 ≥ 6,144) [V, HANDOFF and `v5_offline_check.py`].
- **Corrected expectation [M]:** true mean **about 34.5** (90% about 32-37).
  - `adv_v5`: v5 - v3 = +2.0 after shrink. Of that, NVARC's 330-420 window is worth +2.2-2.5 on Kaggle times. The 61,440 cap is worth +0.5 ± 1, and is negative in 32% of draws.
  - `adv_tswitch`: with the scored-set labels, T420's NVARC gain is offset by Qwen's lost minutes in v5 context, so d(420 - 330) is about -1.2 to +0.6.
  - Averaging the two gives v5 - v3 of about +1.0 to +2.0 on a v3 base of about 33.
  - The first plan's "about 35" and budget_math's 37.2 are both too high.
- The single-draw sd stays about 2.45.

### 4.2 v6 = v5 + the following (one commit, about 1 h, about 2 quota hours)

1. **Storage insurance** (first plan §4; unchanged). Background `ionice -c3 nice -n19 cp -r` of the Qwen dir to `/tmp/qwen` 15 min after start, then a per-file size check. Kill `cp` before falling back to `/kaggle/input`, and log MB/s and the mount type. Every step goes inside try/except.
2. **`--max-num-batched-tokens 8192` A/B** (unchanged adoption rule). The v5 server log again shows the `max_num_scheduled_tokens ... 2048` warning [V, line 20].
3. **NEW A1 code**, flags present but **off in rerun mode unless the MEAS-1 gate passes**. Commit mode runs `--abort-at 6144` as a mechanics check.
4. **NEW A3 merge rule** (6 lines; always on).
5. **Commit mode:** add `--sweep-margin 480` to the commit `qwen_extra` (build_hybrid.py line 97). This brings the smoke caps back to about 17.7K, so the commit eval is a cleaner signal. It does not change the rerun path.
6. **Unchanged, do not touch:**
   - T_SWITCH 420
   - think cap 61,440 (unless MEAS-1's cap decision says 45,056)
   - max-len 81,920, rv3, C24, MTP k=2, xhigh, T 0.6
   - the image pin and vLLM 0.27.1
   - the `-v4b` slug
7. **Optional telemetry** (critic B8, check the rules first): encode Qwen health in `total_bytes % 1000`. This matters only if submissions happen.
8. **v6 commit pass criteria:**
   - the five v5 criteria;
   - at least 1 `aborted` record in commit mode, with 24/24 records and no `error` fields;
   - the A3 merge leaves the commit eval at or above NVARC-only;
   - the storage copy log line is present (complete or fallback).
   - **Amended 2026-10-24 (v6 review); run `python work_2026-10-23/v6_commit_readout.py <v6 commit output dir>`, which applies all of this:**
     - `--abort-at 6144` makes the commit a different workload from v5's (all 24 traces hit 6144 together, most are cut, the blank ones get one bunched forced-commit wave, freed slots are not refilled). So the final `N tok/s` line (v5 criterion 5) and the plan's "overall commit tok/s ≥ 330" are reported, not judged. Criterion 1 becomes "hybrid ≥ NVARC-only", criterion 3 "24/24 records, no `error` fields".
     - The 8192 A/B is read only from `vllm_server.log` metrics A1 does not touch: decode median on the pure-decode windows at Running 24 before the first abort, against the same plateau windows of `v4b_v5_commit` (v5 median 476.6, must be ≥ 0.95x); prefill median on the post-plateau windows with prefill (v5 1,688, v4 2,031; adopt needs ≥ 2.7K); KV ≥ 1.15M. A KV below 1.15M with the flag means "rebuild with `MAX_BATCHED=0`" (server command byte-identical to v5), not a v6 failure.
     - A1 server side (no Kaggle run has cancelled a stream before): Running + Waiting ≤ 24 in every stats window (1 transient allowed), and server-generated tokens (Σ generation throughput × 10 s) within 10% of the client total + probe (v4 1.000, v5 1.000). If either fails, the disconnect mechanism is broken on this stack: A1 stays off.
     - Storage: the `[storage]` line ends `-> /tmp/qwen`, vLLM logs a non-NFS `Filesystem type for checkpoints` (OVERLAY) and `Loading weights took` ≤ 70 s; a fallback (`-> original dir`) is a WARN (the /tmp path stays untested), not a failure. The copy now starts once NVARC is on all 4 GPUs (+60 s, at the latest 15 min in) with 8 parallel `cp`, so it normally finishes long before the commit's Qwen phase (~25 min in).

### 4.3 v7 = v6 + A2 code-commit, only if the MEAS-1 code arm passes

- Build 10-26, CPU dry run, commit 10-27.
- Pass criteria: the v6 criteria, plus at least 1 `code=pass` record, 0 sandbox crashes, and a commit duration within +10% of v6's.
- If MEAS-1 kills A2, **Track B is over**: there will be no v7, and the 10-27 gate in the first plan is cancelled.

### 4.4 Schedule (no submissions; every line is a build, a commit or a measurement)

| Date (UTC) | Work | Gate |
|---|---|---|
| 10-23 (today) | v5 commit **done and PASSED** (16:26). Ask Eesh: Vast re-auth, or Kaggle quota for MEAS-1 | |
| 10-24 | Build the A1 and A3 code with flags off, the storage insurance, and the MEAS-1 replay arms (`--commit-text`) plus the CPU sandbox scorer. Run MEAS-1 (about 3.3 h) | MEAS-1 complete |
| 10-25 | Score MEAS-1 offline. Decide A1 on/off, the cap, A2 go/kill and A4. Push v6 and commit it | v6 criteria (4.2) |
| 10-26 | If A2 passed: build v7, then CPU dry run | |
| 10-27 | v7 commit | v7 criteria (4.3) |
| 10-28 | Fixes or recommit only | |
| 10-29 | **Code freeze 23:59** | |
| any day, if Eesh approves | Submission candidate order: **v5 now** (ready), then v6 after its commit, then v7 only with ≥1 v6-family draw as a pair partner | One pending submission at a time. Results land 15-18 h later. The last safe slot is 11-01 00:00-01:00 |

**Decision inputs for Eesh, so the consequences are explicit:**
- Final picks must be **scored** runs.
- If nothing new is submitted, the two picks are the 31.53 hybrid run plus an NVARC run.
- One v5-family draw has P(≥36) of about 0.31-0.36.
- Two scored v5-family runs give an expected private best of about 35.5-36.5, against about 33-34 for the 31.53 run.
- Final-week queue risk (critic B10) means a first approved submission by about 10-27 is needed for 2 or more scored family runs.

---

## 5. Verdict: can we realistically beat ~36-38, and what would it take?

**Expected outcome:**

| Config | Expected true mean |
|---|---|
| v5 | ~34.5 |
| v6 (A1 on, A3, storage) | ~34.9 |
| v6 + A2 (if its gate passes, p ~0.15-0.25) | ~36.9 |

Probabilities [M, `addendum_checks/verdict_probs_output.txt`]:

| Config | P(true mean ≥36) | P(true mean ≥38) | P(one draw ≥36) | P(one draw ≥38) | P(one draw ≥40) |
|---|---|---|---|---|---|
| v5 | 0.20 | 0.03 | 0.31 | 0.12 | 0.035 |
| v6 | 0.27 | 0.04 | 0.36 | 0.15 | 0.047 |
| v6 + A2 gate | 0.33 | 0.08 | 0.40 | 0.18 | 0.063 |

E[best public of k v6 draws]: 34.9 (k=1), 36.3 (k=2), 37.0 (k=3), 37.4 (k=4). Every draw needs Eesh's approval.

**Answer.**
- **No, not in expectation.** Our best buildable config by 10-29 has a true mean of about 35.
- **36-38 is reachable only as the best of 2-4 approved draws.** That is selection on noise: it raises the public number, while the private score gains only from two healthy picks.
- **38 or more in expectation would take, together:**
  1. A2 passing its gate (DEEP ×1.1-1.2);
  2. A1 passing (FAST ×1.2-1.4 in engine time);
  3. no storage incident on the draws.

  P(both gates pass) ≈ 0.7 × 0.2 ≈ 0.14, which is consistent with P(mean ≥38) ≈ 0.08.
- **40 or more would take DEEP ×1.5 or FAST ×2.1 at α 0.6.** None of these comes close:
  - no verified drafter (DFlash2 0.85-0.93x);
  - no verified model swap (Flash-Next 0.9-1.0x tokens per byte on 4xL4);
  - no verified harness.
- **45 or more** needs the band's recipe: a REPL/agent harness on an engine with working hybrid prefix caching (vLLM ≥0.31 or SGLang, a new py312/cu13 bundle on our image), or a trained model. That is 1-2 weeks of work with high start-failure risk, past the deadline.

**What to do:**
1. Run MEAS-1.
2. Ship v6 with whatever passes.
3. Build v7 only on a passed gate.
4. Freeze 10-29.
5. Leave every submission decision to Eesh, with v5 already commit-tested and ready.

---

## 6. Evidence index (new this round)

| Item | Location |
|---|---|
| v5 commit output (own kernel, fetched 16:31 UTC) | `research2/addendum_checks/v5_commit/` (`arc-agi2-hybrid-v4b.log` lines 210-222; `vllm_server.log` lines 20, 22, 149, 318-319, 340; `qwen_records.jsonl`) |
| Exact-token trace mining (real Qwen3.8 tokenizer) | `research2/addendum_checks/trace_mining_exact.py`, `trace_mining_output.txt`, `abort_inputs_exact.json` |
| A1 cross-validation, break-even, subsets | `research2/addendum_checks/abort_cv.py`, `abort_cv_output.txt` |
| A1 engine-time saving | `research2/addendum_checks/abort_gputime.py`, `abort_gputime_output.txt` |
| NVARC attempt_2 by vote tier (A3) | `research2/addendum_checks/nvarc_a2_by_votes.py`, `nvarc_a2_by_votes_output.txt` |
| MEAS-1 holdout targets (86 G2 keys, v5 order) | `research2/addendum_checks/holdout_targets.json` |
| Verdict probabilities | `research2/addendum_checks/verdict_probs.py`, `verdict_probs_output.txt` |
| Round-2 tracks | `research2/top_band_forum/`, `trace_mining/`, `methods_external/`, `notebooks_new/`, `budget_math/` |
| Round-2 adversarial checks | `research2/adv_v5/`, `adv_tswitch/`, `adv_dflash/`, `skeptic_flashnext/`, `skeptic_codemode/` |
| vLLM 0.27.1 source (continuous usage stats, disconnect abort) | `research/c4_skeptic/raw/v0271/vllm_entrypoints_openai_engine_protocol.py` line 286; `research/c3_skeptic/vllm_src/vllm_entrypoints_serve_utils_api_utils.py` lines 37-82 |
| LB at 15:36 UTC | `research2/notebooks_new/raw/lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-23T15_36_59.csv` |
