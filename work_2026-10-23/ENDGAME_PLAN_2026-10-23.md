# ARC Prize 2026 (ARC-AGI-2): endgame plan, 2026-10-23 to 2026-11-02 23:59 UTC

Written 2026-10-23 08:10 UTC (Friday). Team eeshsaxena (solo). 11 daily slots remain (10-23 to 11-02 inclusive), and none has been used since 10-08.

Labels: **[V]** verified from a primary source this session (file, log, API, source code); **[M]** output of our own model (`research/own_results/model_v4h.py`), which over-predicted our one real datapoint by 3.9 points, so its deltas are shrunk ×0.6 here; **[U]** unconfirmed (forum hearsay, third-party, or not yet observed in a run).

---

## 0. Status at a glance

- **LB [V]** (2026-10-23 06:47 UTC CSV, 3,195 teams). We are **#436 at 31.53**, inside a 16-way tie at ranks 426-441.
  - Public lines: bronze 31.94 (+0.41), silver 32.78 (+1.25), top-100 34.17, gold 66.67.
  - Above us: 137 teams at ≥33, 90 at ≥35, 46 at ≥45.
  - Private Monte Carlo lines [M]: bronze 31.4-32.3, silver 32.3-33.7, top-100 33.4-36.5.
- **Our submissions [V]**:
  - 30.14 (v2 NVARC, 09-12)
  - 28.06 (v3 NVARC, 10-07)
  - **31.53** (hybrid `eeshsaxena/arc-agi2-hybrid-v4b` version 3, 10-08)
  - Nothing pending.
- **v4 commit (version 4, 60K cap) finished 10-23 07:43 UTC [V]** (`work_2026-10-23/v4b_v4_commit/`).
  - Commit eval: NVARC 3 → hybrid 5. 24/24 parsed; 341 tok/s.
  - Weights loaded from NFS in 65 s. KV pool 1,201,930 tokens; prefix-cache hit 0.0%; vLLM warns `max_num_scheduled_tokens is set to 2048`.
  - All 24 smoke caps were time-bound (17,681), so the commit **never exercised the long-cap path**.
- **New blocking finding: v4 has a forced-commit context overflow.** See section 2. v4 as built is at best equal to v3, so **do not submit version 4**.

---

## 1. Bottom line

The hybrid design (NVARC first, then Qwen3.8-27B on low-confidence outputs) works. It is under-tuned, not broken.
- The best estimate of the 31.53 config's true single-draw mean is **about 33 ± 2**. That is roughly +3 to +4 over stock NVARC, with P(hybrid mean below NVARC) at about 2-5% (C2/C6 verifications).
- The in-flight v4 is not an upgrade. Its 61,440 cap under max-model-len 65,536 sends forced-commit requests that are about 7 or more tokens too long. vLLM 0.27.1 rejects them and our client silently drops the answer.

**Proposed v5** = the overflow fix, T_switch 420, a true 61,440 cap (max-model-len 81,920), route_votes 3 and a 12-minute sweep margin. Its expected single-draw mean is **about 35** (the mean itself is uncertain, roughly 32.5-37.5).

**Realistic outcome, if every remaining slot is used:**

| Measure | Realistic | Best case |
|---|---|---|
| Best public score | 36-38 | ~41-42 |
| Final public rank | ~#90-140 of ~3,450 | |
| Private (best of 2 picks) | ~35-36.5 | ~39-40 |

Best case means everything lands, the draws are lucky, and the optional code mode works.

**Medal odds:** P(bronze) about 0.90-0.97, P(silver) about 0.75-0.90, P(private top-100) about 0.3-0.55, P(gold) about 0.

**A substantially better score (45+, top 50) is not realistically reachable in 10 days.** The 45-88 band runs undisclosed Qwen3.8 harnesses that get about 3x our solves per token. No team in that band has published a method that survived verification. The one candidate lever, a code mode verified on the train pairs, has no equal-budget evidence for Qwen3.8; I put P(it adds 3 or more points) at about 20-25%.

**Plan:**
1. Submit the known-good version 3 again today.
2. Ship v5 tomorrow.
3. Optionally test v6 (throughput and storage insurance).
4. Optionally run a gated code-mode track.
5. Freeze the code on 10-29.
6. Pick two healthy v5-family runs by method, not by public max.

---

## 2. Blocking finding: v4's forced-commit context overflow

**Mechanism [V], from code and vLLM source.** Not yet observed in a run.

1. `route()` counts prompt tokens **without** the chat template (`qwen_phase.py` line 117). The server sees **52 more** tokens: the C3 skeptic measured the 52 on 17 shared keys between Kaggle `qwen_records` and G2/G2c.
2. The stage-1 cap is `min(61440, 65536 - n - 6144 - 64, cap_time)` (line 245). The middle term, 59,328 - n, binds for **every** prompt (0/98 G2 prompts reach 61,440).
3. The forced commit (`commit()`, line 226) re-sends the templated prompt, the full trace and FORCE_COMMIT (about 19 or more tokens) with `max_tokens = 6144`.
   - Stage-2 prompt ≈ (n + 52) + (59,328 - n) + 19 ≈ **59,399 or more**.
   - The limit is 65,536 - 6,144 = **59,392**.
4. vLLM 0.27.1 rejects this. `renderers/params.py::_token_len_check` raises when prompt > max_model_len - max_tokens (source saved in `research/c3_skeptic/vllm_src/`).
5. `stream()` (line 205) never checks the HTTP status, so the 400 becomes empty text, `parse_grid` returns None, and the answer is lost silently.
6. The request escapes only if re-tokenizing the trace drops at least 8 tokens. That has not been measured.

**Size of the loss [M].** On the 48 G2c traces (`research/c3_skeptic/sim_v4_overflow_output.txt`):

| Config | Solves (of 48) |
|---|---|
| v3 (45K) | 10-12 |
| v4 as built | 10 (35 of the 48 outputs hit the overflow) |
| v4 fixed | 13-14 |
| true 60K at max-len 81,920 | 15 |

- v4 also spends about 15% more tokens per output, so it covers fewer outputs. Net: **v4 as built ≈ v3 or slightly worse**.
- In v3, the 31.53 run, the same bug hit only prompts above about 14.26K route-tokens, a few percent of outputs (cost ≲0.2).

**Fix (v5).** About 15 lines, client-side only:

```python
# solve(): count what the server will see, reserve room for FORCE_COMMIT + slack
prompt = self.prompt(key)
n_t = len(self.tok(prompt)["input_ids"])                 # templated (route() count is ~52 lower)
fc  = len(self.tok(FORCE_COMMIT)["input_ids"])
cap = max(512, min(self.a.think_cap,
                   self.a.max_model_len - n_t - self.a.answer_cap - fc - 128,
                   cap_time))
# commit() (also used by sweep()): clamp stage 2 to the real remaining context
p2 = prompt + tail
room = self.a.max_model_len - len(self.tok(p2)["input_ids"]) - 16
budget = max(64, min(budget, room))
# stream(): surface HTTP errors instead of returning ""
if r.status != 200:
    raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
```

**Commit-mode stage-2 boundary probe (new).** The 40-minute smoke test can never reach the long-cap path, so add a probe:
1. Take the longest routed prompt and append filler of exactly `cap` tokens. The filler must be a 1-token word repeated, so it re-tokenizes stably.
2. Append FORCE_COMMIT and send the request with `max_tokens = answer_cap`.
3. Require HTTP 200 and at least 1 token. Log `PROBE_STAGE2 OK`.

That is about 35-40 s of prefill.

---

## 3. Ranked levers

Unit costs: one commit run is about 58-70 min of L4x4, which is about 2-2.3 quota h at the official 2x L4x4 billing [V, Overview "Upgraded Accelerators" page].

| # | Lever | Evidence | Expected gain (pts) | Cost (quota h / $ / eng days) | Risk | Verdict |
|---|---|---|---|---|---|---|
| 1 | **Fix the stage-2 overflow**, plus HTTP-error logging and the commit boundary probe | Section 2 [V code + vLLM source]; G2c simulation [M] | **+1.0 to +2.0** vs v4 as built; +0.1 to +0.3 vs v3 alone. Prerequisite for any cap above 45K | 0 extra (rides on the v5 commit) / $0 / 0.25 | Low (client arithmetic; the probe proves it on Kaggle) | **MUST, v5** |
| 2 | **T_SWITCH_MIN 330 → 420** | [M] E 35.46 → 36.52 (+1.06). Bootstrap of the 420 − 330 delta: 90% band [-0.6, +3.4], P(worse) 0.10-0.17. Kaggle-measured NVARC time ∝ proxy^0.70±0.13 (32 third-party stock-config tasks) gives +1.41. Switching at 240 instead is about -4 (P(better) about 1%) | **+0.7** (range -0.8 to +2.5) | env var / 0 / 0.1 | Low; T_switch is only a cap | **DO, v5** |
| 3 | **True 61,440 cap: `--max-model-len 81920`** | **G2c, same traces [V]:** 15/48 at 61,440 vs 12/48 at the 48K and 55K replays (+3/-0, p 0.25) and 9/48 at 40K (+6/-0, p 0.03). Natural-finish solves under v3/v4/true caps are 7/10/12. **Startup:** the rental ran exactly 81920 / C24 / 61440 on vLLM 0.27.1 at -7 to -11% tok/s, and public L4x4 notebooks start at 81,920 and 131,072 [V] | **+1.0** ([M] +1.4 to +1.7 vs a fixed 52K cap; pessimistic -0.9) | flag / 0 / 0.1 | Low-medium. The pool is 1.20M tokens = 14.7 full sequences, and the first synchronized wave reaches about 125% of it, so expect preemption. Untested at long context on Kaggle | **DO, v5** |
| 4 | **route_votes 4 → 3** | [M] +0.8 (T330) and +0.96 (T420). On eval2, NVARC already has 5/11 three-vote outputs right; Qwen solved 1/5 in G2 [V], so these outputs mostly displace NVARC's attempt_2 | **+0.5** (-0.5 to +1.0) | flag | Low (small n) | **DO, v5** |
| 5 | **Sweep margin 8 → 12 min** (`--sweep-margin 720`) | The final sweep re-prefills about 0.7-0.8M tokens: about 7-8 min at 1.7-2.1K tok/s inside a timeout of about 6.5 min [V, C4] | +0.1 to +0.2 | flag | Low | **DO, v5** |
| 6 | `--max-num-batched-tokens 8192` (new start_server arg) | The v4 commit log warns `max_num_scheduled_tokens ... 2048` [V]. Commit-wave prefill runs at 2.0-2.1K tok/s [V]. Re-prefill for forced commits is 15-23% of engine time [V, C4] | +0.2 to +0.6 if prefill ≥1.5x; could be ≤0 | 1 commit (~2) / 0 / 0.2 | Medium: unmeasured on L4 (decode stalls, smaller KV pool) | **TEST in the v6 commit**; keep only on a measured gain |
| 7 | **Storage insurance:** background copy of the 28.75 GiB Qwen dir to `/tmp` during NVARC; use it if complete, else `/kaggle/input` | **Incident 10-19..22 [V forum 751344]:** NFS fell to 0.026-0.04 GiB/s (12-18 min load), and on GCSFUSE a load takes 5-8 h, which means no Qwen at all. **Normal case [V]:** NFS loads in 65-81 s. `/tmp` has 1.1 TB free | ~+0.02 normally; +0.5 to +4 on an incident draw. EV +0.1 to +0.3 per draw | rides the v6 commit / 0 / 0.3 | Low-medium: size-verify the copy and fall back | **DO in v6** |
| 8 | **Track B: code mode verified on the train pairs** | **External [V], at higher cost:** GPT-OSS-120B 6.1 → 26.4% at 2x cost; GPT-5.2 53 → 68% at 2.5x. **Against [V]:** no equal-budget data for Qwen3.8; public Qwen tool notebooks score 10-21; no team in the band has disclosed this method (C5 refuted) | If the gate passes, +2 to +5; risk-adjusted **+0.5 to +1** | 2-4 / ~$3-5 rental / 3-4 | High | **OPTIONAL**, hard gate 10-27 12:00 UTC (section 5) |
| 9 | Prompt and sampling: T 1.0 (model card), compact grids (-6-7% tokens [V]), one prompt per task (+15% coverage [V]) | Public notebooks only; no accuracy data | ±1, sign unknown | rental A/B / ~$2-3 / 1 each | Medium | **SKIP**, unless A/B-tested inside a Track B rental session |
| 10 | vLLM ≥0.28 with the DFlash2 drafter | Acceptance 4.80 vs MTP 4.28 on H200; no L4 data [V] | 0 to +1 | new py312 bundle + bench / ~$2 / 2 | High: start failures | **NO** |
| 11 | Server-side `thinking_token_budget` / hybrid prefix caching (align mode) | Both exist in 0.27.1 [V source]. A bare `</think>` has unknown solve parity, and the budget rescans each trace every step (50-200 ms vs a ~120 ms step) [V microbench]. Align mode with MTP is experimental and was fixed in 0.31/0.32 [V] | 0 to +0.9 | rental A/B / 1 | Medium-high | **NO** |
| 12 | Page-cache prefetch only, or shipping the torch.compile cache | Weights are 65-81 s and compile 154-165 s of a ~450-485 s cold start [V] | +0.01 to +0.08 | 0.3 | Low | **SKIP** (#7 covers the tail risk) |
| 13 | NVARC 8-row DFS batching (mayankraaz) | "About 2x decode" is unverified [U] | 0 to +1 | 1.5 + commit | Medium: changes NVARC candidates | **NO** |
| 14 | Full-schedule eval2 diagnostic commit | Would measure gamma and nv_keep directly | Information only | 23.4 quota h (or 11 for NVARC-only) | n/a | **NO**: gamma is now measured at 0.70 ± 0.13 from public Kaggle logs |
| 15 | Earlier T_switch (200-240), pure Qwen, a 2nd full Qwen sample, C=32, lower effort | [M] -4 (240); -8 to -9.5 (pure Qwen); -0.5 to -1.5 (2nd sample); C=32 is -14% tok/s [V rental]. Low effort solves 11 vs 34 for xhigh on NVARC-failed tasks [V arcprize] | negative | n/a | n/a | **NO** |
| 16 | Bigger KV pool (`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` or gpu-mem 0.97, per log line 319) | Estimated +10-15% KV [U] | small | flag | OOM mid-run | **NO**. If v5 shows heavy preemption, drop C to 20 instead |
| 17 | Public rerolls | E[max of 9 draws] = +1.48 sd | public only; 0 private | slots | n/a | By-product only |

---

## 4. Build specs (exact values)

All builds keep the same settings:
- kernel id `eeshsaxena/arc-agi2-hybrid-v4b`
- pinned `docker_image` `gcr.io/kaggle-private-byod/python@sha256:320043e1...e868`
- sources: `eeshsaxena/qwen38-vllm0271-py312`, `sorokin/pip-install-unsloth-flash-patch`, Kaggle Models `mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1` and `sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1`

Do not move the weights to datasets, and do not change the image.

**Version 3 (today's slot, no build).** Exactly the 31.53 config: T330, 45,056 cap, max-len 65,536, route_votes 4. Command:

`kaggle competitions submit arc-prize-2026-arc-agi-2 -k eeshsaxena/arc-agi2-hybrid-v4b -v 3 -f submission.json -m "v4h hybrid v3 rerun (31.53 config)"`

**v5** (push as version 5; build with `T_SWITCH_MIN=420 python build_hybrid.py`, then rebuild into `hybrid_nb_b`):
- **NVARC:** unchanged v3 pass A (cheap-first), pass B off, `T_SWITCH_MIN=420`.
- **Server:** vLLM 0.27.1 with `--tensor-parallel-size 4 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN`, MTP `num_speculative_tokens 2`, `--max-num-seqs 24 --gpu-memory-utilization 0.94 --max-model-len 81920 --reasoning-parser qwen3 --language-model-only`.
- **Client:** `--think-cap 61440 --answer-cap 6144 --sweep-answer-cap 3072 --concurrency 24 --route-votes 3 --sweep-margin 720 --admit-margin 1200`, effort xhigh. T 0.6 / top_p 0.95 / top_k 20 unchanged.
- **Plus:** the section 2 fix, HTTP-error logging and the stage-2 boundary probe (commit mode only).
- **Offline check before pushing:**
  1. Fetch only the Qwen3.8 tokenizer files (about 10 MB).
  2. For all 98 G2 prompts, assert templated prompt + cap + FORCE_COMMIT ≤ 81,920 - 6,144.
  3. Measure the re-tokenization drift on 5 G2c traces.
- **Commit pass criteria** (all required):
  1. NVARC debug 2.5/4, and `commit eval: NVARC only 3 -> hybrid ≥ 4`.
  2. Server up in ≤10 min, with `GPU KV cache size` ≥1.15M tokens and `Maximum concurrency for 81,920 tokens per request` ≈14.7x.
  3. 24/24 records parsed, no `error` fields.
  4. `PROBE_STAGE2 OK`.
  5. Commit throughput ≥320 tok/s (v4: 341).

**v6** = v5 + `--max-num-batched-tokens 8192` + storage insurance:
- **Storage insurance:** 15 min after start, once NVARC's model is loaded, run `ionice -c3 nice -n19 cp -r <qwen dir> /tmp/qwen`, then verify the per-file byte sizes. If the copy is complete, use `--model-dir /tmp/qwen`; else use `/kaggle/input`. Log MB/s.
- **Adopt the 8192 setting only if the v6 commit shows all of:**
  - commit-wave prompt throughput ≥2.7K tok/s (≥1.3x the 2.0-2.1K in the v4 commit)
  - overall commit tok/s ≥330
  - KV pool ≥1.15M tokens
- Otherwise ship v6 without 8192 (storage insurance only). The commit workload is the same 24 outputs at time-bound caps, so the comparison is fair.

**v7** (Track B, only if the gate passes) = v6 + code mode on the routed outputs:
- **Prompt:** the same JSON prompt, asking for a final ```` ```python def transform(grid) ```` block plus the predicted grid.
- **Sandbox:** `python -I`, 10 s timeout, RLIMIT_AS 2 GB.
- **Answer choice:** if the program reproduces all train outputs exactly, use its test output; else use the direct grid.
- **Repair:** at most one repair turn, only if more than 15K tokens remain.

---

## 5. Day-by-day schedule (UTC)

**Mechanics:**
- One pending submission at a time.
- Results land about 15-18 h after submission (3-5 h queue + about 12 h run).
- A Kaggle Error refunds the slot, so resubmit the same version at once.
- Automate the 00:00-UTC submissions with a duplicate-safe **Windows scheduled task**, as in `submit_hybrid.sh`. In-session crons die with the session; that is how slots were lost before.
- Eesh must approve each submission, or the schedule once.

| Date | Slot: what to submit | Engineering / commits (quota) | Gates and notes |
|---|---|---|---|
| **10-23 Fri** | **ASAP (by about 10:00): version 3 rerun** (command in section 4). Do **not** submit version 4 | Build v5 and run the offline tokenizer check; push version 5 and commit by about 16:00 (~2 quota h) | v5 must meet the section 4 pass criteria. If it fails, fix it and recommit tonight |
| 10-24 Sat | **v5 draw 1**, the moment the v3 rerun scores (expected 23:00 10-23 to 03:00 10-24) | Build v6 and commit (~2 quota h). Optional: start building Track B | v6 adoption rule for 8192 (section 4) |
| 10-25 Sun | **v6 draw 1**, or v5 draw 2 if v6 failed its commit | Track B build | Health-check v5 draw 1 (section 6 rule 2) |
| 10-26 Mon | Family draw (whichever of v5/v6 has fewer draws) | Track B rental A/B (~3-4 h of 4xL4, ~$3-5) | Merger/entry/kernel-publishing deadline 23:59: **no action** (merging adds nothing; private kernels unaffected) |
| 10-27 Tue | Family draw | **Track B gate, 12:00 UTC.** Pass only if both: (1) at least 37 solves on the 98 G2 outputs at ≤4.4M generated tokens (≥1.4x G2's 26/98 at 4.21M); (2) no sandbox failures | If it fails, Track B is dead and all remaining slots go to family draws |
| 10-28 Wed | Family draw | If the gate passed: build v7, commit (~2-3 quota h) | |
| 10-29 Thu | v7 draw 1 if its commit passed, else a family draw | **Code freeze 23:59:** no new config after this | |
| 10-30 Fri | v7 draw 2, or a family draw | | |
| 10-31 Sat | Family draw (insurance) | | Make a provisional final selection on Kaggle |
| **11-01 Sun** | **Last SAFE slot:** submit the top config at 00:00-01:00 | | Re-select the finals as soon as it scores |
| 11-02 Mon | **Bonus draw only** if 11-01 has already scored and you can submit by about 05:00 | | **Final selection by 22:00.** Never count on a run still pending at 23:59: late-scoring runs are not selectable (ARC 2024 host precedent [545503]; unconfirmed for 2026 [751292]) |

**Expected draw count:** 1 more v3-config draw, 5-8 v5/v6-family draws, 0-2 v7 draws.

**Stop changing things:**
- No new code after the 10-29 commit.
- No parameter changes after 10-30, so that every final candidate has at least 2 draws.

---

## 6. Choosing the 2 final picks

Facts [V]: numScoredSubmissions 2; private = the better of the 2 picks on the other 120 tasks; each run's private score is fixed at scoring time.

Noise: one hybrid draw has a run-to-run sd of about 2.4-2.5, plus a component of about 1.6 that both picks share. Public and private halves of the same run correlate only weakly, about 0.15-0.3 through run-level factors, except when a run fails outright.

**Rules:**
1. **Eligible** = COMPLETE with a score before 11-02 23:59.
2. **Healthy** = all of:
   - public ≥29 for v5-family runs (≥28 for the v3 config);
   - `total_bytes` ≥85% of the median of its config's runs (from `KaggleApi.competition_submissions`; v3-config reference 495,708 B). A dead Qwen phase shows up as a byte deficit, because unreached outputs stay `[[0]]`;
   - no Kaggle Error.
3. **Default pick:** two healthy v5-family runs (v5 and v6 count as one family). Prefer v6 runs if v6 adopted the 8192 setting on a measured gain. Within a config, the public score is only a tie-breaker.
4. **Diversify:** if, with at least 3 family draws, the family's LB mean trails the v3-config LB mean (31.53 and today's rerun) by **2.0 points or more**, pick one family run and one v3-config run. At that point P(family is worse) rises above about 35%.
5. **v7 (Track B):** pick at most one v7 run, only if it passed the offline gate and its draws are at or above the family mean. Pair it with the best family run.
6. **Never** pick the NVARC-only 30.14 or 28.06 runs. **Never** let Kaggle auto-select: by standard Kaggle behaviour [U] it picks the two best public scores, which is selection by noise.

**Why these rules** (closed form; mean 35 for the family, 33 for the v3 config, independent sd 2.45):

| Picks | E[private best] |
|---|---|
| Two v5-family runs | **36.4** |
| v5-family + v3 config | 35.6 |
| v5-family + NVARC | 35.0 |
| Two v3-config runs | 34.4 |
| v3 config + NVARC | 33.1 |

If the family is in fact only 31, two family runs give 32.4 vs 33.6 for family + v3, hence rule 4.

Near the medal lines, +1 point of true mean is worth about +13-24 pp of silver odds [M, private_mc]. Picking by public max across configs mostly selects noise: E[max of 9 public draws] is 1.48 sd of selection bias.

---

## 7. What NOT to do

- **Don't submit version 4 as built** (section 2). Don't read its commit score as evidence: its caps were time-bound.
- **Don't read any single LB draw as a knob test.** The sd of a two-draw difference is about 3.4. No knob of 2.5 points or less can be resolved this way.
- **Don't switch earlier:**
  - The "switch at 200-240 like Anil" idea costs about -4 [M] and has no forum support. Anil gave no split, and Kris's "240 tasks in 4 h" is unverified and not stock-config.
  - Don't go pure Qwen (E about 26-28), don't add a 2nd full Qwen sample, don't use C=32, and don't use medium effort (13% on the arcprize table, broken template) or low effort.
- **Don't apply a blanket 30-50% "CV > LB" discount.** It is refuted for the direct prompt: arcprize xhigh scores 38.75% on public eval vs 42.36% on semi-private [V]. Do shrink our *own model's* deltas, by about 0.6 (it predicted 35.46 for an actual 31.53).
- **Don't change models:**
  - Flash-Next: 181 GB, needs vLLM 0.29+, licence unanswered.
  - GLM-5.3 / DeepSeek V4.1: 300B+.
  - ThinkingCap: PolyForm licence, smallest savings on hard sets.
- **Don't upgrade vLLM or the drafter, and don't change the image pin.** Don't enable experimental hybrid prefix caching or the server thinking budget without an A/B.
- **Don't drop NVARC TTT** (pupipop's "no-op" applies only to their port; sft139 hardcodes token ids 11/12). Don't spend time on NVARC SFT (forum [748895]: no gain).
- **Don't spend 11-23 quota h on a diagnostic eval2 commit.** Commit tests are the only quota use that matters.
- **Don't trust unverified numbers:** forum method claims, notebook titles (mayankraaz "35.9" is really 31.39), or the "+3 to +12 from REPL" estimate (C5 refuted).
- **Don't leave a slot unused** (15 were lost 10-09..10-22). Don't rely on in-session timers. Don't submit on 11-02 anything that cannot finish before 23:59.
- **Don't merge teams** (no value).

---

## 8. Open questions

1. **Re-tokenization drift** on the real Qwen3.8 tokenizer: does v4's overflow trigger on 100% of max-len-bound forced commits, or only on most? It does not change the decision; v5's fix and probe make it moot.
2. **Long-context KV behaviour at 81,920 / C24 on Kaggle.** Preemption count and tok/s after 2-3 h are seen only in hidden reruns, which we cannot observe. The rental showed -7 to -11%.
3. **Effect of `max-num-batched-tokens 8192` on L4** (the v6 commit answers this).
4. **Late-scoring selectability** [751292] is unanswered by staff. Treat 11-01 as the last safe slot.
5. **Remaining Kaggle GPU quota this week and the weekly reset day.** 2x L4x4 billing is official; the plan needs about 6-9 quota h in total.
6. **Rental credit balance** (last known ~$11.3 on 10-07; may have gone to RSNA). It decides whether Track B can run.
7. **Hybrid single-draw sd** (1.9-2.9 across verifications) and the true v3-config mean (32.8-33.4 posterior). Today's rerun will tighten both.
8. **Hidden-set NVARC solves in the 330-420 min window.** Eval2 has only 1-3 such task-solves, and the 20-task Kaggle log has none. The T420 gain is model-based.
9. **Whether the storage incident recurs.** The admin said "stable" at 10-23 01:35 [V 751344]; no user has confirmed since.
10. **Kaggle tie-break order** for equal scores (affects only public rank).

---

## 9. Evidence index

**Own data**

| Item | Location |
|---|---|
| v4 commit | `work_2026-10-23/v4b_v4_commit/` (`arc-agi2-hybrid-v4b.log`, `vllm_server.log` lines 20, 62, 155, 319, 326-327, 348; `qwen_records.jsonl`) |
| Code | `work_2026-10-07/hybrid/qwen_phase.py` (lines 33, 117, 158-176, 205-239, 245, 270-290, 340-353); `build_hybrid.py` (lines 18, 51, rerun `qwen_end = global_end_time - 600`) |
| Kernel metadata | `hybrid_nb_b/kernel-metadata.json` |
| Overflow | `research/c3_skeptic/sim_v4_overflow.py` and `..._output.txt`; `research/c3_skeptic/vllm_src/vllm_renderers_params.py` (line 436, `_token_len_check`) |
| Model | `research/own_results/model_v4h_output.txt` (base 35.46; T420 36.52; T420 + true60K 38.86, pessimistic 36.67; T420 rv3 37.48; v4 35.78) |
| Third-party time fit | `research/c1_skeptic/time_fit.json` (gamma 0.704, se 0.131, n 32) |
| G2 / G2c | `work_2026-10-07/qwen38/g2_results/g2.jsonl` (26/98; natural 16/25, forced 9/72); `g2c_results/` (60K 15/48; replays 24K 6, 32K 9, 40K 9, 48K 12, 55K 12/47) |

**LB / MC:** `research/leaderboard/lb_2026-10-23/...06_47_27.csv`, `private_mc_2026-10-23.txt`, `research/verify_c6/grid.txt`, `research/c6_skeptic/out/mc_skeptic_2026-10-23.txt`.

**Forum (fetched 10-23 via the Kaggle internal API)**

| Topic | Who / date | Content |
|---|---|---|
| [750546] | Anil Thomas, 10-18 19:43 | NVARC + Qwen3.8, 35 → 45 |
| [750546] | Kris Dreemurr, 10-18 22:33 | |
| [750546] | mikelou1, 10-19 / 10-20 | CV 79 ± 5%, 87% |
| [748082] | mikelou1, 10-11 to 10-18 | 25 / 36 / 40 / 66; "not a NVARC ensemble" |
| [748082] | Hieu Vy, 10-10 15:33 | 26.81 pure Qwen |
| [749415] | Bushi Liu, 10-21 17:51 | "as many attempts as I can until 12h" |
| [751344] | amn, Jeroen Cottaar, CPMP, mp, Kha Vo; Dustin 10-23 01:35 and 02:11 | Storage incident; admin says stable |
| [747515] / [746520] / [750234] | Dustin | Queue, one pending per team, Kaggle Error refunds the slot, pinned image, download time not counted |
| [751292] | | Late-scoring question, unanswered |
| [545503] | ARC 2024 host | Runs must finish before the deadline |
| [748895] | Dmitrii Gluzdov | NVARC SFT gives no gain |

**External:** arcprize.org `evaluations.json` (Qwen3.8-27B xhigh 0.3875 public / 0.4236 semi-private; low 0.1958 / 0.2278; medium 0.1708 / 0.1319); pivotools agentic-coding post (2026-02-02); imbue (2026-02-27); z-lab DFlash2 card / inco.ai; vLLM release notes v0.28-v0.32.


---

## Critic review (2026-10-23 15:40 UTC)

Scope: I re-checked the most load-bearing numbers against their sources, re-ran our own model for the actual v5 bundle, and read the forum dumps that the plan's mechanics rest on. Scripts: `research/critic/v5_combo.py`, `research/critic/think_grid_fallback.py`.

### A. Checked and correct [V]
- **Overflow mechanism.** `qwen_phase.py` line 117 counts untemplated tokens; line 245 gives `cap = 59,328 - n`; stage 2 = (n+52) + (59,328-n) + ~19 = 59,399, above 65,536 - 6,144 = 59,392.
  - vLLM `renderers/params.py`: `max_input_tokens = max_total_tokens - max_output_tokens` (lines 205-210), and `_token_len_check` raises.
  - `stream()` never checks the status. `finish()` parses only the text after the last `</think>`, which is empty, so the answer is lost silently.
  - v3 exposure is small: 3 of 98 G2 prompts have route-n > 14,265 (1 forced).
- **G2.** 26/98 = 16 natural + 9 forced + 1 continued, on 4.21M tokens.
- **G2c.** 15/48 at 60K, of which 12 natural and only 3 forced. Replays: 6/9/9/12/12.
- **v4 commit log.** NFS load 65.45 s; KV pool 1,201,930 (18.34x at 65,536, so 14.67x at 81,920); the 2048 warning; prefix-cache hit 0.0%; 341 tok/s; 3 -> 5. During the forced-commit waves, prefill peaks at 2.03-2.10K tok/s while decode drops to 15-130 tok/s.
- **arcprize.** Qwen3.8 xhigh 0.3875 / 0.4236; low 0.1958 / 0.2278; medium 0.1708 / 0.1319.
- **Late scoring.** ARC 2024 host (Greg Kamradt, [545503], 2024-11-11): "submissions must complete before the competition close".
- **Section 6 closed-form table.** Correct: 36.38 / 35.60 / 35.02 / 34.38 / 33.12; 32.38 vs 33.60.

### B. Corrections (most important first)
1. **Today's slot is slipping.** At 15:38 UTC nothing had been submitted (CLI: newest is still 56925036 from 10-08). `arc-agi2-hybrid-v4b` has been RUNNING since 15:35, presumably the v5 commit.
   - The 10-23 slot expires at 23:59 UTC. Submit `-v 3` as soon as Eesh approves.
   - Alternative: if the v5 commit passes by about 17:00 and Eesh prefers, submit v5 today instead. That gets the first v5 hidden-run health signal a day earlier, before the 10-29 freeze.
   - Either way, do not let the slot lapse. "15 lost 10-09..10-22" should read **14**.
2. **`submit_hybrid.sh` would never submit again as written.**
   - Its guard `grep -q "v4h hybrid"` matches the 10-08 submission, so it exits "already submitted" every day.
   - A single shot at 00:00 also fails whenever the previous run is still scoring (the one-pending rule, Dustin [747515] 10-08 22:27).
   - Needed: a poller every 20-30 min from 00:05 to 23:30 UTC. It submits only if no submission is dated today (UTC) **and** none is pending, reads `-v N` from a file, and logs.
   - The laptop must be awake (thermal-shutdown history), so set StartWhenAvailable and WakeToRun, and keep a manual fallback.
3. **The v5 commit can fail spuriously.**
   - Cell 10 passes only `--max-outputs 24 --min-start 600 --admit-margin 300` in commit mode. If 720 becomes the `--sweep-margin` *default*, the commit's time-bound caps fall from 17,681 to about 14,600 tokens (≈ (1,206 - 60) × 15 × 0.85).
   - v4 got only 2 Qwen solves at 17.7K, so P(0 solves) is about 20-25%, and "hybrid ≥ 4" can fail on a healthy build.
   - Fix: put 720 on the rerun path only, or pass `--sweep-margin 480` in `qwen_extra`. Or relax criterion 1 to: hybrid ≥ NVARC-only, at least 1 attempt changed, 24/24 parsed.
   - More generally: cell 10 passes no client flags, so every v5 setting must be a `qwen_phase.py` default or be appended to the rerun command. `--max-model-len` feeds both the server and the cap.
4. **Probe design.**
   - The commit routes the 24 *shortest* no-candidate prompts, so "the longest routed prompt" never reaches the max-len-bound branch (n_t > 14,189 at 81,920). Use the longest prompt in the whole eval file.
   - Use the rerun cap formula, not the time-bound cap.
   - Run the probe before the smoke wave, so its ~40 s prefill does not depress the ≥320 tok/s criterion.
5. **Slug trap.** `build_hybrid.py` writes `id = eeshsaxena/arc-agi2-hybrid-v4`, the slug that failed to start on every push (HANDOFF 10-07). v5, v6 and v7 must push from `hybrid_nb_b` with id `...-v4b`.
6. **Lever table double-counts route_votes 3.** Joint model run (`v5_combo.py`):

   | Config | E |
   |---|---|
   | T420 + true60K + rv4 | 38.86 |
   | T420 + true60K + rv3 | 39.00 |

   - rv3 adds **+0.14 raw (+0.08 shrunk), not +0.5**. With T420 and a 61K cap, Qwen covers about 47 outputs per half, fewer than the 56 one- and two-vote outputs, so the 3-vote outputs are never reached anyway. Keep rv3 (no downside), but don't count it.
   - Whole v5 (T420 + true60K + rv3): +3.54 raw, so **+2.1 shrunk**; with the pessimistic rate ×1.15, +1.35 raw (+0.8).
   - "v5 ≈ 35" survives only through the joint run: about 33 + 2.1 + 0.2 (fix, sweep) ≈ 35.3, with a model-internal range of about 33.8-35.3 before model error.
7. **Lever 3 evidence is per-output, but the budget binds per token.**
   - G2c solves per 1M tokens: 24K 4.91, 32K 5.73, 40K 4.75, 48K 5.43, 55K 5.06, 61K about 5.7-5.8 including answers. That is about +12% per token over 45K.
   - The rental's -7 to -11% tok/s at 81,920 cancels most of that per wall-clock hour.
   - The model's +1.0 comes entirely from *tier reallocation*: a ×1.38 per-output multiplier on the 1- and 2-vote tier, against dropping no-candidate tail outputs. G2c support for that: votes ≥1, n = 21, 8 vs 6. Label it [M], not [V].
   - The no-candidate tier (including tasks NVARC never reached) gets essentially no Qwen coverage in v5.
8. **The health rule cannot see a dead Qwen phase in v5.**
   - In v3, Qwen filled about 66 no-candidate attempt_1 slots, about 9% of the 495,708 B, so a deficit test works.
   - In v5, Qwen's roughly 94 outputs mostly replace attempt_2 on low-vote outputs, so a dead Qwen phase may move total_bytes by only 0-5%.
   - Cheap fix (optional; check the rules first; it carries pipeline telemetry only and leaks no labels): after the final merge, append trailing whitespace so that `total_bytes % 1000 = min(999, answers_merged + 500 × server_up_within_15min)`. This is at most 999 bytes, still valid JSON, exception-safe, and the code is 0 if Qwen never ran.
   - It gives exact hidden-run Qwen health and partly answers open questions 2 and 8, instead of reading the noisy LB.
9. **"Kaggle Error refunds the slot" is narrower than stated.**
   - Verified only for system "Kaggle Error" (Dustin [746520], 10-07 14:29).
   - Not refunded: Notebook Threw Exception, Notebook Timeout, and scored-but-degraded runs (the 0.00 and minus-10-point runs in [751344]).
   - A Kaggle Error that arrives after 12-18 h (CPMP 10-22) still costs the day.
   - So every new v6/v7 cell (the `/tmp` copy, size check, probe, telemetry) must be wrapped in try/except, with no bare asserts in notebook cells.
10. **Final-week queue risk is not modelled.**
    - Dustin, 10-12: "a submission every other day per team is about what we have capacity for".
    - Queue history: about 33 h (10-10), about 14 h (10-13), 3-5 h (10-16).
    - Teams whose last submission was on that day: 371 on 10-22, against 30-60 a day in early October.
    - Our run takes about 11.7 h, so any queue above about 12 h breaks the daily cadence.
    - Plan for **4-8 family draws, not 5-8**. Have at least 2 healthy family draws *scored* by 10-29, count on nothing after the 10-31 slot, and set provisional final picks after every new score.
11. **Public-notebook herd risk is uncovered.**
    - `kernelsPublishingDisabledDeadline` = 10-26 23:59 UTC (GetCompetition). Until then, a public NVARC+Qwen hybrid scoring 35 or more could be forked by hundreds and lift the bronze and silver lines by 1-3 or more. The MC's "+60 climbers" does not cover that.
    - The current public maximum is 33.89 (koushikrudra "Failed in AIMO", 963 votes).
    - Check public notebooks daily through 10-26. Widen P(silver) to about 0.6-0.9 until 10-27.
12. **GPU quota.**
    - 30 h a week, which is 15 h of L4x4 (forum [689054]; Dustin fixed the 2x accounting about 10-05).
    - The quota is shared with all of Eesh's Kaggle work (RSNA sub kernels ran 10-21/22), and HANDOFF calls it "low".
    - This week's needs: v4 (done), v5 (running), v6, v7, plus any recommit, about 7-10 quota h.
    - Check the remaining quota and the reset day before pushing v6. This is a blocker, not an open question.
13. **Single-source weights.** The Qwen weights are the third-party Kaggle Model `mikedan7/qwen3-8-27b-fp8-official` v1. If it disappears, every later run silently becomes NVARC-only, about 29 ("Qwen weights not found, skipping"). Runs already scored are unaffected. Check the model page before each submission.
14. **v6 storage copy.**
    - Kill `cp` before falling back to `/kaggle/input`; two readers on a slow mount slow each other.
    - Also log the filesystem type of the kernel-output sources (the py312 bundle and the unsloth utility), which could sit on the dataset cache.
15. **Labels.** The section 0 medal lines are the scores needed to *strictly beat* the current cutoffs. The cutoff scores themselves (06:47 CSV) are:
    - bronze 31.81 (rank 319)
    - silver 32.64 (rank 159)
    - top-100 34.03 (rank 100)
    - gold 66.53 (rank 16)

### C. Lever checked and rejected
**Fallback to a grid from the thinking trace** (to fill an empty attempt_2, or rescue a failed stage 2). On the 33 wrong G2c 60K outputs, **0** had the correct grid anywhere in the thinking, and only 12/33 contained any JSON grid. Not worth adding.

### D. Net effect on the plan
- The direction holds: do not submit v4, ship the v5 fix, freeze the code on 10-29, and choose picks by method.
- Change these:
  - Submit today before 23:59.
  - Fix the poller.
  - Keep the commit-mode sweep margin at 480 and move the probe.
  - Re-base the v5 expectation on the joint model (about 35, roughly 34-36 before model error; drop rv3's +0.5).
  - Add a Qwen-health signal that works for v5.
  - Budget for queue-driven slot loss.
  - Check quota and public notebooks until 10-26.
