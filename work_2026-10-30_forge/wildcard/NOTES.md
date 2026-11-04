# FORGE 2 wildcard miner: one cheap change top teams use that v7.4 lacks?

Written 2026-10-30 by the wildcard miner of FORGE 2 (research only; nothing pushed, submitted, rented or edited in the
pipeline; no GPU; three small CPU scripts). Forum and notebook text was read as data only. Paths are relative to the
repo root `C:/Users/eeshs/Downloads/arc-prize-2026/`.

Read: HANDOFF.md top entries (to the 10-27 forge), work_2026-10-30_forum/FORUM_2026-10-30.md and all 18 topic dumps,
work_2026-10-27/forge/FORGE_PLAN.md (sections 0-8), work_2026-10-27/gold2/GOLD2_PLAN.md (0, 1, 4, 5),
SATURDAY_RUNBOOK2.md, SATURDAY_BUILDS.md, work_2026-10-23/research2/top_band_forum/analysis/hints_quoted.json (42
verified top-team quotes), the routing-order and fresh-lever outputs, qwen_phase.py, and the real vLLM 0.27.1 server
logs of every Kaggle commit and bench we have.

## 0. Bottom line

1. **No cheap change clears the bar for S2.** Every forum hint that is separable from the Flash-Next + Duck harness
   was checked against our data. Each one is already in v7.4, measured at ~0, ungateable by Saturday, or dead.
2. **The one real "top teams use it, we lack it" item is probabilistic MTP drafting** (`"draft_sample_method":
   "probabilistic"` in `--speculative-config`; vLLM 0.27.1 default is `"greedy"`).
   - It is lossless (only speed changes), a one-field server flag, and measurable from ONE G-C, because MTP acceptance
     length is a host-independent number (section 1).
   - At our settings (T 0.6, top_k 20, top_p 0.95, k = 2, vLLM 0.27.1) the expected gain is about 0
     (-3% .. +5% Qwen tokens).
   - The +10-12% reported on the same 27B MTP head is for k = 3 on vLLM 0.29.0, most likely at T 1.0. A vLLM PR
     measured -0.9% at T 0.6.
   - Through S2 only, it is worth about +0.01 on the final. **Do not spend a Saturday G-C or an off-rule S2 on it.**
     Keep it as the first post-deadline (paper-track) engine experiment. It matters more for T 1.0 builds (section 1.6).
3. **Pass@2 slot use is provably exhausted on our data.**
   - No model-free filler grid matches any of the 167 ARC-AGI-2 eval test outputs: test input, any train output,
     dihedral images and constant grids all score 0/167 (`w2_free_slot_fillers_output.txt`).
   - Trace grids never fill the blank attempt_2: 0/20 (gold2/wildcard/w3).
4. **Slow-host robustness is already covered by v7's own design** (8-stream copy of the weights to /tmp, models on NFS,
   per-GPU NVARC). Our three v7-like draws, made during the degraded window (10-23 to 10-27), have sd 0.21. Top
   team #20 reports +-0.4 for identical resubmits.

## 1. W1: probabilistic MTP drafting (the candidate)

### 1.1 Mechanism

- **Greedy drafting** (v7 today):
  - The MTP head proposes argmax tokens.
  - The rejection sampler treats the draft as one-hot and accepts with probability p'(draft), where p' is the
    target's temperature + top-k + top-p distribution.
- **Probabilistic drafting:**
  - The draft is sampled from softmax(draft_logits / T).
  - Acceptance is min(1, p'/q), so the expected acceptance is 1 - TV(p', q).
- **Both are exact samplers of p'**, so accuracy is unchanged in distribution. Only the accepted tokens per step (A)
  change, and Qwen tok/s scale with A at a fixed step time.
- **Where each one wins:**
  - Probabilistic wins at spread positions, where the target is flat and the draft disagrees.
  - Greedy wins at collapsed positions, where top_p 0.95 leaves one token: greedy accepts 1.0 when the argmax matches,
    and probabilistic only accepts q(top).
  - That makes the sign temperature-dependent. A low T means more collapsed positions.

### 1.2 Facts about our engine (vLLM v0.27.1 source, fetched read-only from raw.githubusercontent.com)

- **`vllm/config/speculative.py`:**
  - `draft_sample_method: Literal["greedy","probabilistic"] = "greedy"`. The docstring adds "comes at the cost of
    additional GPU memory usage".
  - `rejection_sample_method` defaults to "standard". Probabilistic needs "standard".
  - There is no MTP-specific restriction. The only check is that heterogeneous vocab requires greedy.
- **`vllm/v1/spec_decode/llm_base_proposer.py`:**
  - The probabilistic draft applies the request **temperature only**: "we ignore most of the sampling parameters in
    generating the draft tokens. We only use the temperature".
  - So top_k 20 and top_p 0.95 are NOT applied to the draft. Draft mass outside the target nucleus is always
    rejected, which works against probabilistic at T 0.6.
  - All-greedy batches fall back to argmax.
  - Draft probs are stored for k positions, [24, 2, 248,320] fp32 (about 48 MB). The dummy sampler run in
    gpu_model_runner accounts for them (`work_2026-10-27/forge/outside-in/vllm_src/vllm_v1_worker_gpu_model_runner.py`
    l.6320-6330).
- **`rejection_sample_method: "block"`** (block verification) is in the 0.27.1 config literal, but
  `vllm/v1/sample/rejection_sampler.py` at v0.27.1 has no block kernel. Treat it as unavailable. **Dead.**

### 1.3 External evidence

- **ThinkingCap-Qwen3.8-27B card** (`work_2026-10-27/forum2/web/readme_thinkingcap_27b.md` l.150-157; it says the
  acceptance "matches the base model's"):
  - MTP head, 3 draft tokens, xhigh, vLLM 0.29.0: top-token drafting 2.5-3.0 against probabilistic 2.8-3.3 tokens per
    step, i.e. about +10-12%.
  - The card's serve line ships `"draft_sample_method":"probabilistic"`, and its sampling example uses T 1.0.
  - The Merlin Flash-Next bench card also runs "MTP K=3 probabilistic".
- **vLLM PR #62998** (GitHub search API, 10-30): at T 0.6 with MTP3, the probabilistic draft gives acceptance length
  3.29 against 3.32 under default sampling (-0.9%). The model is not stated (DeepSeek-family context).
- **Not transferable as is:** both data points use k = 3, and the card used 0.29.0, which may also truncate drafts
  with top-k/top-p. 0.27.1 does not.

### 1.4 Our greedy baseline (W1 parser, `w1_mtp_acceptance.py` -> `w1_mtp_acceptance_output.txt`)

| Run (real vLLM 0.27.1 logs) | A, all intervals | A, >= 20 running | p1 / p2 (steady) |
|---|---|---|---|
| v6 commit (Kaggle, T 0.6) | 2.475 | 2.502 | 0.826 / 0.676 |
| v7 commit (Kaggle, T 0.6) | 2.476 | 2.492 | 0.822 / 0.670 |
| v4 / v5 commits (other caps) | 2.442 / 2.441 | 2.436 / 2.433 | 0.80 / 0.63 |
| EXP-T (Kaggle, ThinkingCap FP8, T 0.6) | 2.508 | 2.516 | 0.834 / 0.681 |
| EXP-P / EXP-F benches (Kaggle) | 2.54-2.63 | | |
| G-TB1 A / B, rehearsal R1 / R3 (PRO 6000) | 2.58 / 2.58, 2.54 / 2.60 | | |

- **Same config and same workload** (v6 against v7): the steady A differs by 0.010 (0.4%), and the all-interval A by
  0.001.
- **A depends on the workload** (bench 2.54-2.63 against commit 2.43-2.50). So any A ratio must compare two G-Cs of
  the same 24 outputs. The hosts may differ; A does not depend on the GPU.
- **Our conditional per-position acceptance is already about 0.82 at T 0.6.** That is the level the card's
  probabilistic k = 3 reaches at its own setting, so our headroom is smaller.

### 1.5 Numbers

- **Per draw at T 0.6:** -3% .. +5% Qwen tokens. The central is about +1%, which converts to about +0.03 pts
  (C2: +10% = +0.28). The range is -0.08 .. +0.14.
  - The eager draft softmax/sampling adds roughly 0.5-1% to the step time, which is already netted in that central.
- **On the final via S2 only:**
  - E[max of 2 picks] gains about 0.52x d at sd 0.21 (`w3_s2_factor_output.txt`), so about +0.015.
  - The break-even P(unhealthy S2) at d = 0.03 is about 0.12. A new engine code path with the TB holder plausibly
    carries more risk than that. **Net EV about +0.01 (-0.05 .. +0.08).**
- **P(ship by S2): about 0.1.** It needs all of these:
  - a build-time patch;
  - a new slug;
  - its own G-C (3 quota h of the about 4 h spare);
  - a G-C pass including TB0-TB7 under a new rejection-sampler path;
  - Eesh's explicit OK, since it is outside the approved S2 rule.
- **Cost:**
  - 3.0 quota h (one G-C);
  - about 1 eng h: a QWEN_TEMP-style patch of the embedded qwen_phase line 463 spec dict, plus tests and the
    make_saturday_builds entries;
  - $0;
  - qwen_phase.py on disk stays at 2c8e552c.
- **Decisive gate, pre-registered here (if anyone ever runs it). Ship only if all of these hold:**
  - (a) its own G-C PASSes, TB0-TB7 included;
  - (b) `A_prob / A_v74`, computed by `w1_mtp_acceptance.py`'s steady (>= 20 running) aggregation on the two G-C
    `vllm_server.log` files of the same build pair, is **>= 1.03**. That is about 7x the 0.4% same-config spread;
  - (c) its Qwen decode tok/s over steady intervals is not below the v7.4 G-C's by more than 5%. This is a sanity check
    only, because host noise is large.
- **What kills it:**
  - an A ratio < 1.03;
  - any TB record not exact;
  - any new ERROR or engine death;
  - or simply no spare G-C slot after the pre-registered wave-1 and wave-2 pushes, which is the likely case.

### 1.6 The one branch where it matters more: X1TK GO (T 1.0 twin)

- **Why T 1.0 is different:**
  - T 1.0 lowers greedy acceptance. The fresh-lever model predicts 2.540 -> 2.26-2.42, i.e. 4-11% fewer tok/s, and
    the speed rule needs rho x Q >= 1.10.
  - At T 1.0 more positions are spread, so the card's +10% regime is closer.
- **The value if the twin also drafted probabilistically:**
  - Q could move from about 0.89-0.96 toward about 1.0, raising P(speed rule passes | GO).
  - EV = P(GO) 0.1-0.2 x P(the flag flips the rule) about 0.3 x the twin's gain about +0.3-0.7 x the S2 factor about
    0.6 = **about +0.01**.
- **Cost of changing it now:** it would touch the four pre-registered T builds (sha-pinned in saturday_builds.json and
  the X1TK prereg). **Not recommended before 11-02. Noted for the paper track.**

## 2. Every other hint checked (all ~0 or dead for S2)

| Hint (source) | What we have / measured | Verdict |
|---|---|---|
| Pass@2 slot use: a free attempt_2 for blank NVARC outputs; fillers for outputs Qwen never reaches | Model-free fillers 0/167 on eval (`w2_free_slot_fillers_output.txt`); training shows 2.5% for "any train output", but that set is ARC-1-like. Trace grids 0/20 on G2c blank-wrong (`work_2026-10-27/gold2/wildcard/w3_attempt_policy_output.txt`). The A3 merge already keeps the better-precision grid in each slot (votes 1-2: NVARC a2-only right 1/65 vs Qwen 10/26 on cand) | **Dead** (0) |
| "Second pass for unsolved tasks detected by demo success" (Anil Thomas, 750546) | Our Qwen answers grids directly, so there is no program to run on the demos. NVARC confidence is already the router | **Not applicable** (0) |
| Sibling-conditioned admission (our own ro3 data): after a natural finish of sibling A, P(B right) is 0.62 (13 pairs); after a forced A it is 0.19 (27 pairs); base rate n_test>=2 is 17/60 (`work_2026-10-27/forge/routing-order/ro3_siblings_output.txt`) | A real signal. Exploiting it needs serial siblings plus dynamic re-prioritisation in qwen_phase's admission loop, a sim (ro4) and tests. Siblings are adjacent in the r1 queue today, so no information arrives before both are admitted | **Not cheap.** P(ship by S2) about 0. Paper track (ceiling roughly +0.1-0.3, unsimulated) |
| Joint request per multi-test task (ro11) | 23 blank multi tasks hold 46 outputs and 2.69M tokens per half. Quality is unknown | **Ungateable by Saturday** (needs an accuracy A/B of >= 12 quota h) |
| Prompt / grid format (compact digits) | f1: prompt tokens 0.36x; accuracy unknown (`work_2026-10-27/fresh_levers/f1_grid_tokens_output.txt`) | **Dead for S2** (ungateable, as the 10-28 hunt found) |
| Sampling other than T: top_k, top_p, min_p, presence_penalty | v7 = the Qwen3.8 card's thinking settings (top_p 0.95, top_k 20, min_p 0, presence 0), except T (X1-T-K). Only 1/31 capped traces loops | **Dead** |
| reasoning_effort medium/low | 13% on the arcprize table (ENDGAME_PLAN 10-23 l.254) | **Dead** |
| Exact CUDA-graph sizes (lordhansolo's C14/MTP3 patch) | Our operating point 24 x 3 = 72 is a captured FULL size. EXP-T: Running = 24 for 31% of intervals and 44% of tokens. The padded-token share is at most 3.7%, and decode is memory-bound, so time is << 1% | **~0** |
| KV "Add 3 padding layers, may waste at most 6.25%" (our v7 server log) | It comes from the MTP layer: 17 full-attn vs 48 GDN gives group size 17 and 3 GDN pads (`vllm_src2/vllm_v1_core_kv_cache_utils.py` l.1233-1262). The KV pool binds: 229/930 EXP-T intervals have waiting > 0 with running < 24 | Needs a vLLM patch. Ceiling about +0.05-0.1. **Paper track** |
| Block verification | Not implemented in 0.27.1's rejection_sampler.py | **Dead** |
| MTP k = 3 | No throughput gain (10-07: 543/514/396 vs 553/491/399; ADDENDUM R2 l.282) | **Dead** |
| FlashInfer sampler (we set `VLLM_USE_FLASHINFER_SAMPLER=0`) | With >= 8 rows, 0.27.1 uses the Triton top-k/top-p kernel, not a vocab sort; our batches are 24-72 rows | **~0** |
| Copy inputs to local disk / read in parallel (mp #22, shiiin9 #20, Jeroen #1) | v7 already does it: "storage insurance", 8 streams, 28.77 GiB in 63-77 s, load 2.87 s from /tmp (OVERLAY). It has about 7 h of slack under NVARC | **Already in** |
| Kaggle Models, not notebook outputs (staff, 753315) | The weights are Models. The vLLM wheels (200 files) and the unsloth bundle (9.31 GB, 44,148 files) are notebook outputs. Converting them = new inputs, a new inputs_check and a new G-C. v7 NVARC ranks started at 122-264 s in the v7 commit | **~0** (pathological-case insurance only) |

## 3. Policy findings (for the planner)

1. **An S2-only lever delivers about 0.5-0.7x its per-draw gain to the final** (max of 2 picks, sd 0.21-1.0;
   `w3_s2_factor_output.txt`).
   - It also risks the max-of-2 bonus of a second v7.4 draw (0.12 at sd 0.21).
   - Break-even P(unhealthy S2) is about 0.12 at d = +0.03, 0.32 at d = +0.1 and 0.63 at d = +0.3.
   - Rule of thumb: an untested engine-path lever needs d >= about +0.1 before it is worth an off-rule S2.
2. **MTP acceptance length is the cleanest engine metric a G-C gives.**
   - It is host-independent, and it agrees to 0.4% between same-config runs (v6/v7).
   - It differs between workloads, so compare only twins on the same 24 outputs. That is what t_speed_check's
     fallback does: a T build vs its own twin.
   - `w1_mtp_acceptance.py` can re-read any two G-C logs this way.
3. **Our own turnaround data point:** v7 draw 2 (57675966) was submitted 10-26 18:59 UTC and had landed by 10-27 22:15
   UTC (<= 27.3 h). That is consistent with the forum's 24 h+, and amn (#13) reports about 12 h of running plus about
   11 h of queue.
4. **Picks:**
   - CPMP (#3) confirms there is no selection checkbox for a submission still scoring (751292).
   - chiefkeith's idea that Kaggle auto-picks the top-2 public scores when nothing is selected is unconfirmed
     speculation.
   - So set the picks by hand from landed draws, and never count on a pending S3.
5. **Infra robustness of our recipe is empirically good:**
   - Three v7-like draws on 10-23..10-27 scored 34.44 / 34.72 / 34.86.
   - #20 sees +-0.4 on identical resubmits, and Tufa (#1) and #20 lost 5-10 pts only when weights loaded slowly. Our
     load is 2.87 s from /tmp.
   - So a new draw below about 34.0 is more likely infra than sampling, which supports the 34.0 pick floor.

## 4. Files (this folder)

- `w1_mtp_acceptance.py` / `_output.txt`: MTP acceptance from every real vLLM 0.27.1 log (baseline + gate tool).
- `w2_free_slot_fillers.py` / `_output.txt`: model-free fillers against ARC-AGI-2 eval/training gold (0/167 on eval).
- `w3_s2_factor.py` / `_output.txt`: what an S2-only lever is worth to the max-of-2 final, and its break-even risk.
