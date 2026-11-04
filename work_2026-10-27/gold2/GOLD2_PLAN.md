# GOLD2 PLAN: is there a gold (or top-100) path by 11-01, and what to do Tue night to Sat

Planner output of the gold-swing workflow wf_d8a56aa5-043 (launched ~19:45 UTC 10-27). Inputs: the six miner reports
(gold2/miner_facts, miner, miner-engine, lb-evidence, integration, wildcard), the two skeptics (gold2/verify-data,
gold2/verify-feasibility), forum2/FORUM_UPDATE_2026-10-27b.md, HANDOFF.md (top runbook and lines 100-160),
forge/FORGE_PLAN.md sections 0, 1 and 5, and work_2026-10-24/gold/GOLD_TRACK_PLAN_2026-10-24.md.
Paths are relative to `work_2026-10-27/` unless they start with `work_`.

New files written by the planner (gold2/planner/):
- `x1_gate.py`: the pre-registered X1 verdict in code (section 2.1). Selftest: `x1_gate_selftest_output.txt`, ALL PASS
  (the 27B's own G2c traces come out KILL at 15/48).
- `plan_math.py`, `plan_math_output.txt`: P(X1 CONTINUE), the EV of X1, and P(best public > 36.25).

Labels: [V] read from a primary source (path given), [U] unverified, [M] arithmetic. Nothing was submitted, pushed,
posted, forked or downloaded by the planner.

State at writing [V lb-evidence/raw/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T20_06_15.csv]: we are
#113 at 34.86 (v7 draw 2; draw 1 was 34.72), 6 subs. Gold line 69.44 (rank 16). Top-100 line 36.25 (ranks 99-100).
Silver line 32.78.

---

## 0. Bottom line

1. **No gold-scale path can ship by 11-01. P(gold) < 0.5% [M].** Inside v7's design, any model or engine swap tops
   out near +10 points, because the routed set is fixed: p_mult 5.0 gives +10.06 [M verify-data/v5_pmult_ceiling_output.txt].
   Gold needs +34.6. The 55-75 band runs a 12 h multi-attempt agent harness. Our two measured ports of that harness
   failed their gates, at rho 1.11 and 0.96 [V HANDOFF EXP-2, EXP-2b]. On the leaderboard, harness teams on the 27B
   score as high as Flash-Next teams (lb-evidence recipes B vs C).
2. **No engine or model swap reaches top-100 scale (+1.4) either.**
   - Flash-Next (FN) EXL3: -2 to +1.5 against v7, central about -0.5 (both skeptics). It is about 0.4 worse again against
     v7.3, because tabby cannot run v7.3's inline thinking-budget commit.
   - FN EXL3 has P(a healthy scored draw by 11-01) of about 0.04 if ported blind, or about 0.005 behind the quality gate below.
   - Merlin + 27B runs at 0.93-1.15x, which is below v7.3 even before it loses that commit.
3. **The realistic best is execution:**
   - S1 = v7.3 at the Saturday reset (+0.53 per draw).
   - S2 = v7.4 (+0.98, if rows8 passes G-R), otherwise a second v7.3 draw.
   - This puts the best public score above the 36.25 top-100 line with P about 0.25-0.6 [M plan_math_output.txt (3)].
   - Cost about 8-9 quota h of the 30, $0, and about 2 engineering h to prebuild. Silver is safe in every branch.
4. **One gold-relevant unknown can still be bought cheaply: FN's accuracy on ARC.**
   - Experiment X1 measures it on one rented RTX PRO 6000 on Wed, for at most $4.5 of the existing $6.16 credit. It uses
     no Kaggle quota and no slot.
   - Expected verdict KILL: P(CONTINUE) 0.014-0.17 across priors, about 0.03-0.06 weighted [M]. EV about +0.03 points.
   - Run it only to close the question, and only on Eesh's OK.
5. **Do not port any engine blind. Nothing displaces S1 = v7.3.** FN can only ever take S2, and only after it passes
   X1 and a Kaggle commit gate.

---

## 1. Ranked table of paths

Gains are public points per draw, against v7 unless noted. "P(ship)" means P(a healthy scored draw by 11-01 23:59 UTC).

| # | Path | Gain (central, range) | P(ship) | Cost: quota h / $ / eng h | First blocker | Verdict |
|---|---|---|---|---|---|---|
| 1 | **v7.3** = v7 + route r1 + INLINE_COMMIT (TB) | **+0.53** (+0.3..+0.7). TB +0.43 (0.31-0.59) [V HANDOFF forge-critic (4)+(5b)] plus r1 +0.1 [V FORGE_PLAN row 5] | ~0.85 [M] | ~3 (commit) / 0 / ~1 (prebuild + readout) | G-C commit test at the reset; the reset hour is [U] | **S1** |
| 2 | **v7.4** = v7.3 + ROWS8 | +0.45 more (+0.25 if the DFS ratio is 0.75-0.82), so **+0.98**; P(G-R) ~0.6 [V FORGE_PLAN row 1, G-R] | ~0.45 [M] | +2.1-2.8 (bench) +3 (commit) / 0 / ~1 | the rows8 Kaggle bench at the reset | **S2** if G-R and G-C pass |
| 3 | v7.3 second draw | 0 to the mean, about +0.9 to E[max] of the 2 picks at sd 1.65 [V FORGE_PLAN section 0] | ~0.7 | 0 extra | none | S2 fallback |
| 4 | FN EXL3 3.05 bpw on exllamav3 1.6.5 + tabby, TP4, MTP 2, C24, in v7's design (P1) | **-0.5** (-2..+1.5) vs v7 [M both skeptics]; subtract ~0.43 more vs v7.3 (no TB on tabby [V integration section 1.3]) | 0.04 blind (0.002-0.24) [M verify-feasibility section 5]; ~0.005 behind X1 [M plan_math (1)x(2)] | X1 ≤ $4.5; X2 ~$5 (top-up) or the Saturday commit; 3.2-6.4 quota h; 12-16 eng h (550-800 lines) [V integration] | **No ARC-AGI-1/2/3 score for FN exists anywhere** [V miner_facts/web/arcprize_evaluations.json]. Next is MTP under TP at C24: MTP `supports_tp False`, issue #474 [V verify-feasibility section 1] | **X1 only**; port only on CONTINUE |
| 5 | Merlin 2.5.2 + our 27B FP8 (+DFlash2/DSpark), #10's public assets | 0.93-1.15x, i.e. -0.2..+0.4 by C2 vs v7, so about -0.6..0 vs v7.3. It runs v7's two-stage commit, so it needs ≥1.16x just to tie v7.3 [M] | ~0.1 | ~2 (bench) +3 (commit) / or $4-5 rental / 4-6 | Our L4 measurement puts DFlash2 at 0.85-0.93x of MTP-2 [V miner-engine]; Merlin's L4 speed is unmeasured; Merlin's manifest says `gpu_tested false` [V integration section 0] | Dead for 11-01 |
| 6 | FN + our Mode A harness (S5) | 0 (-3..+4) [M lb-evidence switch_value.json] | <0.01 | two unmeasured changes in 2 slots | no FN number; Mode A failed twice on the 27B | Dead for 11-01 |
| 7 | Stock vLLM 0.31/0.32 + 27B | about 1.0x: L4 long-context decode is KV- and all-reduce-bound (391.3 / 391.1 / 387.7 tok/s tuned vs untuned) [V HANDOFF EXP-F v2] | n/a | | no speed source | Dead |
| 8-11 | FN W4A16 (Merlin or stock 0.32); FN GGUF; pure 12 h gold-band recipe; other big MoEs | see section 4 | | | | Dead |

### 1.1 Conflicts between the reports, adjudicated

1. **KV room for FN EXL3 on 4x L4.**
   - miner_facts says 1.8-2.1M tokens. It left out the fp16 indexer planes (320 B per token per QSA layer) and the
     full-size MTP draft cache, which sits on GPU0.
   - With both included, cache 8,8 gives about 1.28M tokens, close to v7's 1,231,485. 24 x 81,920 fits only at about 4,4
     [M verify-feasibility section 2; verify-data/v3_kv_room_output.txt].
   - So memory fits, but it is no better than ours.
2. **"FN central ~1.15x, about +0.4"** (miner_facts) used the uncorrected 1.40 speed. At the engine miner's
   calibrated p50 of 1.04 it is 0.86x, a loss [M verify-data/v2_fn_gain_mc_output.txt].
3. **"Merlin W4A16 FN is blocked by glibc"** (integration) applies only to Merlin 3.0.0 (GLIBC_2.38).
   - Merlin 2.5.2 is manylinux_2_34 and installs offline on Kaggle [V integration section 0].
   - That path is still dead, but on KV room: codjjj's 4x L4 notes give a 516,798-token pool at 8 sequences
     [V MINER_ASSETS, their claim], which is about 6 sequences at 81,920 against v7's 24 [M].
4. **"An asset upload predicts a jump" (base rate 3%)** does not hold for this window.
   - From 10-13 to 10-27, 21 of the 101 teams at 28-46 jumped by +13 or more within 5 days; 18 of those 21 hold no FN
     asset [M verify-data/v1_jump_wave_output.txt].
   - The 27B redeployers jumped further (Sakayori +36, amn +34) than the FN teams did.
5. **Every FN and Merlin gain above was quoted against v7.** The comparison that matters is against v7.3, which keeps
   TB (+0.43) and runs on the 0.27.1 holder only. The TB patch disables itself on any other holder by its sha check
   [V integration section 3].
6. **kibuna's Kaggle weights equal turboderp's HF branch `3.05bpw_h5_ng5`, file for file and byte for byte**
   (85,138,838,560 vs 85,139,442,313 bytes; the difference is README and .gitattributes)
   [V miner/raw/hf2/exl3_305_three_way_compare.txt]. So a rental can test the exact bytes a Kaggle run would load,
   fetched from HF on the rental rather than on the laptop.

---

## 2. The decisive experiment (before the reset) and the Saturday sequence

### 2.1 X1: FN quality and MTP probe on one rented GPU (Wed 10-28), pre-registered here

**Question.** On our routed outputs, at our caps and with our forced commit, does FN solve enough more per token than
the 27B to be worth a slot?
- The 27B baseline is 15/48 at 3,067,027 DET (G2c) [V gold_rental/kit/g2c_baseline_per_output.json; `exp_t_score.py`
  reproduces it from the baseline's own traces].
- Token counts and solves do not depend on the GPU [V exp_t_kaggle/EXPT_PREREG.md]. MTP is lossless [M], so a
  single-GPU run measures exactly the quantity the 4x L4 port would ship.

**Hardware.**
- 1x RTX PRO 6000 96 GB (sm_120). The exllamav3 1.6.5 wheels are built for 7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX
  [V verify-feasibility section 1, integration/raw/exl3_build.yml].
- Host RAM ≥ 96 GB, NVMe ≥ 250 GB, network ≥ 1 Gbps. About $1.53-1.63/h [V HANDOFF, previous PRO 6000 rentals].
- Alternates: 1x H100 80 GB or A100 80 GB. The 52.3 GB of weights plus an 8-bit cache fit [M].
- Not 4x L4: one GPU keeps TP out of the quality question and costs less.

**Software.**
- Image `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime` via gold_rental/kit/setup.sh [V HANDOFF].
- exllamav3 1.6.5 cu128: pick the wheel matching the image's python and torch, and print both.
- tabbyAPI at 564f8fb, installed with `--no-deps` where it pins 1.6.4.
- Weights: HF `turboderp/Qwen3.8-Flash-Next-exl3`, revision `3.05bpw_h5_ng5`, downloaded on the rental. Check every
  file size against the three-way compare file. Hide `preprocessor_config.json` and `video_preprocessor_config.json`
  from the model dir so the model loads text-only.
- Config: integration/tabby_config_template.yml, changed for one GPU:
  - `tensor_parallel: false`, `ngram_ram: true`, `cache_mode "8,8"` (the deployment value);
  - `cache_size` ≥ 1,310,720;
  - keep `disable_auth true`, `max_batch_size 24`, `loop_detect_window 0`, `min_p 0`, `sysmem_recurrent_cache 24576`.

**Client.** `g2c_tabby.py` is a copy of meas1/g2c.py with three changes:
- `"min_p": 0` in the body;
- if `usage.completion_tokens` is missing, count tokens with the tokenizer;
- log the HTTP status and finish_reason per request.

Protocol is unchanged: the 48 keys of exp_t_kaggle/out/kit/g2c_targets.json (equal to the baseline key set [V]), think
cap 61,440, answer cap 4,096, forced commit on length, C24, T 0.6 / top_p 0.95 / top_k 20, `reasoning_effort="xhigh"`.
The chat template and tokenizer are byte-identical to the 27B's [V miner_facts], so prompts and token counts are
comparable 1:1.

**Sequence (box clock).** Box deadline is 3:00 (≤ $4.9 at $1.63/h; aim ≤ $4.5). A guard on the vast_guard_tb.sh
pattern destroys the box at the deadline.

| Box time | Step | Stop rule |
|---|---|---|
| 0:00-0:30 | setup + HF download (85.1 GB at an assumed 100-250 MB/s = 6-15 min [U]) + file-size check | download or size mismatch: destroy, NO DATA |
| by 0:45 | **X1-0:** tabby /health with MTP off; 2 prompts return text containing `</think>`; no 401/400; startup log shows min_p 0 and loop detection off | fail: destroy, NO DATA (≤ $1.3); FN is closed for 11-01 |
| 0:45-1:05 | **probe-off:** g2c_tabby on the first 24 keys, MTP off, 15 min; record gen tok/s over minutes 5-15; discard the traces | none |
| 1:05-1:12 | restart with `draft_mode: mtp`, `draft_num_tokens: 2` | not healthy in 7 min: KILL (MTP does not load) |
| 1:12 → | **quality run:** all 48 keys from scratch, MTP on, C24; record gen tok/s over minutes 5-15 into probe.json | at minute 15, if MTP on/off < 1.15: **KILL, destroy** (~$2) |
| 2:30 | stop admitting; run v7's own streaming client (qwen_phase Runner.stream) on 2 prompts against live tabby, as a client smoke | informational |
| 3:00 | hard stop; fetch to gold2/x1_out/; destroy the box | unfinished outputs are scored wrong at 1.2x their baseline DET |

**Gates, fixed now in `gold2/planner/x1_gate.py`.** Run `python -X utf8 x1_gate.py --traces x1_out/g2c_traces_fn.jsonl --probe x1_out/probe.json`.

| Verdict | Rule | What follows |
|---|---|---|
| NO DATA | fewer than 40/48 finished, or the server never served | same as KILL for 11-01 |
| **KILL** | H ≤ 18/48, or DET > 1.20x the baseline, or rho < 1.00, or errors > 2, or unparsed > 3, or MTP on/off < 1.15, or any worker death or HTTP 503 | FN closed for this competition. WP-4..6 never start; Saturday runs the runbook only |
| GREY | none of the KILL rules, but not CONTINUE (for example 19-22/48) | record the finding (useful for the Paper Track, 11-09); spend nothing more; no slot |
| **CONTINUE** | H ≥ 23/48 and rho ≥ 1.40 and the 80% bootstrap lower bound ≥ 1.00, and the probe passes | Eesh decides WP-4..6 (section 3) |

- **Power of the gate** [V verify-data/v4_decisive_gate_output.txt]:
  - if FN is truly no better (deep 1.0): P(H ≤ 18) = 0.91 and P(H ≥ 23) = 0.003;
  - if FN is truly 1.5x better: P(H ≥ 23) = 0.51.
- **Why 23 and 1.40:** +5 points needs deep ≥ 1.49 at 1.04x speed, or deep ≥ 1.30 at 1.30x speed (1.10x tokens),
  without the haircut [V verify-data/v4]. Anything below that cannot pay for a slot plus the lost TB.
- **Prior on the outcome** [M plan_math (1)]: P(CONTINUE) is 0.014-0.032 if FN thinks 1.25-1.6x longer, as
  Artificial Analysis shows (72k vs 48k reasoning tokens [V miner_facts]), and 0.11-0.17 only if it thinks no longer
  than the 27B on ARC.
- **EV of X1** = P(CONTINUE) x P(ship | CONTINUE) 0.075 x gain 2.5-5 = **+0.003 to +0.064 points** [M plan_math (2)].
  X1 is bought for the answer, not for points.

**X2 (only on CONTINUE, optional, Thu-Fri): 4x L4 throughput.**
- Rental 4x L4 (availability [U]). TP4 native + MTP 2 at C24, in the EXP-F v2 shape: 32K pad, 16K decode, 25 min steady.
- Plus an issue-#474 stress test: 4 concurrent 64.5K contexts, 3 times.
- Gate: ≥ 585 tok/s on the rental (= 508 Kaggle-equivalent, 1.3x of 391, at the rental's ~1.15x speed); MTP
  acceptance ≥ 2.0 if reported; 0 worker deaths or 503s; ready ≤ 15 min from local disk.
- About 1.5 h, $4-5, which needs a top-up.
- Without X2, the Saturday commit test K3 below is the first speed reading, and it uses the same gate.

### 2.2 Saturday 10-31 Kaggle sequence (reset hour [U], assumed 00:00 UTC)

The HANDOFF runbook is unchanged. FN rows exist only if X1 = CONTINUE and WP-4 is READY. If Kaggle allows only 2
concurrent GPU sessions [U], K3/K4 start when K1 or K2 frees a session.

| UTC | Kernel / action | Quota h | Gate | Decision |
|---|---|---|---|---|
| 00:00 | **K1** rows8 bench: `cd forge/nvarc-stage/kaggle_bench && kaggle kernels push -p .` | 2.1-2.8 | G-R (`rows8_readout.py`) | build/push v7.4 if pass |
| 00:00 | **K2** v7.3 commit: push the PREBUILT v73_build/ via `hybrid_nb_b` (WP-1) | ~3 | G-C: `v8_tests/v8_commit_readout.py <out> --mode off --expect-route-order r1` + the TB check (G-TB1 gotcha: a WARNING Traceback alone only WARNs) | ask Eesh, then **S1 = v7.3** (~01:30-02:30) |
| ~01:30-02:30 | **K4** v7.4 commit (prebuilt v74_build/ = v7.3 + ROWS8=1), only if G-R passes | ~3 | G-C as above | S2 candidate |
| ~01:30-03:00 | **K3** v7x = v7.3 client + ENGINE=exl3 (FN), only if X1 CONTINUE + WP-4 READY + Eesh OK; run with `--abort-at 0` and the real caps | 3.2 (one retry: +3.2) | **G-CX** (below) | S2 candidate |
| S1 lands ~Sat 16:00 to Sun 01:00 | G-H health check of S1 (the FORGE health rules) | 0 | | if S1 is unhealthy, S2 = the v7.3 fallback |
| Sun 11-01, the first slot after S1 lands | **S2:** FN v7x if G-CX passes and Eesh OKs (licence too); otherwise v7.4 if G-R and G-C pass; otherwise a second draw of v7.3 | 0 | | ask Eesh |
| Mon 11-02 | S3 (scores after the deadline [V forum2 1.5]): another draw of the leader. **Picks:** 2 healthy draws chosen by offline EV, never by public score [V FORGE_PLAN section 5] | 0 | | Eesh |

- **Quota:** K1 + K2 + K4 = 8.1-8.8 h; with K3 and one retry, 14.5-15.2 h of 30 [M; verify-feasibility section 3].
  Quota is not binding; wall clock, 1 submission/day and one pending at a time are. This assumes scored submission
  runs do not bill the weekly quota [U].
- **G-CX (FN commit), all of:**
  - tabby healthy ≤ 30 min after the GPU handover, and the v7 fallback did not fire;
  - startup log confirms `loop_detect_window 0`, `min_p 0`, `max_batch_size 24`, and the MTP draft loaded;
  - steady gen ≥ 508 tok/s (1.3x of 391) over ≥ 20 min with ≥ 20 running;
  - 0 TP worker deaths, 0 HTTP 503, 0 qwen_phase exceptions;
  - NVARC `submission.json` intact and the merge counts consistent with v7.
  - Below 508, FN cannot beat v7.4 by X1's own numbers, so S2 goes to v7.4 or v7.3.
- **If the reset is later than Sat 00:00:** the FN rows are dropped automatically (no calendar room). S1 = v7.3 is
  pushed at the reset whenever it comes.

---

## 3. Work to start now (Tue night to Fri)

| WP | Owner | When | Files | Deliverable | Needs Eesh? |
|---|---|---|---|---|---|
| **WP-1** prebuild v7.3 and v7.4 (highest value, zero risk) | CPU agent | now | `work_2026-10-07/hybrid/build_hybrid.py` → `v73_build/` (`T_SWITCH_MIN=420 MAX_BATCHED=0 ROUTE_ORDER=r1 INLINE_COMMIT=1`) and `v74_build/` (+`ROWS8=1`); `v8_tests/run_all_v8.py`, `test_v73_*.py` | both notebooks built, tests ALL PASS, sha256 logged in HANDOFF; first confirm the TB-integration review (wf_4fa411f0-f20) is READY, and if not, build v7.3 without INLINE_COMMIT and say so. v73_build/ does not exist yet [V ls] | no (no push) |
| **WP-2** X1 kit | CPU agent | Wed 10-28, ~3 h | new `gold2/x1_kit/`: `setup_fn.sh`, `tabby_x1.yml`, `g2c_tabby.py`, `run_x1.sh` (section 2.1 timers), a non-streaming mock-tabby test of `g2c_tabby.py`, MANIFEST.sha256; gate = `gold2/planner/x1_gate.py` (done) | kit READY + mock test PASS | no |
| **WP-3** X1 run | main session + rental | Wed, after the OK and WP-2 | gold_rental/vast_guard_tb.sh pattern (3:00 deadline); results to `gold2/x1_out/` | verdict line from x1_gate.py; box destroyed; HANDOFF updated | **yes: spend ≤ $4.5 of the $6.16 credit** |
| WP-4 EXL3 integration | CPU agent | Wed night to Fri, **only on CONTINUE** | integration section 1 items 2-6: `build_hybrid.py ENGINE=exl3`, `qwen_phase.py --engine tabby` (30-40 min startup deadline, then v7 vLLM fallback; a missing `/kaggle/input/qw-mirror-d` must also fall back), config traps, tabby mode in `v8_commit_readout.py`, mock SSE + fallback tests (`gold2/integration/scripts/test_tabby_sse_compat.py` already PASSES) | v7x build + tests READY by Fri 18:00 UTC | yes (it leads to a submission) |
| WP-5 runtime builder | CPU-only Kaggle kernel (internet on) | Thu, **only on CONTINUE** | CPython 3.12 tarball + torch 2.9.0 cu128 + exllamav3 1.6.5 cp312 + tabby 564f8fb deps → our own dataset (~5 GB, fits the 20 GB /kaggle/working [V verify-feasibility section 1]) | runtime dataset + install log | **yes (push of an internet-on kernel)** |
| WP-6 X2 | rental 4x L4 | Thu-Fri, **only on CONTINUE**, optional | section 2.1 X2 | speed verdict | **yes: top-up ~$5** |
| WP-7 Saturday execution | main session | Sat reset | section 2.2 | S1 (and later S2) | yes, per submission |
| WP-8 HANDOFF | main session | after each step | `HANDOFF.md` top | current state + this plan's verdicts | no |

**What Eesh must approve:**
1. **X1:** spend ≤ $4.5 of the existing $6.16 Vast credit (no top-up). Default if there is no answer by Wed 12:00 UTC:
   skip X1 and close the gold track. Book 0 points for X1 either way.
2. **Only if X1 = CONTINUE:**
   - the WP-5 builder kernel push;
   - the Qwen Community License 1.0 for an FN submission (not OSI; medals unaffected; prize eligibility unanswered,
     thread 752709 [V forum2 7.2]);
   - relying on a competitor's public dataset `kibuna/qw-mirror-d` for the 85 GB of weights. We cannot re-host it from a
     kernel (20 GB output cap), and the laptop must not download it. Exposure is about 1 day per run;
   - an optional ~$5 top-up for X2;
   - giving S2 to FN.
3. **Every submission** (standing rule). S1 = v7.3 as soon as G-C passes.

---

## 4. Dead, with one line of evidence each

- **FN W4A16 on Merlin 2.5.2 or stock vLLM 0.32:** about 6 sequences at 81,920 against v7's 24 (516,798-token pool at
  8 sequences [V MINER_ASSETS, codjjj's claim]); 0.87-1.18x at C8-C14 [M miner-engine].
- **Merlin 3.0.0 on Kaggle:** its prebuilt `_C_stable_libtorch.abi3.so` needs GLIBC_2.38; Kaggle has 2.35 [V integration section 0].
- **FN GGUF on llama.cpp:** only layer split works, so one GPU computes at a time; 0.31-0.47x [V/M miner-engine P2].
- **FN on our vLLM 0.27.1:** there is no Qwen4Exp class, and 0.27.1 predates the model [V forum2 7.5].
- **Faster 27B engine as a lever (Merlin, SGLang, llama.cpp, stock 0.31/0.32):** best case 0.93-1.15x, and it loses TB
  (+0.43). Hack2Publish ran SGLang + INT4 + DFlash2 and stayed flat at 34.58 for 9 scored subs [V lb-evidence].
- **DFlash2/DSpark drafters on L4:** 0.85-0.93x of MTP-2 on our measurement [V miner-engine].
- **2x TP2 instead of TP4:** 0.88-1.05x [M forge/engine-layout/el1_output.txt].
- **Pure 12 h agent harness (the gold-band recipe):** it needs efficiency about 2.9x and we measured 1.11 and 0.96;
  P(≥60) < 1% [M lb-evidence S4; V HANDOFF EXP-2/2b].
- **FN + Mode A by 11-01:** two unmeasured changes in 2 slots; 0 (-3..+4) [M lb-evidence S5].
- **Dropping NVARC on any engine we can run:** pure modes score -11 to -13 [M wildcard w1; #17's pure 27B is 22.5-23.3 V].
- **DeepSeek-V4-Flash, GLM-5.3-Flash, dots3:** no sm_89 path, or too big for 4x L4 [V wildcard hf/, gh/].
- **More attempts, voting, a free attempt_2, routing all outputs to Qwen:** Qwen tokens are the bottleneck; splitting
  1x61K into 2x30K or 4x15K is flat or worse (0.312 / 0.314 / 0.278) [V wildcard w3; work_2026-10-23/research2/top_band_forum/analysis/recipes_and_quant.json].
- **ThinkingCap 27B:** 14/48 at rho 0.98 [V HANDOFF EXP-T].
- **Mode R/A code harness on the 27B:** rho 1.11, then 0.96 [V HANDOFF EXP-2, EXP-2b].
- **Qwen as a verifier over NVARC's candidates:** realistic +0.5..+1.5 at P(ship) 0.15-0.25; no build time left [M wildcard #2].

**Realistic best and how to maximise it:**
1. Get v7.3 committed and submitted in the first hours after the reset (WP-1 makes this a single push).
2. Give S2 to v7.4 if rows8 passes.
3. Choose the 2 picks by offline EV from healthy draws.

That gives about 35.3-35.8 per draw, a best public score of about 36 (top-100 is roughly a coin flip on public), and a
safe silver. Gold is not reachable this competition.

---

## 5. Completeness critic (appended 2026-10-27 ~23:20 UTC)

This is the critic step of wf_d8a56aa5-043.

Read:
- this plan;
- all miner and skeptic folders under gold2/;
- forum2/FORUM_UPDATE_2026-10-27b.md (all) and the raw topic JSON in forum2/raw/arc2/;
- HANDOFF.md, the top and lines 100-160;
- forge/FORGE_PLAN.md sections 0, 1 and 5-7;
- the headings of work_2026-10-24/gold/GOLD_TRACK_PLAN and its duck_harness/notes;
- the 27B and FN model cards and generation configs.

New files in gold2/critic/:
- `c1_pick_order.py` + `c1_pick_order_output.txt`: pick value and the submission calendar (Monte Carlo);
- `c2_line_drift.py` + `c2_line_drift_output.txt`: drift of the top-100 line.

Nothing was submitted, pushed, posted, rented or downloaded. No observed content tried to instruct me.

### 5.0 Verdict

- **Agree with 0.1-0.2:** there is no gold path, and no engine or model swap reaches top-100 scale. Nothing I read
  overturns it.
  - The LB quotes point at harness plus serving fixes, not at FN [V work_2026-10-23/research2/top_band_forum/analysis/hints_quoted.json; forum2/raw/arc2/748082.json].
  - Sakayori (68.06) runs llama.cpp + 27B Q4_K_M: "I just run as many attempts as I can until 12h budget".
  - mikelou1 (69.72) reports a "tiny kernel issue" that cost 40% against a 60% CV.
- **Two parts are weaker than they look:**
  - (a) The Saturday order leaves points on the table at no cost (5.1). S1 is v7.3 by default, and v7.4 only reaches
    Sunday.
  - (b) X1 is the wrong experiment.
    - It probably cannot be paid from the current credit (5.2.2).
    - As specified it is not decisive: it runs FN at T 0.6, but FN's own card says T 1.0 (5.2.1).
    - The plan also misses the one cheap untested lever inside v7's own design, the sampling temperature (5.2.1).

### 5.1 The single change that most raises the expected final: S1 = the strongest config that passes its own gate

- **Plan:** S1 = v7.3 at ~01:30-02:30 Sat. v7.4 (v7.3 + ROWS8) is built after G-R and only becomes S2 on Sunday.
- **Change:**
  - If G-R passes and v7.4's own G-C passes, S1 = v7.4.
    - S2 = a second v7.4 draw (v7.3 if G-H flags S1).
    - S3 = another draw of the leader.
  - If G-R or v7.4's G-C fails, S1 = v7.3, exactly as planned.
- **Mechanics:**
  - At the reset, push K1 (rows8 bench) and K4 (v7.4 commit). Also push K2 (v7.3 commit) if three GPU sessions can run
    at once [U].
  - K4's G-C also exercises TB and r1 on the real Kaggle engine.
  - With only two sessions, K2 goes when K1 frees (~R+1.2 h). It is needed only if G-R fails.
  - Quota cost is +0 to +3 h, so 8.8-11.8 of 30.
  - Push K4 under its own kernel slug, so that two versions of hybrid-v4b never run at once [U whether Kaggle
    tolerates that].
- **Why it costs nothing in calendar terms [M c1]:**
  - The pending limit is a Kaggle staff rule: "If your team's previous submission is still scoring, you wil[l]..."
    [V forum2/raw/arc2/747515.json, herbison, 10-08].
  - With the UTC 1/day grid on top, S2 cannot go before Sun 00:00 anyway.
  - Moving S1 from ~02:00 to ~04:00, or even 09:00, leaves P(S2 lands by Mon 17:00 UTC) at 1.00.
  - It costs S3 ≤ 0.02 when S1 moves to 04:00 (at T ≤ 25 h), and 0.09-0.16 when it moves to 09:00.
- **Value [M c1]:**
  - When G-R passes (P 0.6), the picks {v7.4, v7.4} beat {v7.3, v7.4} by +0.19 (sd 0.80) to +0.21 (sd 1.65) in E[max].
  - The plan only recovers this when S3 lands and is checked before the picks are set. That has P 0.26 by Mon 17:00
    UTC and 0.80 by 23:00 UTC.
  - Net gain: **+0.02 to +0.09**.
  - In a late-reset world, where only S1 surely counts, the gain is **+0.17 to +0.20**.
  - Central: about **+0.08**.
  - For comparison, X1 is worth +0.003 to +0.064 at ~$4.5 (plan (2)).
- **Downside: none found.**
  - The pending limit means S2 is only submitted after S1 lands, so a v7.4 failure on the scorer shows in G-H first.
  - S2 then becomes v7.3, so the hedge survives.

### 5.2 Missing or under-examined, ranked by points at stake

**5.2.1 Missing lever family: the sampling temperature (it also invalidates X1 as written).**
- **What we run [V]:**
  - work_2026-10-07/hybrid/qwen_phase.py line 554 hard-codes `"temperature": 0.6` (top_p 0.95, top_k 20) for every
    Qwen request.
  - The harness port calls 0.6 the "Qwen3.8 thinking defaults" (work_2026-10-24/gold/duck_harness/port/arc_code_harness.py
    line 87).
- **That is not Qwen3.8's default [V]:**
  - Both model cards give thinking mode as `temperature=1.0, top_p=0.95, top_k=20` (forum2/web/readme_Qwen_Qwen3.8-27B.md
    line 252; readme_Qwen_Qwen3.8-Flash-Next.md line 342).
  - Both shipped generation configs set temperature 1.0 (work_2026-10-23/qwen38_tokenizer/generation_config.json;
    gold2/miner_facts/web/fn_generation_config.json).
  - Tufa's Duck coding harness runs at T 1.0 (work_2026-10-24/gold/duck_harness/notes/sources.json line 24).
  - 0.6 matches the older Qwen3 guidance [U].
- **Never tested [V grep]:** no run in HANDOFF.md or in work_2026-10-2x/*.md varied T. G2c, MEAS-1, EXP-T, EXP-2/2b
  and G-TB1 all ran at 0.6.
- **Why it may matter [M/U]:**
  - 31/48 G2c outputs hit the 61,440 cap [V HANDOFF EXP-T].
  - Sampling below the trained temperature can lengthen loops in a thinking model.
  - The direction is unknown: T 1.0 could also add grid-copy errors.
- **The cheapest decisive test, X1-T (it replaces X1):**
  - Model and engine: the 27B FP8 on vLLM 0.27.1, with the existing gold_rental/kit and meas1/g2c.py.
  - Protocol: the 48 G2c keys, every setting as in the 15/48 baseline except temperature 1.0, scored with
    exp_t_score.py.
  - Gate, pre-registered with EXP-T's rule: GO if H ≥ 14/48 and rho ≥ 1.25, plus lb80 ≥ 1.00.
  - Cost: ~60-75 min of decode plus ~15 min of setup on one PRO 6000, about $2.0-2.6 [M from the MEAS-1 timeline in
    HANDOFF].
  - Best run as an extra arm on the rehearsal box (wf_d9130a9d-353) before it is destroyed. That saves a second setup,
    and the box's R3 run (v7 reference at T 0.6) gives a same-host baseline.
- **What follows:**
  - On GO: the change is one field (a `QWEN_TEMP` build flag) inside v7's design, with no new engine. It rides on the
    Saturday builds, and G-C validates it.
  - On NO-GO: nothing changes.
  - **EV [M; U inputs]:** P(GO) 0.1-0.2 x ~+0.7 x P(ship) 0.85 = **+0.06 to +0.12**. The ~+0.7 is rho 1.25, about +25%
    effective Qwen tokens at C2.
  - That is about twice X1's EV at about half X1's price.
- **The validity hole in X1:** X1 runs FN at T 0.6, which is off FN's own card, so a KILL would not close FN. A fair FN
  test needs both models at T 1.0, i.e. two arms.

**5.2.2 Blocker: the Vast credit is already being spent.**
- **Balance:** the credit was $6.2 at 19:05 UTC [V gold_rental/vast_guard_tb.log].
- **A rehearsal is already running:** after that, wf_d9130a9d-353 started a guarded PRO 6000 for three runs [V HANDOFF
  line 12]:
  - R1 v7.3;
  - R2 engine kill;
  - R3 v7 reference.
- **Arithmetic [M; the rehearsal's length is U]:**
  - At $1.53-1.63/h for 2-3 h, the rehearsal spends $3-5, which leaves ~$1-3.
  - X1's 3:00 box ($4.9 cap) then needs a top-up. That contradicts approval 1 in section 3 ("no top-up").
- **Priority:** the rehearsal is worth more than X1.
  - It de-risks S1's +0.53.
  - It also covers the open risk that streamed token_ids are missing on the real 0.27.1 engine (HANDOFF line 11).
- **Rule:**
  - Start no new rental until the rehearsal box is destroyed and the balance has been read.
  - Then run X1-T if ≥ $2.6 remains. Otherwise ask Eesh about a ~$3 top-up (his call).
  - Drop X1 for 11-02 in every branch. It can still run after the deadline, for the Paper Track (11-09).

**5.2.3 Timing: the reset minute barely matters; liveness and the pick time do [M c1].**
- **Calendar:**
  - Assumptions: a Sat 00:00 reset and a turnaround T of 14-25 h.
  - S1 and S2 then land before Mon 17:00 UTC with P ≈ 1.00.
  - S3 lands by Mon 17:00 / 23:00 UTC with P 0.26 / 0.80.
  - If T stretches to 30 h, those S3 numbers fall to 0.11 / 0.42.
- **A mislabel:** section 2.2's "S3 scores after the deadline [V forum2 1.5]" is wrong on both counts.
  - forum2 1.5 is an [M] remark, not a primary source.
  - S3 usually lands before 23:59.
- **The binding constraint is the pick time on Eesh's clock:**
  - 11-02 23:59 UTC is 05:29 IST on 11-03.
  - Picks set at his Monday bedtime (~17:00-18:00 UTC) see S3 only about 1 time in 4.
  - Kaggle auto-selects by public score when no pick is made [U: Kaggle convention, not in the repo's rules snapshot].
    That would break the "never by public score" rule.
  - So set provisional picks as soon as two healthy best-config draws exist (Sun or Mon).
  - Swap in S3 only if it lands healthy before Eesh's cutoff.
- **The real timing risk is liveness:**
  - S2 goes when S1 lands, likely Sat 16:00 to Sun 02:00 UTC (21:30 to 07:30 IST).
  - S3 goes at Mon 00:00-01:00 UTC (05:30-06:30 IST).
  - Both fall in Eesh's night.
  - Guards, pollers and workflows die with the session, and persistent scheduled tasks were denied [V HANDOFF 18:20
    note].
- **On Friday, ask Eesh for conditional OKs:**
  - S1 = v7.4 if G-R and G-C pass, else v7.3, else the noTB build of 5.2.4.
  - S2 = a second draw of S1's config if G-H passes, else v7.3.
  - S3 = another draw of the leader.
  - Also ask him to keep the session alive, or to run `submit_poller.sh` from a scheduled task he creates himself.
- **A late reset changes the weights:**
  - At Sat 12:00, P(S3 by the pick time) drops to ≤ 0.35.
  - On Sunday, P(S2 by the pick time) is 0.1-0.8 and S3 is gone. One web source did say Sunday [V HANDOFF 14:27 note].
  - In either case S1's config is nearly the whole game (5.1).
- **Ask Eesh before Friday night for the exact countdown in the Kaggle quota display.** The S1 minute itself is not
  worth rushing.

**5.2.4 G-C has no branch for a run with TB off.**
- **What the readout does [V v8_tests/v8_commit_readout.py lines 27-36 and 111-176]:**
  - With `--inline-commit`, the TB lines TB0-TB5 are mandatory.
  - Any of these makes G-C FAIL: PROBE_TB FAIL, a TB-off line mid-run, or re-tokenized ids.
- **When it bites:** if streamed token_ids turn out to be missing on Kaggle, these are exactly the lines that appear.
  qwen_phase then falls back to v7's two-stage loop, so the run itself is healthy.
- **Pre-register the branch now:**
  - If G-C passes everything except TB0-TB5, S1 = the TB-off prebuild of the same config, after its own commit.
  - The noTB builds are v7.4-noTB = v7 + r1 + ROWS8, and v7.3-noTB = v7 + r1.
  - The extra commit costs ~1.5 h of wall time, which is ≤ 0.01 on S3 per c1.
  - Book them without TB: r1 +0.1 and rows8 +0.45, so v7.4-noTB ≈ +0.55 and v7.3-noTB ≈ +0.1.
- **WP-1 should build four notebooks, not two:**
  - v7.3, v7.4, v7.3-noTB and v7.4-noTB, with each sha256 logged in HANDOFF;
  - plus a check that the qwen_phase and holder sha the rehearsal ran equal the ones inside v73_build/ and v74_build/.

**5.2.5 The FORGE WP-D probe was dropped without a word.**
- **What it is [V FORGE_PLAN section 6]:**
  - One probe kernel for spec-verify-attn-3d (G-S) and nccl-p2p.
  - About 1.2 quota h, no slot.
  - It never ran, because the quota ran out.
- **Why it deserves a line:**
  - Quota is not binding (8.8-11.8 of 30).
  - It is the only engine-speed test left on our own stack, at 15-40 min.
  - It matches the one engine hint from a top team that sounds like it pays. Darren (#3) speaks of "fixes some issue
    that is present in the library code itself" [V forum2/raw/arc2/748419.json].
- **Limits:**
  - Its EV for 11-02 is small (+0.05 and +0.04 in FORGE).
  - A pass can reach S3 at best.
- **Rule:** run it only in a GPU session that K1, K2 and K4 do not need, and never let it delay S1 or S2.

**5.2.6 Even on CONTINUE, X1 and X2 cannot certify the Kaggle FN port.**
- **The n-gram path:**
  - Under TP, every rank preads the 32.6 GB n-gram table from disk, and `ngram_ram` is ignored
    [V gold2/integration/raw/exllamav3_modules_ngram_embedding.py l.192-232, via feas_exl3_fn_output.txt].
  - On Kaggle that disk is /kaggle/input, a FUSE/network mount (an okiek member, 751344 [V hints_quoted.json]).
  - X1 (one GPU, table in RAM) and X2 (local NVMe) both measure the fast path instead.
- **MTP under TP:** Qwen4ExpMTPModel has `supports_tp False` [V], so single-GPU MTP numbers say nothing about TP4.
- **Consequences:**
  - Only K3 on Kaggle measures the real port, so P(ship | CONTINUE) is below the plan's 0.075.
  - A possible mitigation is to copy the table to /dev/shm (86 GB) before tabby starts [M, untested].
  - This is one more reason to drop X1.

**5.2.7 The top-100 odds are computed against a moving line [V lb snapshots, M c2].**
- **The line keeps rising:**
  - Rank 100 went 34.86 (10-24 05:57) → 36.11 (10-26 18:59) → 36.25 (10-27 20:06).
  - At 0.13-0.39 per day, it reaches about 37.1-38.6 by 11-02.
- **Effect on the plan's odds:** against a 37.5 line, "P(best public > line)" for two v7.4 draws is 0.03 (sd 0.8) to
  0.27 (sd 1.65), not 0.47-0.62.
- **Medals:** top-100 is not a medal, and silver (rank 169, 32.78) is 2.1 below us and stays safe.
- **Rule:** do not let the top-100 line pull S2 or S3 toward variance-seeking choices.

**5.2.8 Third-party sources can vanish (a zero-cost guard).**
- **It has happened:** `nischaydnk/qwen38-27b-dflash2-fp8` was public on 10-24 and returns 403 on 10-27
  [V MINER_ASSETS Q8].
- **Our exposure:** our notebooks attach three third-party sources [V kaggle_bench/kernel-metadata.json]:
  - `mikedan7/qwen3-8-27b-fp8-official`;
  - `sorokin/qwen3_4b_grids15_sft139`;
  - `sorokin/pip-install-unsloth-flash-patch`.
- **Guard:** run `kaggle models instances get` or `kaggle kernels status` on each source on Friday and right before
  every push.
- **The exposure ends when each draw lands:**
  - The scoring run covers all ~240 tasks (public + private) at once [V GOLD_TRACK_PLAN section 3 heading; U
    participant posts 699858 and 740422].
  - So a source that vanishes later cannot change a score that has already landed.

### 5.3 Plan claims that rest on [U] evidence

| Plan claim | Used for | Status after this check |
|---|---|---|
| Reset at Sat 00:00 UTC | all of 2.2 | still [U]. Small effect if it is any time on Saturday (c1), large if it is Sunday. Ask Eesh for the countdown |
| 2 concurrent GPU sessions | K3/K4 timing | still [U]. 5.1 works either way |
| Scored runs do not bill the quota | "quota is not binding" | upgrade to [V text + M]. CPMP (a participant, not a host) in 694745 msg 3449170: "gpu use when submitting is not subject to user quota". Also, 57592836 ran ~12 h of 4x L4 inside this week, which would have billed 24 of the 30 h; yet the EXP-T/F/P commits ran on 10-27 until 14:27 [M from HANDOFF] |
| One pending submission at a time (cited to HANDOFF_GOLD) | S2/S3 calendar | upgrade to [V]: a Kaggle staff post, 747515 |
| "S3 scores after the deadline [V forum2 1.5]" | picks | mislabelled. [M c1]: at T ≤ 25 h it lands before 23:00 UTC with P ≈ 0.8, but before Eesh's ~17:00 cutoff only with P ≈ 0.26 |
| "Token counts and solves do not depend on the GPU [V EXPT_PREREG]" | X1's single-GPU proxy | the file asserts it (line 24) but does not measure it, so it is [U]. Indirect support: v7's 34.72 matched the rental-calibrated 34.34 [V FORGE C1], so there is no large Kaggle-only loss |
| X1 at T 0.6 is a fair FN test | X1 validity | contradicted: FN's card and generation_config say T 1.0 [V] |
| $6.16 is available for X1 | approval 1 | stale: the rehearsal is spending it [V HANDOFF l.12, guard log] |
| HF at 100-250 MB/s on the rental | X1 timing | [U]; moot if X1 is dropped |
| P(G-R) 0.6; TB +0.43; r1 +0.1 | S1/S2 values | [M] sims, unchanged. G-R and G-C decide |
| Recipe classes B vs C; "kibuna ran EXL3" | "harness, not model" | the attribution is [U], but the conclusion also follows from the [V] quotes in 5.0 |
| FN q prior LN(1.18, 0.21); AA's ~1.5x tokens carry over to ARC | P(CONTINUE) | [U]; moot if X1 is dropped |
| Kaggle auto-picks by public score | picks | [U]. Set the picks explicitly either way |

### 5.4 Revised sequence (diff against 2.2 and 3)

1. **Now to Friday:**
   - WP-1 builds the four notebooks of 5.2.4 and logs their sha256.
   - Run the source-existence check (5.2.8).
   - Cancel X1 and WP-2..6 for 11-02.
   - Once the rehearsal box is destroyed and the balance has been read: run X1-T (5.2.1) if ≥ $2.6 remains; otherwise
     ask Eesh about a top-up.
   - Ask Eesh on Friday for:
     - the quota countdown;
     - the conditional OKs for S1, S2 and S3 (5.2.3);
     - the provisional-pick rule;
     - a live session, or a poller task he creates himself.
2. **At the reset:**
   - Push K1 + K4, plus K2 if a third session runs. K2 is needed only if G-R or K4's G-C fails.
   - S1 = v7.4 if G-R and G-C(v7.4) pass, else v7.3, else the matching noTB build.
   - Run the WP-D probe only in a session nobody else needs.
3. **S2 and S3:**
   - S2: when S1 lands and G-H passes, a second draw of S1's config (v7.3 if S1 is unhealthy).
   - S3: at Mon 00:00 UTC (or when S2 lands, if that is later), another draw of the leader.
4. **Picks:**
   - Set them provisionally once two healthy best-config draws exist.
   - Finalise them by Eesh's Monday bedtime.
   - Swap in S3 only if it has landed and is healthy.
5. **Expected effect against this plan [M]:**
   - about +0.08 central from 5.1;
   - +0.06 to +0.12 from X1-T if it runs (X1 offered +0.003 to +0.064);
   - a little downside protection from 5.2.3, 5.2.4 and 5.2.8.
   - The final stays a safe silver near 35.5-35.7. Gold stays out of reach.
