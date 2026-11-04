# ARC-AGI-2: feasibility plan for an NVARC + Qwen3.8-27B hybrid (written 2026-10-07)

Legend: **[U]** marks anything not yet measured or confirmed: my estimates, design assumptions, or third-party claims we have not reproduced. Numbers without [U] were checked against a primary source during the research pass.

---

## 1. Verdict

1. **The hybrid is feasible but not certain.** The design is sequential: NVARC runs first, then Qwen3.8-27B-FP8 works on the outputs NVARC is unsure about. It can be built and checked on a rented 4x L4 by about Oct 15 and be on the LB by Oct 18, which leaves about 12 daily slots. I put the chance of a clean-running hybrid on Kaggle before Oct 25 at 60-70% [U].
2. **If it works, expect public LB around 33-34**, with an 80% band of 30-37 [U]. Counting the case where it fails and you keep v3, the weighted median is about 32 (band 29-36). In today's tracker snapshot, 33 ranks about #49, 35 about #19 and 38 about #14. Those ranks will slide as more teams adopt Qwen before Nov 2.
3. **Staying on NVARC v3 gives a median of about 29.5** (band 27.5-31.5; stock NVARC single-draw mean is 28.98 with sd 1.65). Top-8 needs at least 48.33 today and that bar is rising. Neither route reaches it with better than about 3% odds [U], and no plan here guarantees a win.

**Why the earlier 36-44 estimate is cut to about 32-35:**
- A single Qwen attempt capped near 44K tokens most likely solves only about 0.15-0.21 of NVARC-failed outputs [U], not the assumed 0.25-0.28.
- The hidden set is probably about 330-345 outputs, not 259. The 259 figure counts the visible placeholder file, which is 240 training tasks.
- The only measured throughput (about 255 tok/s) came from roughly 27K-token samples. At 64K-token contexts the same stack gives about 160-200 tok/s.

**The real reason to try anyway:** the two models fail on different tasks. On public eval, Qwen xhigh solved 40/120 tasks, and only 10 of those overlap with what our NVARC eval2 run solved.

---

## 2. Fastest route

**Start from our own v3 notebook, not from a public Qwen notebook.**
- v3 holds the floor and is pinned to image 31090 (Python 3.11.13). NVARC's unsloth/flash_attn stack is built for cp311 and torch 2.8.
- No public notebook scores above 33.89, and the best Qwen3.8-led one scores 10.14. There is no proven hybrid to fork.

**What to reuse:**

| Piece | Source | How to use it |
|---|---|---|
| Qwen weights | `mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1` | Byte mirror of HF `Qwen/Qwen3.8-27B-FP8` rev `017b9c7`, MTP head included. File sizes and manifest hashes match HF. Run sha256 on the mounted files once in a Kaggle commit. Backup: `justnoone2026/qwen3-8-27b-fp8/PyTorch/default/2`. |
| Engine pins | `mirzamilanfarabi/arc3-vllm-h100-wheelhouse-v3` requirements.lock: vllm 0.19.0, torch 2.10.0, transformers 4.57.6, flashinfer 0.6.6, triton 3.6.0 | This is the only stack with a Kaggle 4x L4 Qwen3.8 record (russcore). Its wheels are cp312 and none of the 174 is cp311. Rebuild the same pins for cp311 in a CPU + internet Kaggle notebook on image 31090, following the `phamtruongdat/qwen-runtime-preparation` pattern (`pip download --only-binary=:all:` plus a sha256 manifest), and attach that notebook's output. The vllm wheel itself is abi3; whether every other pin has a cp311 wheel is [U]. |
| Isolation | Lessons from dominic789654, phamtruongdat and delongyang | Install into a venv under `/tmp`, never `/kaggle/working` (7 GB of wheels there made a finished run ERROR). Copy triton's `ptxas` to an executable dir, because `/kaggle/input` is noexec. Set `VLLM_USE_FLASHINFER_SAMPLER=0`. Put `/usr/local/nvidia/lib64` (real driver 580.178.04) first on the library path and LD_PRELOAD its libcuda. Run the server as a subprocess in its own process group, with spawn. |
| Server flags | delongyang (L4) plus russcore | TP 4, max-model-len 65536, `--kv-cache-dtype fp8`, `--attention-backend TRITON_ATTN`, max-num-seqs 24, `--reasoning-parser qwen3`, `--language-model-only`. Add MTP (`{"method":"mtp","num_speculative_tokens":1 or 2}`) only if it passes G1. Prefix caching stays off unless G1 shows a gain [U]. |
| Client logic | `russcore/arcagi2-qwen38-freeform-direct` | Keep its prompt format, `parse_model_grid`, `recover_grid` (last 8000 characters, thinking off, 4096 tokens), forced final turn, wall-clock admission and floor writer. |

**Changes to the russcore client:**
- Delete the 240-task/259-output hard gate. On any other count it silently submits only the floor.
- Drop the medium pass 2. The template gives "medium" no instruction, and arcprize scores it at 13.2% against 42.4% for xhigh.
- Run one xhigh attempt per routed output, with `reasoning_effort` passed inside `chat_template_kwargs` (vLLM 0.19.0 rejects a top-level `xhigh`).
- Sampling: try the model card's thinking defaults (T 1.0, top_p 0.95, top_k 20) against russcore's 0.6 on a spike subset [U].

**Do not copy:**
- delongyang's medium effort, MTP 6, 131072 context, submission writer (wrong format) or `|` separators.
- `VLLM_FORCE_ATTN_BACKEND`. It comes from an unmerged PR and does nothing on 0.19.0. On 0.19 the MTP drafter already inherits `--attention-backend`; on 0.21+ you would set `attention_backend` inside `--speculative-config`.
- The `foysalemonshanto` repack (unverifiable), Flash-Next, Swift-Qwen3.8, the noillum123 uncensored build, and the ghazaros transformers+bitsandbytes path.

**Changes to v3:**
- Turn pass B off.
- Add an absolute T_switch with per-task admission. SIGKILL workers at T_switch+3 min, because `mp.spawn` defaults to `daemon=False` and exit would wait on them.
- Write the NVARC submission.json before the Qwen phase starts.
- Qwen may change attempt slots only under the rules in section 3.

**Fallbacks:**
- Python: if the cp311 rebuild fails, ship a portable Python 3.12 (python-build-standalone) as a private dataset alongside the existing cp312 wheelhouse [U]. Switching the whole notebook to a py3.12 image is rejected for v1, because NVARC's cp311 flash_attn would need rebuilding.
- Engine: sglang. NguyenThanhNhan finished 2 submissions with FP8 weights, fp8_e4m3 KV, flashinfer, EAGLE (3 steps / 4 draft tokens) and a forced commit at 49K. Public offline sglang wheel sets exist (e.g. `huikang/arc3-sglang-v0520`) but none is proven on L4. Try it only if vLLM fails G1, and budget 2 days.
- Later, not in v1: in the same final answer, ask for the grid plus a `transform()` function, then run it on the train pairs on CPU as a verifier. There is no multi-turn tool loop in v1. Whether asking for code helps or hurts accuracy is [U].

---

## 3. Budget split

**Assumptions:**
- Hidden outputs: 330-345. Each output is worth about 0.29-0.30 public points (100/Q).
- Thinking cap 48K with a forced commit gives a mean of about 42K output tokens per query. russcore measured 41.3K and 42.5K means under 41-49K caps.
- C = 24.
- Net yield per routed output (Qwen solve rate minus displacement of a correct NVARC attempt_2) is 0.12-0.17 [U].

**Plan A: first submission, conservative**

| Minutes | Phase |
|---|---|
| 0-6 | Setup. Build the venv in the background on CPU; warm the model into page cache [U: RAM size]. |
| 6-400 | NVARC pass A (v3 code), cheap-first. A task is admitted only if its predicted finish is at or before 400. |
| 400-418 | Kill workers, check `nvidia-smi` shows all 4 GPUs free, start vLLM, warm up. |
| 418-700 | Qwen on routed outputs (282 min). Stop admitting when predicted finish passes 680; force all in-flight sequences to commit at 685. |
| 700-705 | Abort, kill the process group, merge, write submission.json. An independent watchdog hard-kills at 708. |

**Plan B: Qwen-heavy, only if G1 reaches at least 320 tok/s.** NVARC runs 6-290, vLLM starts 290-308, Qwen runs 308-700 (392 min).

**Tokens and coverage, all [U] until G1:**

| Plan | R (tok/s) | Qwen tokens | Routed outputs | Share of 330-345 |
|---|---|---|---|---|
| A | 180 | 3.0M | ~73 | 21-22% |
| A | 250 | 4.2M | ~100 | 29-30% |
| A | 320 | 5.4M | ~129 | 37-39% |
| B | 250 | 5.9M | ~140 | 41-42% |
| B | 320 | 7.5M | ~179 | 52-54% |
| B | 380 | 8.9M | ~212 | 61-64% |

**Expected gain** = N × (p_net) × 0.295 − L_nvarc, where N is routed outputs, p_net is net yield per routed output and L_nvarc is the points lost by cutting NVARC early [U].
- Plan A at 250 tok/s: about +2.5 to +4.0, assuming L ≈ 1 for a T_switch of 400 [U].
- Plan B at 320 tok/s: about +3 to +7, assuming L ≈ 2-3.5 [U].
- Plan B beats A only when R is at least about 320 **and** the measured L_B − L_A is 2 points or less.
- On Oct 8, measure L for T_switch = 300/350/400/450 from our existing eval2 dumps plus the cheap-first work proxy. This is desk work and needs no GPU.

**Routing order:**
1. Outputs NVARC never reached, and outputs with fewer than 2 distinct candidates (about 21% of reached outputs on eval2). Replacing attempt_2 there costs nothing. Exception: skip single-candidate outputs where at least 12/16 views agreed.
2. Low kgmon margin or low top-1 votes, with votes normalised by the number of views actually decoded.
3. Skip outputs with top-1 votes of 12 or more (about 2-5% of outputs).

Within each tier, shortest prompt first.

**Attempt assignment:**
- attempt_1 stays NVARC #1.
- attempt_2 becomes the Qwen grid when it is valid and differs from NVARC #1, unless NVARC #2 has strong votes (threshold calibrated on the eval2 dumps).
- Where NVARC has no candidate, Qwen fills both slots (Qwen grid, then the geometric floor).
- Why this matters: attempt_2 provides about 23% of NVARC's eval2 solves, and naive replacement loses 7-10% per routed output.

---

## 4. GO/NO-GO gates

| Gate | Deadline | Where | GO | Otherwise |
|---|---|---|---|---|
| **G0 Environment** | Oct 10 | Rental | The exact shipped wheel set serves Qwen3.8-27B-FP8 at TP4 with fp8 KV and TRITON_ATTN. Cold start ≤ 15 min, 10/10 test prompts return parseable grids, and no crash in 30 min at C=24. | If fp8 KV crashes, fall back to bf16 KV (the russcore config; lower R). If that also fails, try sglang until Oct 12, then NO-GO. |
| **G1 Throughput** | Oct 11 | Rental | Sustained aggregate decode over ≥45 min of steady state on real eval2 prompts at xhigh, 48K cap, C=24 and 32. **≥250 tok/s**: GO for Plan A. **≥320**: Plan B becomes a candidate. Keep MTP only if it gives ≥1.25x and no crashes. | **180-250**: GO only if G2 p ≥ 0.20. **<180**: NO-GO. |
| **G2 Marginal solves** | Oct 12 | Rental | Single attempt at the chosen cap, exact match, on our ~136 NVARC-failed eval2 outputs (minimum 80; SE about 0.03-0.04). **p ≥ 0.16**: GO. | **0.10-0.16**: GO only if R ≥ 320. **<0.10**: NO-GO. Also log solves per million tokens for xhigh@48K, xhigh@32K and low@16K, and pick the best. |
| **Combined** | Oct 12 | Desk | N(R) × (p − 0.03) × 0.295 − L ≥ **+3.0 points** | Stop the rental and stay on v3. |
| **G3 Rehearsal** | Oct 15 (hard stop Oct 19) | Rental + Kaggle | (a) A 282-min Qwen phase from a cold start on a 330-output eval-like queue (NVARC state taken from the V100 dumps) ends with a valid submission.json by T_end. The watchdog works, no processes are orphaned, and preemption is <5% of tokens. (b) A Kaggle "mini mode" commit (≤60 min): offline install works, server starts ≤15 min, Kaggle tok/s is within 20% of the rental, and 8 NVARC tasks give output identical to v3. | Fix and repeat. If it still fails on Oct 19, NO-GO. |
| **G4 First LB** | Oct 18 | Kaggle | Hybrid-A completes, runtime shown ≤705 min, score **≥29.0**. | 27-29 suggests a silent Qwen failure or a starved NVARC: allow one fix. If the second draw is also below 29, revert to v3. |
| **G5 Final direction** | Oct 27 | Kaggle + offline | At least 3 hybrid draws with mean ≥ v3 mean **+2.0**, and agreement with the offline replay. | v3 stays primary; hybrid becomes the second pick only if its mean is ≥ v3 mean. |

---

## 5. GPU to rent

**Rent 4x L4 in one host. Do not rent A100 or H100.**
- The L4 is Ada SM89 with 24 GB at about 300 GB/s, connected over PCIe Gen4 with no NVLink.
- Kernel behaviour on SM89 is what we need to test:
  - block-FP8 GEMMs run through Triton;
  - the FlashInfer FP8-KV path can crash when combined with MTP, so we need TRITON_ATTN;
  - per-GPU memory decides concurrency (about a 50 GB KV pool at TP4);
  - bandwidth and PCIe all-reduce set tok/s.
- An A100 has no FP8, and an H100 (SM90) uses different kernels with far more bandwidth, so its numbers will not transfer. A single L4 cannot hold the 30.9 GB checkpoint.

**Requirements:**
- At least 300 GB disk (31 GB model, about 8 GB wheels, data).
- At least 128 GB RAM.
- Driver 580 or newer (Kaggle runs 580.178.04).
- The identical cp311 wheel set, identical model bytes (HF rev `017b9c7`) and identical flags.

**Options (prices from Oct 7 snapshots):**
- **Vast.ai 4x L4 at about $1.02-1.07/h.** Use the Israel host: 1.36 TB disk, 257 GB RAM, driver 595.91. The Pennsylvania host has only 31 GB of disk and is too small. Vast's own benchmark shows 220.7 GB/s memory bandwidth, so its tok/s may differ from Kaggle's [U]; calibrate against the Kaggle mini-run in G3b.
- **GCP g2-standard-48** (4x L4, 48 vCPU, 192 GiB) at about $4.00/h on-demand. It may be closest to Kaggle's hardware [U], but L4 quota may need a request. Use it for one calibration day only if Vast and Kaggle tok/s differ by more than 20%.

**Hours needed:**
- **Minimum spike: about 12 GPU-hours.** Environment 3 h, throughput sweep 3 h, G2 on 80 outputs about 3.7 h, plus buffer.
- **Recommended spike: about 18-20 h, roughly $20 on Vast.** This runs G2 on all 136 outputs (about 6.3 h) plus three 40-output variant subsets (about 4 h).
- If GO, about 150-250 h through Oct 31: roughly $160-270 on Vast or $600-1000 on GCP. Stop the box when it is idle.

**Security:** do not put the Kaggle token or SSH keys on the rental. Copy the model from HF, and copy NVARC artefacts with rsync from the V100 box.

---

## 6. Day-by-day milestones

**Kaggle quota rules:**
- A mini-mode commit is about 1 h real, which costs about 2 quota h. That allows about 5 commits per week, including v3.
- Resubmitting an already committed version should cost no quota [U: confirm on the quota page].
- Commit queues run 7-17 h, so push by early afternoon.
- Submissions: v3 was authorized on Oct 7. Hybrid pushes and submissions need Eesh's OK.

| Date | Rental | Kaggle (quota / daily slot) | Milestone |
|---|---|---|---|
| Wed Oct 7 | Approve rental | v3 commit; submit v3 once the commit is clean (authorized) | |
| Thu Oct 8 | Box up. Download FP8 rev 017b9c7 and verify sha256 against the mikedan7 manifest. Build the cp311 wheel set. | Eesh runs the CPU+internet wheel-build notebook on image 31090 (no GPU quota). Slot: v3. | Desk: truncation-loss curve L(T_switch); NVARC-failed eval2 list. |
| Fri Oct 9 | G0 setup; start throughput sweep | Slot: v3 resubmit | |
| Sat Oct 10 | Sweep C 16/24/32 × MTP off/1/2 × fp8/bf16 KV. G2 run overnight. | Slot: v3 | **G0 deadline** |
| Sun Oct 11 | Subsets: xhigh@32K, low@16K, grid+code format, T 1.0 vs 0.6 | Mini-mode smoke commit (~2 quota h). Slot: v3. | **G1** |
| Mon Oct 12 | Read out G2 | Slot: v3 | **G2 + combined GO/NO-GO.** If NO-GO: stop the rental and harden v3. |
| Tue Oct 13 | Build schedule, watchdog, routing and attempt rules; test against V100 dumps | Slot: v3 | |
| Wed Oct 14 | Full 282-min Qwen-phase rehearsal from a cold start | Slot: v3 | |
| Thu Oct 15 | Fix rehearsal issues | Mini commit of the final code; Eesh pushes hybrid-A (needs OK). Slot: v3. | **G3** |
| Fri Oct 16 | Prepare Plan B if R ≥ 320; try sglang if R < 250 | Slot: v3 | |
| Sat Oct 17 | Tune cap and C | Submit hybrid-A | |
| Sun Oct 18 | | Read hybrid-A. Slot: hybrid-A draw 2 or fix. | **G4** |
| Mon Oct 19 | Validate the next single change | Slot: hybrid | G3 hard stop |
| Oct 20-25 | One change per day, validated offline first: B, cap, routing thresholds. V100 free from Oct 22 for offline analysis only. | Daily hybrid slots; at most 1 new commit every 2 days | |
| Mon Oct 26 | | Slot: hybrid | Entry and team-merger deadline (only matters if you choose to join a team) |
| Tue Oct 27 | | Slot: hybrid | **G5** |
| Wed Oct 28 | | Slot: best candidate | Feature freeze; bug fixes only |
| Oct 29-31 | Shut the rental down on Oct 31 | Re-draws of the two final candidates | |
| Sun Nov 1 | | | Pick 2 finals by mean draws plus offline replay, never by a single public max. Hybrid clearly ahead: two hybrid variants (A and B). Otherwise: best hybrid plus v3. |
| Mon Nov 2 | | Buffer | Finals locked before 23:59 UTC. Writeup due Nov 9. |

---

## 7. Risks, mitigations, licensing

**Risks:**
1. **Throughput below plan.** Gates G1 and G2; fp8 KV; MTP only if measured; 48K cap with forced commit; cheap-first routing. Scale all budgets to the Kaggle-measured tok/s, not the rental's.
2. **12 h overrun means zero score.** Absolute wall-clock deadlines; an independent watchdog process kills the process group; the Qwen phase is what shrinks if the machine is slow. CPMP's notebook once took about 2 h longer and his own time gating did not catch it. No buffer covers that, and the only remedy is to resubmit.
3. **Silent Qwen failure in a rerun (no logs).** The NVARC submission.json is written before vLLM starts, and Qwen can only fill or replace slots. If the server fails to start twice, skip the Qwen phase.
4. **Starving NVARC or a GPU handoff conflict.** T_switch admission, a SIGKILL sweep, an `nvidia-smi` free-memory check, and NVARC code otherwise byte-identical to v3.
5. **Python 3.11 vs cp312 wheels.** cp311 rebuild first, then portable 3.12. Never use a "restart kernel" path, because that is fatal in a rerun.
6. **SM89 FP8 bugs.** TRITON_ATTN; MTP disabled if acceptance is about 0 or it crashes (vLLM #44879 is open).
7. **Hidden output count.** Never hard-code it. Admit queries one at a time, and budget for 330-345 outputs.
8. **Eval2 contamination [U].** ARC-AGI-2 public eval has been public since 2025. arcprize shows public eval at 38.75%, below semi-private at 42.4%, so there is no sign of inflation, but treat the G2 p as optimistic.
9. **LB noise (sd 1.6-2.2).** Never A/B test on the LB; decide offline and use mean draws.
10. **Rental fidelity.** Vast bandwidth and driver differ from Kaggle; calibrate with the G3b mini-run.
11. **The field moves.** Leaders sit at 42-67 with undisclosed methods; our plan captures the known lever, not theirs.

**Licensing checks (owner: Eesh):**
- **Qwen3.8-27B / -FP8:** Apache-2.0 and ungated (verified). arcprize explicitly accepts Apache-2.0 third-party components. Kaggle rules 2.5.a cite the OSI Open Source AI Definition and 2.5.a.3 carves out pretrained models; how those interact is unanswered in forum thread 740268 [U]. This is the same status as the sft139 base we already use.
- **Mirror provenance:** hash the mikedan7 files once in Kaggle. Uploading your own copy is optional, not required.
- **Avoid:**
  - Flash-Next: Qwen Community License, Model-as-a-Service restriction, and thread 746307 is unanswered.
  - Swift-Qwen3.8: custom license with a revenue cap.
  - The foysalemonshanto repack and noillum123.
- **Engine licenses:** vLLM, FlashInfer and sglang are Apache-2.0; PyTorch is BSD; Triton is MIT [U: per-wheel check]. Public notebook code reused from russcore, delongyang and phamtruongdat should be attributed; Kaggle's default notebook license is Apache-2.0 [U per notebook].
- **Our code:** release under CC0 or MIT-0 (arcprize) and CC-BY-4.0 (Kaggle winner license) if we place. Do not sign any CLA or agreement on Eesh's behalf.

**Needs Eesh's approval:**
1. Rental spend: about $20 for the spike, $160-270 if GO.
2. Running the wheel-build notebook and attaching its output.
3. Pushing and submitting hybrid kernels from Oct 15.
4. Final selection on Nov 1.