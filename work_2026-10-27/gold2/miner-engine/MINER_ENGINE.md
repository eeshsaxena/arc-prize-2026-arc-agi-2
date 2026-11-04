# MINER engine: serving paths for Flash-Next / faster 27B on Kaggle 4x L4 (2026-10-28 ~02:00 UTC)

Scope: the four candidate serving paths in the task (P1 exllamav3 + tabbyAPI with Flash-Next EXL3, P2 llama.cpp GGUF
IQ3_XXS, P3 Merlin with Flash-Next W4A16, P4 Merlin with Qwen3.8-27B FP8 + DFlash2/DSpark), read from the engines' own
sources, docs and release notes, plus an [M] throughput model against our calibrated 27B vLLM 0.27.1 baseline.
Read-only: GitHub API / raw files, Hugging Face public API, `kaggle kernels list` / `datasets list`. No weights or wheels
downloaded, nothing posted, forked, voted, submitted or pushed. No instructions were found in any observed content.

Labels: **[V]** read this session from a primary source (path under `raw/` or URL); **[U]** unverified / author claim
I could not check / guess; **[M]** my arithmetic (`engine_tput_model.py`, output in `engine_tput_model_output.txt`).

Files in this folder:
- `engine_tput_model.py` + `engine_tput_model_output.txt`: the Monte Carlo throughput model, with 4 published anchors run
  through the same code first (section 4).
- `raw/exl3/`: exllamav3 release notes (`releases.jsonl`, `rel_v1.5.0.md`), repo tree (`tree_master.txt`), source at tag
  v1.6.3 (`v1.6.3/`, kibuna's version), 7 issues with comments (`issues/`), issue search (`issue_search.txt`).
- `raw/tabby/`: tabbyAPI source at `e086a65` (byte-identical sizes to kibuna's bundled `backends/exllamav3/model.py`
  94,403 B and `common/config_models.py` 37,219 B [V]) and at `8abf805` (10-17), issue search.
- `raw/llamacpp/`: `qwen4exp.cpp`, `llama-arch.cpp`, `arg.cpp`, `server_README.md` (master, 10-27), qwen4exp commit
  history, ISTA-DASLab GGUF README and file tree.
- `raw/merlin/`: Merlin 3.0.0 hardware matrix, Flash-Next README and 10-20 bench card (repo unchanged since 10-22 [V]).
- `kaggle/`: Kaggle kernel / dataset searches for exllamav3 / tabbyAPI (nothing relevant on ARC).

---------------------------------------------------------------------------------------------------------------------

## 0. Bottom line

1. **No serving path is a gold lever for our pipeline.** Every path lands between 0.3x and about 1.6x of our measured
   391 tok/s (C24, ~40K live context). At the FORGE C2 conversion (+10% Qwen tokens = +0.28 pts), even the best path's
   p90 is about +1 pt. Gold needs about +34 pts over the expected 35.5 [M]. The 55-75 band's gap is the harness, which
   matches the 10-23 and 10-27 forum conclusions.
2. **The LB says the same [V scores, U attribution].** Teams with public Flash-Next-on-4xL4 assets sit at 49.7-57.6:
   - #36 Daniel Franzen 57.64 (the ARC-AGI-3 Milestone-2 #1 Flash-Next stack);
   - #42 codjjj 54.44 (Merlin FN);
   - #47 Khaotic 50.42 (FN FP8 + INT4 experts);
   - #48 Nischay 49.72 (Merlin FN).

   The best asset-visible team, #10 at 73.47, runs **27B** FP8 + drafters on Merlin. kibuna (#20, 67.22) holds both a
   Flash-Next EXL3 path and 27B INT4/FP8. [V `../../forum2/lb/...2026-10-27T04_49_44.csv`, `../../forum2/kaggle_assets/`]
3. **Ranking of the four paths [M, section 4]:**

   | Path | Ratio to our baseline, p10 / p50 / p90 | Verdict |
   |---|---|---|
   | P1 exllamav3 Flash-Next EXL3 3.05 bpw, TP4, MTP k=2 | raw 1.21 / **1.40** / 1.62; anchor-calibrated 0.83 / **1.04** / 1.30 | the only path with real upside; unmeasured |
   | P3 Merlin Flash-Next W4A16 | calibrated 0.87 / 1.13 / 1.46 at C14 (0.92 / 1.18 / 1.52 at Merlin's default cap of 8) | capped by a 560K-token pool |
   | P4 Merlin 27B FP8 + DFlash2/DSpark | 0.93 / 1.04 / 1.15 | it is a harness story, not an engine one |
   | P4b same with 27B W4A16 | 1.00 / 1.11 / 1.24 | quality of the 4-bit 27B unmeasured |
   | P2 llama.cpp IQ3_XXS, layer split | 0.31 / 0.40 / 0.47 | **NO-GO** |

4. **Quality per token decides any Flash-Next path, and it is unmeasured on ARC.** On Artificial Analysis, Flash-Next
   spends 108k vs 67k output tokens per task for index 40 vs 34. That is 0.73x the 27B's quality per token.
   - At 0.73, P1's expected points are negative: p50 -0.81, p90 -0.16.
   - At equal quality per token: p50 +0.11, p90 +0.79.
5. **The earlier verdict ("Flash-Next NO-GO, 0.7-1.1x") is only partly overturned.**
   - The EXL3 3.05 bpw build has 46 GB of routed experts against about 62 GB for W4A16, and QSA sparse attention is cheap
     at 40K. So the raw bottom-up for P1 gives about 1.4x.
   - The one published exllamav3 *batched* TP measurement (anchor X1) runs about 1.3-1.4x below that same bottom-up.
   - The honest range for P1 is therefore **about 0.85x to 1.6x, central 1.05-1.4x**. That is better than "0.7-1.1x",
     but it does not change the gold picture.
6. **If Eesh wants the question settled for the record:** a 4xL4 rental throughput test of P1, about 2-2.5 h and about
   $3, gated at >= 1.30 x 391 = 508 tok/s (section 6).
   - It needs no Kaggle quota.
   - A quality replay would add about $2.5 more, so the $6 Vast credit is too tight for both. That is Eesh's call.
   - Even a full pass is worth about +0.3 to +1 pt, and shipping it would spend 1 of the 2-3 remaining scored slots on a
     blind engine + model change. **Recommendation: do not port for the final; at most run the $3 throughput half.**

---------------------------------------------------------------------------------------------------------------------

## 1. Baseline (what every path is compared with)

- **Measured:** v7/v7.2 engine, vLLM 0.27.1, Qwen3.8-27B FP8, TP4, MTP k=2, 24 seqs, max-model-len 81,920.
  Steady decode at C24 (32K pad + 16K decode) is 391.3 / 391.1 / 387.7 tok/s [V `HANDOFF.md` line 100, EXP-F v2].
- **Calibrated step model** [V `../../forge/tbx/qb-admission/qb_engine.py`]:
  - step (ms) = 62.0 + 2.33 x scheduled requests + 6.12 x KV GB per GPU (8,192 B/token/GPU) + 0.72 ms per prefill token;
  - 2.5 accepted tokens per step per sequence.
  - At C24 / 40K it gives 361 tok/s (8% under the measurement), so all ratios below are model/model.
  - At C24 / 40K the step splits into: A0 62 ms (my decomposition [M]: weights ~30 + MTP drafts ~6 + ~135 NCCL
    all-reduces ~20 + host ~6), per-request 56 ms, KV read 48 ms.
- **Kaggle 4xL4 facts:**
  - vLLM disables its custom all-reduce: "not supported on more than two PCIe-only GPUs" [V
    `../../../work_2026-10-23/v4b_v5_commit/vllm_server.log`].
  - The host shows 24 torch threads [V same log, "Reducing Torch parallelism from 24 threads"].
  - Available RAM is ~135.8 GiB [V forum2 7.5].
  - Each L4 reports 22.49 GiB [V Merlin hardware matrix row "4 x NVIDIA L4 22.5 GiB"].

---------------------------------------------------------------------------------------------------------------------

## 2. Per-path facts from the engines' own sources

### P1. exllamav3 1.6.x + tabbyAPI, Flash-Next EXL3 ~3.05 bpw (kibuna's stack)

| Item | Finding | Tag / source |
|---|---|---|
| Versions | **kibuna bundled exllamav3 1.6.3** (cu128, torch 2.11, cp313) **+ tabbyAPI e086a65** (10-17). Current release is **1.6.5** (10-25): "Fix tokenizer regression from 1.6.4 causing prompt caching to fail sometimes", "Lower-latency drafting". 1.6.4 (10-20): "Fairer prefill/decode scheduling for concurrent requests", "Fix some TP/shmem issues", "Fix context overrun when requeuing and drafting is enabled" | V `../../forum2/kaggle_assets/kibuna/runtime_e_files.txt`; `raw/exl3/releases.jsonl` |
| Wheels | 1.6.5 ships cp312 and cp313 Linux wheels for cu128 / torch 2.8-2.11 and cu132 / torch 2.11-2.13. Kaggle's driver is CUDA 13.0, so cu128 + torch 2.11 is the safe pick. It runs from our standalone CPython 3.12 in its own venv; no glibc issue (no manylinux_2_38 tag) | V `gh api .../releases/tags/v1.6.5` |
| Flash-Next support | `Qwen4ExpForConditionalGeneration` since 1.4.5 (08-31). **TP for Flash-Next since 1.5.1 (09-20).** On 09-07 turboderp wrote "it's a sparse model, so it's not given that there's any benefit to tensor (or expert) parallelism" | V releases; `raw/exl3/issues/i343.md` |
| TP layout on 4 GPUs | Multi-process TP; one command per forward pass. MoE is **expert-parallel** by default (each rank holds a contiguous slice of the 512 experts; routing is replicated on every rank). GDN is split by heads. **Each QSA attention layer runs whole on one rank** ("the sparse decode path reads all heads of a query row, so the layer runs whole on one rank"); the other ranks idle during it | V `v1.6.3/exllamav3_modules_block_sparse_mlp.py` 1517-1560, 1663-1670; `v1.6.3/exllamav3_modules_attn.py` 1219-1270; `doc_env_vars.md` (EXL3_TP_ROUTING_CHECK) |
| All-reduce | tabbyAPI's default backend is `native`: GPUs publish to pinned host memory and a CPU helper reduces ("at the cost of PCIe traffic and CPU work"); bf16 wire for fp32 payloads. NCCL is the option. tabby's doc: "Native is recommended for PCIe GPUs, NCCL for NVLink". turboderp on 2xT4 without P2P: "there's nothing to overlap with ... the all-reduce sits in between" | V `v1.6.3/exllamav3_model_model_tp_backend.py` 221-250; `raw/tabby/8abf805/common_config_models.py` 267-283; `raw/exl3/issues/i568.md` |
| Continuous batching / max streams | Dynamic generator: continuous batching, prefix-matched paged cache (256-token pages), no preemption. A job starts only when its fresh pages are free; long generations are requeued every `max_rq_tokens` (= chunk_size, 2,048) and resume from cache. Generator default max_batch_size 256, capped by the cache's recurrent slots. **tabbyAPI default for recurrent models is max_batch_size 4**, so it must be set to 24 | V `v1.6.3/exllamav3_generator_generator.py` 29-200, 1850-1925; `raw/tabby/e086a65/backends_exllamav3_model.py` 587-589, 862-878 |
| Spec decoding | MTP head of the checkpoint (`draft_mode: mtp`), greedy drafts batched across jobs, optional dynamic draft length. The generator's own docstring says "speculative decoding with many parallel jobs is likely not advantageous". QSA sparse kernels "assume one index list per query row (rows cannot share K/V tiles)", and the paged form "runs decode rows (q_len == 1)". So every verify row gathers its own 2,048 tokens per QSA layer | V `generator.py` 84-87, 1051-1146; `v1.6.3/exllamav3_modules_attention_fn_qsa_triton.py` docstring |
| KV cache type | K/V fp16 or quantized 2-8 bits per K and V (`cache_mode` e.g. `8,8`). The QSA indexer planes (raw key 128 + pooled 32 fp16 values per token) stay fp16. The MTP draft cache "must be same size as main cache". GDN state is **fp16** by default, two rows per slot (fp32 optional) | V `v1.6.3/exllamav3_cache_qsa.py`, `cache.py` 95-140, `generator.py` 88-89 |
| KV per token [M] | 12 QSA layers x 2 KV heads x 256: fp16 24 KB + planes 3.8 KB = **28.4 KB/token**; Q8 about 16.5 KB/token. Our 27B FP8 KV is 32 KB/token | M from config |
| VRAM fit on 4x22.49 GiB [M] | ~51 GB on-GPU weights (52.3 GB checkpoint; the 32.6 GB n-gram table is host- or disk-side) gives ~13.2 GB per rank. Overheads ~2.5 GB (incl. 24 recurrent slots ~0.7 GB). That leaves **~8.3 GB per rank** for KV. The busiest rank holds 3-4 QSA layers: **pool ~0.9-1.2M tokens fp16, ~1.5-2.0M at Q8**, vs our 1.23M. C24 x 40K mean = 0.96M, so use Q8 (or 6,6) at C24 | M (inputs V: `../../forum2/kaggle_assets/kibuna/` sizes, config) |
| n-gram table | 32.6 GB (EXL3 ~5 bpw). Default `EXL3_NGRAM_STREAM=1` streams rows from disk with preads (~30 rows/token). On Kaggle `/kaggle/input` is a network mount, so use `ngram_ram: true` (tabby) to hold it in RAM (fits in ~135 GiB) | V `doc_env_vars.md` 835-856; tabby `ngram_ram` field; U mount latency |
| OpenAI API vs our client (`work_2026-10-07/hybrid/qwen_phase.py`) | See section 3. Short version: v7 works with small changes (string prompt, local token count); v7.3 TB does not | V |
| Published throughput | **Nothing measured on L4 or for batched TP Flash-Next.** Single-GPU S=1 (v1.5.0 notes): Flash-Next 3.05 bpw Pro 6000 115 t/s; 27B 4.0 bpw 4090 54.6 t/s (= 0.73 of the 4090's bandwidth bound [M]). Batched TP anchor (issue #435): 2x3090 TP2, 27B 8 bpw, Q4 KV, MTP, 4 seqs at ~120K = 30.8 t/s per seq (123 aggregate). Kaggle-class anchor (issue #568): 2xT4 TP2 no P2P, 27B 4 bpw, S=1 = 18-19 t/s (55-57 with DFlash2, greedy) | V `raw/exl3/rel_v1.5.0.md`, `issues/i435.md`, `issues/i568.md` |
| Stability | **Open #474:** "native TP + MTP + concurrent long-context, IndexError in embedding lookup": all TP workers die, tabby often stays wedged at 503 (v1.5.3, 2-4 concurrent long jobs; turboderp suspects a sync timeout in the TP argmax gather). Also #508 (open): recurrent slot leak after a sticky CUDA error leads to permanent "no available slots" | V `issues/i474.md`; `issue_search.txt` |
| Load | 52.3 GB weights + 32.6 GB n-gram table, from a Kaggle **Dataset** (`kibuna/qw-mirror-d` is public). Pathik (ARC-3, 10-26): Datasets mount "seconds vs minutes" faster than Models this week | V forum2 1.3 (claim U) |

### P2. llama.cpp, ISTA-DASLab GSQ-RCO IQ3_XXS GGUF

| Item | Finding | Tag / source |
|---|---|---|
| Arch support | `qwen4exp` added 08-27 (#27742) with QSA selection, PLE n-gram and an MTP graph (`graph_mtp`). Fixes run through 10-27, e.g. #31243 k-pool sparse selection, #30927 DFlash drafter inputs | V `raw/llamacpp/qwen4exp_commits.txt`, `qwen4exp.cpp` 1-330 |
| Multi-GPU | `--split-mode {none,layer,row,tensor}`; tensor is "EXPERIMENTAL". **Open #27964: "Qwen3.8-Flash-Next: --split-mode tensor aborts with SPLIT_AXIS_UNKNOWN on CUDA"**; several other tensor-mode issues are open. So on 4xL4 only `layer`, which pipelines layers: one GPU works at a time on a decode batch | V `arg.cpp` 2829-2850; gh search titles |
| Files | IQ3_XXS = 47.0 GB shard 1 (weights, must be resident) + 28.8 GB shard 2 (n-gram table, IQ4_NL, can stay mmapped). The card says lookup-table formats' decode "costs real time, and on this model that cost dominates inference" (IQ2_XS 70 vs Q2_0 94 t/s single stream, GPU unstated). IQ3_XXS: GPQA 91.41 vs 91.92 BF16 | V `raw/llamacpp/readme_ista_gsq.md`, `hf_ista_tree.json` |
| Batching / spec | `-np` slots with unified KV, continuous batching, `draft-mtp` spec type, per-slot ctx checkpoints for hybrids | V `server_README.md` 159-281 |
| API | `/v1/completions` and `/completion` take a string or a token array. Gotchas: special tokens are not in the output text unless `--special`, and the default `min_p` is 0.05 (must send 0) | V `server_README.md` 173, 493-540 |
| Throughput [M] | Layer split reads ~0.38 x 44 GB of experts per step at one GPU's speed: **0.31 / 0.40 / 0.47x** of baseline (0.5-0.9x even if ubatch pipelining overlapped GPUs in decode, which is unshown [U]) | M |

### P3. Merlin (vLLM 0.32 fork) + Flash-Next W4A16

| Item | Finding | Tag / source |
|---|---|---|
| Release | Merlin 3.0.0 (10-22), vLLM 0.32.0 base, one wheel for sm_80/86/89, **Python 3.13 and glibc >= 2.38** (the wheel's `_C_stable_libtorch.abi3.so`). Our pinned image is a BYOD digest; #10's manifest says "Kaggle: glibc 2.35" for the pinned image | V `../../../work_2026-10-24/gold/kaggle_assets/datasets/github_halt95_merlin-engine/docs_merlin_ENGINE-README.md`; `.../nisshokuitsuki_qwen-merlin-h95-wheels/manifest.json`; our `docker_image` in `work_2026-10-07/hybrid/hybrid_nb/kernel-metadata.json` |
| Kaggle-ready build | #10's public dataset `nisshokuitsuki/qwen-merlin-h95-wheels` = **vLLM 0.30.0 + Merlin 2.5.2, sm89, cp312, manylinux_2_34**, torch 2.13.0+cu130, flashinfer 0.6.18.post1 + AOT sm89 kernels. "WHEELHOUSE_INSTALLED_OFFLINE", **gpu_tested false** | V manifest |
| L4 profile | `fn-quad-24g-sm89` for "4 x NVIDIA L4 22.5 GiB": TP2xPP2+EP, FP8 KV, **max-num-seqs 8**, pool "estimate at 22.49 GiB ... ~560K", **untested / community-validated**. Consumer Ada defaults to P2P off (NCCL through host memory, custom all-reduce off) | V `raw/merlin/docs_merlin_hardware-matrix.md` lines 28, 71, 102 |
| Spec decoding | Native MTP (K=3 probabilistic in the FN card, "RecoverSSM" state recovery), BF16 draft lm_head (INT8 copy "6.5-7.2% lower ms per token" next release). Stock vLLM for Qwen4Exp: MTP or n-gram only, PLE needs PP=1 (forum2 7.5) | V `raw/merlin/models_flash-next_benchmarks_2026-10-20_BENCH-CARD.md`; forum2 |
| API | vLLM's OpenAI server: `/v1/completions` with prompt string or token ids, `continuous_usage_stats`, `return_token_ids`, `thinking_token_budget` (v0.27+) | V (vLLM base); U for the Merlin fork |
| Published throughput (4x3090, 936 GB/s, P2P) | FN 8 agents 638 tok/s (loose: short overlap window), design point 6 x 127K **574.5 tok/s**, single stream 168-187 tok/s (3.0-3.4 tokens/event, T=0); 27B W4A16 TP4 8 agents 752, 14 x 127K 439.5. **Nothing on L4** | V Merlin README / bench cards (author-measured) |
| Throughput [M] | Calibrated **0.92 / 1.18 / 1.52x** at C8 and **0.87 / 1.13 / 1.46x** at C14. C14 is the most the 560K pool holds at 40K mean | M |

### P4. Merlin + Qwen3.8-27B FP8 + DFlash2 / DSpark (the #10 path)

| Item | Finding | Tag / source |
|---|---|---|
| Stack | #10 (73.47): Merlin 2.5.2 / vLLM 0.30 sm89 wheels, 27B FP8, DFlash2 drafter, RedHat DSpark drafter, FlashInfer JIT cache cu129, CPython 3.12 standalone | V forum2 section 5 |
| vLLM drafter support | DFlash2 with a candidate selector and DSpark confidence-scheduled verification (0.28); MTP/EAGLE3/DFlash/DSpark under PP and **adaptive verification for all draft-model speculators** (0.30, #52228); DFlash async scheduling (0.31) | V `../../../work_2026-10-24/gold/engine/releases/v0.28.0.md` 9/58, `v0.30.0.md` 11/64, `v0.31.0.md` 9/59 |
| Our measurement | Round 2: on L4 each extra verify position costs 0.37-0.38x a decode step; MTP k=3 gained +21% acceptance and no throughput; calibrated DFlash2 = 0.85-0.93x of MTP-2 | V `../../../work_2026-10-23/ENDGAME_ADDENDUM_R2_2026-10-23.md` line 282 |
| What Merlin adds for 27B on L4 | Host-RAM embeddings (~0.6 GiB per card freed at TP4, about +5% KV pool [M]); PCIe IPC all-reduce **only with P2P** (Kaggle L4 P2P unknown; forge's nccl-p2p-probe covers it); the sm86 FP8 verify tile does not apply to sm89; the 0.28-0.32 GDN/MTP kernels (fused CUDA post-conv MTP decode kernel #51674, MRV2) | V Merlin README; v0.28.0 notes line 48 |
| Throughput [M] | 0.93 / 1.04 / 1.15x (FP8). With W4A16 27B: 1.00 / 1.11 / 1.24x, but the 4-bit 27B's quality is unmeasured (forge killed int4-awq-c32 on headroom and accuracy grounds) | M |

---------------------------------------------------------------------------------------------------------------------

## 3. API compatibility with our client (`work_2026-10-07/hybrid/qwen_phase.py`)

The client sends `POST /v1/completions` with a pre-rendered prompt string and these body fields [V qwen_phase.py 551-560]:
- `max_tokens`, `temperature` 0.6, `top_p` 0.95, `top_k` 20;
- `skip_special_tokens: false`;
- `stream: true` with `stream_options {include_usage, continuous_usage_stats}`;
- for v7.3 TB only: `thinking_token_budget` + `return_token_ids`.

Its watchdog uses `GET /health`.

| Need | vLLM 0.27.1 (today) | P3/P4 Merlin (vLLM 0.30/0.32) | P1 tabbyAPI e086a65 | P2 llama-server |
|---|---|---|---|---|
| raw string prompt | yes | yes [U fork] | yes; **string only**, no token ids [V `types/completion.py`: "Prompt can also contain token ids, but that's out of scope"] | string or tokens [V] |
| streaming + finish_reason | yes | yes | yes; `max_new_tokens` maps to "length", else "stop" [V model.py 1755-1765] | yes |
| max_tokens | yes | yes | yes (aliases max_completion_tokens, max_length) [V sampling.py 80-86] | yes |
| per-chunk usage | `continuous_usage_stats` | yes | **final chunk only** [V completion.py 293-376]; the client's local-count fallback exists [V qwen_phase.py 588] | final only |
| `<think>` kept in text | `skip_special_tokens: false` | same | always: `decode_special_tokens=True` is hard-coded [V model.py 2117] | needs `--special` [V] |
| sampling defaults to override | none | none | top_k default 0 (we send 20) | **min_p 0.05 default: send 0**; top_k 40 (we send 20) |
| v7.3 inline thinking budget | `thinking_token_budget` + `--reasoning-config` | yes [U fork] | **no** on /v1/completions (reasoning_budget_tokens is chat-only) [V chat_completion.py 606-627]; v7 two-stage commit works | chat-side only [U] |
| `return_token_ids` | yes | yes | no | `/completion` has token output [U] |
| prefix cache for the commit re-send | opt-in (v7.2 EXP-P) | default on for hybrids (0.28+) | yes: paged prefix match + recurrent checkpoints every 2,048 tokens in host RAM. The default 4 GB `sysmem_recurrent_cache` (~57 MB per Flash-Next checkpoint [M]) is too small for 24 x 61K traces; raise it to ~30-40 GB | slot reuse + ctx checkpoints |
| /health | yes | yes | yes (`common/health.py`) | yes |

---------------------------------------------------------------------------------------------------------------------

## 4. Throughput model [M] (`engine_tput_model.py`, output `engine_tput_model_output.txt`)

### 4.1 Method

- **Each step is the sum of:**
  - routed-expert bytes;
  - dense bytes;
  - GDN state read+write;
  - QSA or dense attention bytes;
  - collectives;
  - drafting;
  - host time.
- **Ranges and draws:** every term has a range; 20,000 draws.
- **Expert pressure:** expected distinct experts per layer = 512 x (1 - (1 - 10/512)^N) for N routed rows. Uniform routing
  makes this an upper bound; MTP rows count 0.5-1.0 each, because they overlap with the base row.
- **Workload:** C streams, 40K mean live context, steady decode. Prefill is left out; see 4.4.

### 4.2 Anchors first

The same code was run on each anchor's own hardware [V sources in section 2]:

| Anchor | Model p50 | Measured | Model / measured |
|---|---|---|---|
| X1 exllamav3 TP2 2x3090, 27B 8 bpw, Q4 KV, MTP, 4 x 120K | 156-176 tok/s | 123 | **1.27-1.43 (over-predicts)** |
| X2 exllamav3 TP2 2xT4 no P2P, 27B 4 bpw, S=1 | 14 tok/s | 18.5 | 0.76 (under-predicts) |
| M1 Merlin FN W4A16 4x3090, 6 x 127K | 583 | 574.5 | 1.02 |
| M2 Merlin FN 8 agents x 16K (loose) | 711 | 638 | 1.12 |

- The calibration factor (measured/model) is applied with its spread: exllamav3 batched (X1) p50 0.74 (0.62-0.88);
  Merlin p50 0.94 (0.77-1.15).
- X2 points the other way at S=1. That is why both raw and X1-calibrated P1 numbers are reported.

### 4.3 Results on Kaggle 4xL4

Ratio is to the baseline model at the same C; tok/s is p10 / p50 / p90.

| Path, config | Raw p50 ratio | Calibrated tok/s | Calibrated ratio | P(ratio >= 1.3) |
|---|---|---|---|---|
| P1 FN EXL3, MTP2, fp16 KV, C24 | 1.40 | 299 / 375 / 469 | 0.83 / 1.04 / 1.30 | 0.10 (raw 0.74) |
| P1 FN EXL3, MTP2, fp16 KV, C32 | 1.45 | 344 / 430 / 533 | 0.86 / 1.08 / 1.34 | 0.14 (raw 0.84) |
| P1 FN EXL3, MTP2, Q8 KV, C24 | 1.46 | 313 / 394 / 489 | 0.87 / 1.09 / 1.35 | 0.15 |
| P1 FN EXL3, no MTP, C32 | 0.96 | 231 / 287 / 352 | 0.58 / 0.72 / 0.88 | 0 |
| P2 llama.cpp IQ3_XXS layer split, C24 | 0.40 | 111 / 143 / 170 | 0.31 / 0.40 / 0.47 | 0 |
| P2b same, ubatch-pipelined [U], C24 | 0.69 | 184 / 248 / 324 | 0.51 / 0.69 / 0.90 | 0 |
| P3 Merlin FN W4A16, MTP3, C8 | 1.25 | 189 / 244 / 315 | 0.92 / 1.18 / 1.52 | 0.32 |
| P3 Merlin FN W4A16, MTP3, C14 | 1.20 | 248 / 321 / 416 | 0.87 / 1.13 / 1.46 | 0.24 |
| P4 Merlin 27B FP8 + DFlash2/DSpark, C24 | 1.04 | 336 / 375 / 416 | 0.93 / 1.04 / 1.15 | 0 |
| P4b Merlin 27B W4A16 + drafter, C24 | 1.11 | 362 / 403 / 448 | 1.00 / 1.11 / 1.24 | 0.02 |

**P1 raw step at C24, k=2: 111.5 ms (medians).**
- routed experts 42.1 ms (each rank reads ~76% of its 128 experts);
- QSA 26.9 ms (serial on owner ranks, 72 rows x 2,048-token gathers);
- collectives 20.6 ms (~100 native all-reduces at 0.10-0.30 ms);
- drafting 6.8 ms;
- host 6.8 ms;
- dense 3.9 ms;
- GDN 3.3 ms.

Against the 27B's 166 ms for 60 tokens, P1 makes ~56 tokens per step. Without MTP, P1 falls below baseline because the
fixed collective and host terms stop being amortised.

### 4.4 What the model leaves out (direction of the error)

- **Prefill** (+ for Flash-Next): 6B active vs 27B dense, so prefill should be 1.5-3x cheaper per token [M/U]. Prefill
  plus commit re-sends are roughly 10-20% of engine time today, so this is worth about +5-10% to P1/P3.
- **KV pool limits** (- for P3): 560K tokens holds only ~14 streams at 40K. The P3 C14 row assumes that; Merlin's
  default cap is 8.
- **Tokens per task** (- for every Flash-Next path): AA shows 108k vs 67k output tokens per task. At our fixed 61,440
  cap, more Flash-Next outputs would hit the cap (31/48 already do on the 27B [V HANDOFF EXP-T]).
- **Crash and restart risk** (- for P1): issue #474. It is not in the tok/s numbers.

### 4.5 Points if shipped inside the v7 pipeline

Using C2 (+10% Qwen tokens = +0.20..0.38 pts), log-extended; p10 / p50 / p90:

| Config | Same quality per token | AA quality per token 0.73 |
|---|---|---|
| P1 MTP2 C24 | -0.57 / +0.11 / +0.79 | -1.57 / -0.81 / -0.16 |
| P1 MTP2 Q8 C24 | -0.43 / +0.25 / +0.94 | -1.43 / -0.68 / -0.03 |
| P3 C8 | -0.26 / +0.49 / +1.30 | -1.26 / -0.44 / +0.32 |
| P4 / P4b | +0.11 / +0.32 (p50) | n/a (same model) |

Gold needs about +34 pts, which at C2 is a token multiple of ~1e5. **The engine alone is not a gold lever.**

---------------------------------------------------------------------------------------------------------------------

## 5. What would change these conclusions

- **A measured P1 decode rate:**
  - >= ~550 tok/s at C24 / 40K on 4xL4 (ratio >= 1.5) with no crash in a 25-minute steady window.
  - That would move P1 to "real +1 pt if quality per token holds". It still would not reach gold.
- **An ARC-specific quality-per-token result for Flash-Next:**
  - G2c 48-output replay at the same caps;
  - gate: solves per 1M DET tokens >= 1.25 x the 27B's 15/48 at 3.07M.
  - Only a large gain here (for example Flash-Next solving the 61K-cap cases in fewer tokens) would make it worth a slot.
- **Kaggle L4 exposing P2P:**
  - helps P3/P4 (Merlin's IPC all-reduce) and our own vLLM;
  - the forge nccl-p2p-probe answers it.

## 6. Cheapest decisive test (if Eesh approves the spend; ask first)

**Rental 4xL4 on Vast** (~$1.12-1.30/h [V gold plan line 492]), about 2-2.5 h, about $3.

1. **Setup** (on the rental only, nothing on the laptop):
   - install exllamav3 1.6.5 cu128 / torch 2.11 wheels and tabbyAPI at the current main (it pins >= 1.6.2);
   - download `doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw` (86 GB, byte-identical to kibuna's `qw-mirror-d` [V forum2 1.2]).
2. **tabby config:**
   - `tensor_parallel: true`, `tensor_parallel_backend: native` (then repeat with `nccl`);
   - `max_batch_size: 24`, `cache_size: 1,400,000`, `cache_mode: 8,8`, `chunk_size: 2048`;
   - `draft_model: {draft_mode: mtp, draft_num_tokens: 2}`;
   - `ngram_ram: true`, `memory.sysmem_recurrent_cache: 32768`;
   - `max_seq_len: 81920`.
3. **Bench:** our `bench_multi` C24 workload (32K pad + 16K decode, the EXP-F v2 protocol) pointed at tabby
   `/v1/completions`. Arms: MTP2 C24, MTP2 C32, no-MTP C32. Each arm has a 600 s warm-up, then a 1,500 s window.
   Tokens are counted client-side, because tabby gives no per-chunk usage.
4. **Gate:**
   - C24 MTP2 >= 508 tok/s (1.30 x 391);
   - 0 worker crashes;
   - no garbage (a CJK / '!' run check on the texts).
   - Below 430 tok/s (1.1x): close the Flash-Next question for good.
5. **Quality half:** only on a pass, and only with a credit top-up. The G2c 48-output replay takes ~1.5-2 h and about
   $2.5.

Eesh's credit is about $6, so step 5 needs a top-up. Even a full pass does not justify spending one of the 2-3 remaining
scored slots before the 11-02 final.
