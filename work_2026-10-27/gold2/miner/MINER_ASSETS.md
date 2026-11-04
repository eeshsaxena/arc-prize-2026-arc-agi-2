# MINER assets: public assets that would let a Kaggle 4x L4 notebook run Qwen3.8-Flash-Next or a faster Qwen3.8-27B engine offline

Data as of 2026-10-27 20:00-23:00 UTC. Read-only:
- `kaggle` CLI and authenticated API: list, files, metadata, plus 7 small text files (largest 5.6 KB);
- one public notebook's code (`kaggle kernels pull`);
- anonymous Kaggle GetModel;
- Hugging Face public API (model info, trees, commits, LFS sha256);
- GitHub API (releases, one 10 KB source file).

No weights or wheels were downloaded. Nothing was posted, voted, forked, submitted or pushed. No observed content
tried to instruct me.

Labels: **[V]** read from a primary source this session (path given); **[U]** unverified or author claim;
**[M]** my arithmetic or inference.

Raw data:
- this run: `raw/r2/` (Kaggle listings and metadata), `raw/hf2/` (HF), `raw/listing_summary.txt` (ABI digest of every listing);
- the earlier partial run of this same task: `raw/h/`, `raw/owners/`, `raw/search/`.

Scripts are in `scripts/`. Run them with `python -P`: `-I` drops the user site, where `kaggle` and `requests` live.
`listing_summary.py` runs with `-I`.

---------------------------------------------------------------------------------------------------------------------

## 0. Bottom line

1. **Every component of the four Flash-Next paths and the two faster-27B paths is public and attachable today.**
   - Each Dataset has `is_private=False`; each Model is `isPrivate false, canUse true`
     [V `raw/r2/owner_ds_versions.json`, `raw/r2/models_recheck.json`].
   - Nothing new for Flash-Next on L4 has appeared since 10-24. The only new Flash-Next asset is an abliterated IQ4_XS
     GGUF (`alivz2007`, 10-27) [V `raw/r2/fresh_search_since1024.json`].
   - kibuna has published nothing since 10-19 [V].
2. **kibuna's `qw-mirror-d` is exactly turboderp's `Qwen3.8-Flash-Next-exl3` branch `3.05bpw_h5_ng5`.**
   - All 21 files match in name and size, including `config.json` (5,081 B) and `mtp_hyper_connection_mixer_patch` (13.1 MB).
   - That branch has not changed since 08-31 (commit 69e33439) [V `raw/hf2/exl3_305_three_way_compare.txt`, `raw/hf2/commits.json`].
   - doth4580's repo is a repack of it: `config.json` is patched to 167,723 B, the native one is kept as `.native`, and a
     0.90 GB vision tower is added. So the forum2 phrase "byte-identical to doth4580" holds only for the shards.
3. **kibuna's runtime is cp313 and ships no interpreter.**
   - `qw-runtime-e` contains exllamav3 1.6.3 cu128/torch 2.11 cp313 (the exact GitHub release asset, 155,379,553 B) plus
     tabbyAPI source [V].
   - It works neither with our CPython 3.12.15 venv nor with the 3.11 image.
   - The only public CPython 3.13 interpreter found on Kaggle is `zbigniewkirchner/gemma-4-agent-local-eval-pythons`
     (3.13.16) [V].
   - The `flash-linear-attention` dependency that tabbyAPI lists is not in the wheelhouse. That is fine: exllamav3 1.6.3
     vendors fla as `exllamav3.vendor.fla` [V `raw/r2/exl3_v163_gated_delta_rule.py` lines 6, 161, 211].
4. **Download counts suggest kibuna ran the EXL3 path, not GGUF [U].** `qw-mirror-d` has 35 downloads and `qw-runtime-e`
   33, against 5 for the GGUF `qw-mirror-c` [V].
5. **The Merlin path that works on Kaggle is Merlin 2.5.2 on vLLM 0.30 (sm89, cp312, cu130).**
   - It is ABI-compatible with our environment [M, section 1].
   - codjjj's public cache notes show this exact build booting on a Vast 4x L4 on 10-18/19, with a KV pool of 516,798
     tokens at 8 seqs and 262K max length [V `raw/r2/files/gravity20__.../VERIFY.txt`, author claim].
   - **Merlin 3.0.0 (the vLLM 0.32 fork) is not usable on Kaggle.** Its only wheel is cp313 and needs glibc >= 2.38;
     Kaggle has 2.35, and no Kaggle mirror exists [V GitHub releases; glibc from `../miner-engine/MINER_ENGINE.md` P3].
6. **Flash-Next W4A16 for Merlin is the 72.55 GB `nischaydnk` dataset plus the 51.20 GB `nisshokuitsuki` PLE table.**
   The 10 FP8 PLE files are byte-identical by HF LFS sha256 in halt95's and albucino's repos [V].
7. **The IQ3_XXS GGUF on Kaggle is incomplete.**
   - `qw-mirror-c` holds shard 1 only.
   - Shard 2 (the 28.8 GB n-gram table) has the same sha256 in every ISTA-DASLab quant [V HF tree]. So shard 2 from
     molca9's Q2_0 or buianhtruc's IQ3_S would complete it.
   - llama.cpp is NO-GO on throughput anyway (`../miner-engine/MINER_ENGINE.md` P2).
8. **Faster 27B: nothing public beyond three engines.**
   - (a) Merlin 2.5.2 sm89;
   - (b) stock vLLM 0.31 / 0.32 cp312 wheelhouses;
   - (c) SGLang 0.5.21.
   - Drafters exist (DFlash2, DSpark), but our L4 measurement puts DFlash2 at 0.85-0.93x of MTP-2.
   - `nischaydnk/qwen38-27b-dflash2-fp8` is no longer public (GetModel 403) [V].
9. **Assets that exist only on HF or GitHub** (exllamav3 1.6.5, other EXL3 bit-widths, Merlin 2.5.3) can reach Kaggle
   without the laptop or GPU quota.
   - This is codjjj's pattern: CPU-only, internet-on kernels `snapshot_download` HF files into `/kaggle/working`.
   - The outputs are then attached as kernel sources. codjjj split them into 5 notebooks of about 20 GB each
     [V `raw/r2/pulled/gravity20_dl_g1/`].
   - Pushing such kernels is Eesh's call.

---------------------------------------------------------------------------------------------------------------------

## 1. Our environment (the ABI baseline)

| Item | Value | Tag |
|---|---|---|
| Image | `gcr.io/kaggle-private-byod/python@sha256:320043e1...`, system Python 3.11 (`/usr/local/lib/python3.11`) | V `work_2026-10-07/hybrid/hybrid_nb/kernel-metadata.json`; `work_2026-10-23/research/own_results/qdebug_out/qwen-kaggle-debug.log` line 128 |
| Driver | 580.178.04, CUDA 13.0, so cu128 and cu130 wheels are fine; cu132 relies on minor-version compatibility [U] | V same log line 5 |
| glibc | 2.35 | U (Ubuntu 22.04 base; #10's manifest says "Kaggle: glibc 2.35") |
| Our venv | `eeshsaxena/qwen38-vllm0271-py312` (kernel source): `python312.tar.gz` (python-build-standalone 3.12.15) + `wheels312/` | V `HANDOFF.md` lines 384-388 |
| Host | 46 CPUs; 188 GB RAM (135.8 GiB available at Qwen load); /dev/shm 86 GB | V `HANDOFF.md` 385-386; forum2 7.5 |
| Kaggle upload gotcha | Kaggle strips `+` from uploaded file names (`...0.7.0.post1cu130...`), so pip cannot parse them; rename before installing by path | V `raw/r2/files/jsday96__vllm-0-32-0/README.md` |

---------------------------------------------------------------------------------------------------------------------

## 2. Asset table

All rows are public and attachable unless the Notes column says otherwise. Sizes are bytes from the listings; GB = 1e9.

Abbreviations in the table:
- "dl" = Kaggle download count; "k" = public kernels using the asset.
- "QCL" = Qwen Community License 1.0 (not OSI-approved). The Flash-Next base licence is always QCL, whatever the
  Kaggle tag says.
- "PLE" = the n-gram embedding table.

### 2a. Flash-Next weights

| # | Asset (kind, ref, version) | Content | Files / size | Engine needed | Licence (Kaggle tag) | Updated (UTC) | Notes |
|---|---|---|---|---|---|---|---|
| W1 | Dataset `kibuna/qw-mirror-d` v1 | EXL3 3.05 bpw: experts 3.05, head 5-bit, n-gram 5-bit (exllamav3 1.4.4 quant). = turboderp `Qwen3.8-Flash-Next-exl3@3.05bpw_h5_ng5` | 21 files, 85.14 GB: 7 shards 52.33 GB + `ngram_embedding` 32.64 GB + `quantization_config.json` 96.6 MB + MTP patch 13.1 MB | exllamav3 >= 1.5.1 for TP (Qwen4Exp from 1.4.5) | Other; LICENSE 3,235 B = turboderp's (QCL) | 10-19 18:09 | 35 dl, 0 k [V `raw/h/dsfiles_kibuna__qw-mirror-d.txt`, `raw/hf2/`] |
| W2 | Dataset `kibuna/qw-mirror-c` v1 | ISTA-DASLab GSQ-RCO **IQ3_XXS shard 1 of 2**, renamed `weights-c-00001-of-00002.gguf` (47,039,860,096 B) | 2 files, 47.04 GB | llama.cpp (qwen4exp) | Other (HF repo tag apache-2.0) | 10-19 10:56 | **Incomplete:** no shard 2 (28,800,138,432 B), and kibuna has no public copy of it. 5 dl |
| W3 | Model `buianhtruc/strata-qwen3-8-flash-next-gsq-rco-iq3-s` gguf/default v1 | ISTA IQ3_S, both shards (54.82 + 28.80 GB) | 4 files, 83.62 GB | llama.cpp | Other (description: QCL) | 10-08 | complete; 32 dl |
| W4 | Dataset `molca9/qwen3-8-flash-next-gsq-rco-gguf` v1 | ISTA Q2_0, both shards (37.62 + 28.80 GB) | 2 files, 66.42 GB | llama.cpp | Unknown | 09-21 | complete; 3 dl. Its shard 2 = W2's missing shard (same upstream sha256 316b46f3...) |
| W5 | Dataset `nischaydnk/qwen38-flash-next-w4a16-merlin-weights` v1 | halt95 `Qwen3.8-Flash-Next-W4A16-Merlin` @d9d99c3f **minus the 10 FP8 PLE shards**. Includes `mtp-routed-experts-int4` (1.30 GB), `model_extra_tensors` (181 MB), `qsa_kv_scales_262k.json`, README 23,469 B | 29 files, 72.55 GB | Merlin (2.5.x / vLLM 0.30 sm89); stock vLLM 0.32 loading U | Other (QCL) | 10-23 03:46 | 109 dl (#48 Nischay) |
| W6 | Dataset `nisshokuitsuki/qwen38-flash-next-fp8ple-table` v1 | the 10 `model-plefp8-0000{0-9}.safetensors` of albucino. HF sha256 of all 10 is identical in halt95's repo, so W5 + W6 = the full halt95 checkpoint (123.76 GB) | 10 files, 51.20 GB | as W5, or vLLM for albucino | Other | 10-13 15:51 | 47 dl (#10 amn) |
| W7 | Model `dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple` transformers/default v1 | Intel W4A16 AutoRound shards (sha256 = Intel's for all 15) + the same FP8 PLE; "bundled MTP drafter removed" | 37 files, 124.83 GB | vLLM >= 0.32 (INC; forum2 7.5) or SGLang | Other (QCL) | 10-12 | 2,772 dl |
| W8 | Model `dfranzen/albucino-qwen3-8-flash-next-drafter` v1 | INT4 MTP head = albucino `runtime/mtp-int4-g32` (mtp-dense 2.72 GB + routed INT4 1.42 GB) | 12 files, 4.16 GB | SGLang Pennyroyal (da-fr); stock vLLM use U | Other (QCL) | 09-28 | 153 notebooks, 19,138 dl |
| W9 | Model `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` v1 (+ `jamalsaeedi/...` split copy: default 78.84 GB + ple 102.40 GB, 10-04) | Intel W4A16, **BF16 PLE** (102.4 GB) | 50 files, 181.24 GB | vLLM >= 0.32 | Other (QCL) | 09-28 | 154 notebooks, 79,742 dl. BF16 PLE needs about 95 GiB of host RAM [M] |
| W10 | Model `sethmoudry/qwen38-flash-next-fp8-int4-experts`, 8 variations part-01..08, all v1 | "FP8 base + Intel AutoRound INT4 W4A16 g128 routed experts (rev 4c67bf68, Marlin). Built for ARC Prize 2026 (4x L4)". Contents: 116 `intel-int4` shards (62.32 GB); 43 `ple-bf16` shards (102.40 GB, BF16 PLE); 4 `carry-model-bf16` (10.66 GB); `fp8-tail` (2.68 GB); `worker_image_disk.py`, `hybrid_manifest.json`, `hf_quant_config.json`, `smoke_report.json`, README 31.6 KB | 184 files, 178.10 GB | engine not stated [U]; the README is in the Model (no single-file CLI download) | Apache 2.0 tag (base QCL) | 10-06 | 3,545-3,930 dl per part, 0 public notebooks (#47 Khaotic). BF16 PLE again |
| W11 | Model `lamdang/thinkingcap-qwen3-8-flash-next-w4a16-autoround` v1 | ThinkingCap fine-tune of Flash-Next in Intel's W4A16 format, BF16 PLE | 83 files, 181.25 GB | vLLM / SGLang | Apache 2.0 tag | 10-23 | 706 dl. The ThinkingCap 27B was NO-GO in EXP-T |
| W12 | Dataset `siddevinen/qwen38-flash-next-dflash2` v1 | incoai `Qwen3.8-Flash-Next-DFlash2` @a22a1744: `DFlash2DraftModel`, 5 layers, hidden 2560, targets layers 5/15/25/35/45 of 48 | 3 files, 1.21 GB | not vLLM (Qwen4Exp: MTP/ngram only). exllamav3 has a `dflash2` architecture; whether it works with a qwen4_exp target is U | Apache 2.0 | 10-21 | 37 dl [V `raw/r2/files/siddevinen__.../config.json`] |
| W13 | Dataset `alivz2007/qwen38-flash-next-uncensored-iq4` v1 | abliterated "Uncensored" IQ4_XS GGUF (98.42 GB) + mmproj | 2 files, 99.04 GB | llama.cpp | Apache 2.0 tag | **10-27 09:51** | the only new Flash-Next asset since 10-24; not the base model; 0 dl |
| - | `gravity20/arc3-a5b-trim` (Model, 72.79 GB, 10-24), `jamalsaeedi/arc26-qwen38-flash-next-nvfp4` (119 GB, 09-01), `lordhansolo`/`nvidia` NVFP4 | ARC-3 pruned view; NVFP4 is native on Blackwell only | | | | | not for 4x L4 |

### 2b. Engines and runtimes

| # | Asset (kind, ref, version) | Content | Files / size | Python / CUDA / torch ABI | Fit with our env [M] | Licence | Updated | Notes |
|---|---|---|---|---|---|---|---|---|
| E1 | Dataset `kibuna/qw-runtime-e` v1 | tabbyAPI source (pyproject 13,400 B; `e086a65` per MINER_ENGINE) + 83 wheels: exllamav3 `1.6.3+cu128.torch2.11.0` cp313 (= GitHub release asset, 155,379,553 B), torch `2.11.0+cu128` cp313, triton 3.6.0, NVIDIA cu12.8 libs, fastapi/pydantic/uvicorn | 256 files, 4.16 GB | **cp313** (18 cp313 wheels), max manylinux 2.31; exllamav3 built on ubuntu-22.04 [V `../integration/raw/exl3_build.yml` line 50] | needs a CPython 3.13 interpreter (not included); driver OK; glibc OK | Other (tabbyAPI LICENSE 34,523 B = AGPL-3.0 by size [U]; exllamav3 MIT) | 10-19 17:38 | 33 dl. No `flash-linear-attention` wheel, but fla is vendored in exllamav3 [V]. Lacks the 1.6.4/1.6.5 fixes (see MINER_ENGINE P1) |
| E2 | Dataset `nisshokuitsuki/qwen-merlin-h95-wheels` v1 | vLLM `0.30.0+merlin252.sm89`: Merlin 2.5.2 patch series, 2 extensions rebuilt for sm89, sm89 admitted to the FP8 QSA KV reader. Plus torch 2.13.0 (cu130), triton 3.7.1, flashinfer 0.6.18.post1 with AOT sm89 sampling/norm `.so`, transformers 5.18.0, compressed-tensors 0.17.0, LICENSE/NOTICE-merlin | 202 files (197 wheels), 3.82 GB | cp312, max manylinux 2.34 (vLLM wheel `manylinux_2_34`) | **fits** our CPython 3.12.15, glibc 2.35 and driver 580 | Other (Merlin is Apache-2.0 [V GitHub]) | 10-14 10:24 | 495 dl (#10, also #42 / #48). The vLLM wheel file name has lost its `+` (`vllm-0.30.0merlin252.sm89-...whl`); rename to `0.30.0+merlin252.sm89` before pip [V name; M]. `gpu_tested: false` in the manifest, but see E3 |
| E3 | Dataset `gravity20/qwen38-flash-next-merlin-compile-cache` v2 | vLLM torch.compile + FlashInfer JIT + Triton caches for E2 + W5/W6. Keys: torch 2.13 cu130, PP2 x TP2, max_num_seqs 8, max_len 262,144, max_batched 1,024, model path `/tmp/fn-merlin`, two P2P variants | 6 files, 0.85 GB | tied to E2 | reusable only with that exact config | Other | 10-19 03:47 | VERIFY.txt (Vast 4x L4, 10-18): wiped-machine boot "NO RECOMPILE ... up in 90.1 s, KV 516,798", against a cold boot of 250.5 s [V file; claim U]. 107 dl (#42 codjjj) |
| E4 | Dataset `jsday96/vllm-0-32-0` v2 | stock vLLM 0.32.0, torch 2.13.0 cu130, flashinfer 0.7.0.post1 + `jit_cache_sm89` (names lost their `+`; the README gives the rename), transformers 5.19.0, `ple_rowsubset` plugin | 203 files, 4.05 GB | cp312, manylinux 2.34 | fits | Apache 2.0 | 10-23 01:18 | 443 dl; "Validated ... on an RTX 5090, not an L4" [V README] |
| E5 | Dataset `eneskulak/vllm031-cp312-wheelhouse` v2 | stock vLLM 0.31.0, torch 2.13.0, flashinfer 0.7.0.post1 + cubin (1.57 GB) + jit sm89 | 207 files, 5.62 GB | cp312, manylinux 2.34 | fits | Other | 10-09 22:27 | 337 dl (#23 Enes Kulak) |
| E6 | Dataset `konstantinboyko/vllm-0-31-0-py12-torch-2-13-0-cu13-0` v1 (also 0.28 / 0.29 / 0.30 sets) | stock vLLM 0.31.0 + torch `2.13.0+cu130`, **no flashinfer** (separate `konstantinboyko/flashinfer-python-0-7-0-post1`, 2.81 GB) | 170 files, 1.59 GB | cp312 | fits | Apache 2.0 | 10-05 | 1 dl (the 0.29 set has 420) |
| E7 | Dataset `aihelpme/kcc-vllm0310-wheelhouse` v1 (+ `kcc-vllm0300-wheelhouse`, `kcc-gear-l4`) | stock vLLM 0.31.0, torch 2.13.0, flashinfer jit caches for 6 archs | 209 files, 6.76 GB | mostly **cp313** (53 cp313, 3 cp312) | needs 3.13 | Other | 10-13 | 29 dl |
| E8 | Dataset `hieunguyenduy63/vllm-wheel-0-31` v1 | vLLM `0.31.0+cu129`, torch `2.13.0+cu129` | 197 files, 5.52 GB | cp313 | needs 3.13 | MIT tag | 10-17 | 2 dl |
| E9 | Dataset `foysalemonshanto/sglang-0-5-21-cu13-wheelhouse` v2 | SGLang 0.5.21 (manylinux_2_34), sglang_kernel 0.4.7, torch 2.13.0, flashinfer 0.6.18 + jit cache cu130 | 227 files, 5.03 GB | cp312 | fits | Other | 10-15 | 122 dl; sgl_kernel GPU import untested (10-24 BUILD_PROBE) |
| E10 | Dataset `dfranzen/pennyroyal-v253` v1 | SGLang 0.5.19 "Pennyroyal" fork v2.5.3 + 5 patches (Mamba prefix-cache retention and others), sglang_kernel `0.4.6.post1+cu130`, torch `2.13.0+cu130`, flashinfer 0.6.17 + jit cache | 211 files, 6.70 GB | cp312, manylinux 2.34 | ABI fits; built for RTX PRO 6000, sm89 kernels U | Unknown | 09-29 | 177 k, 52,377 dl (ARC-3 M2 stack) |
| E11 | Dataset `quarkliu/qwen38-llama-sm89-archive` v1 | llama.cpp "f20f944" (not a ggml-org/llama.cpp commit per the GitHub API: a fork or other ref [U]) `llama-server` + libggml 0.25.3; bundles libcublas/cudart 12 | 2 files, 0.66 GB (1.12 GB unpacked, 32 entries) | sm89 binary, CUDA 12 bundled | fits (binary) | Unknown (llama.cpp is MIT) | 10-03 | 76 dl (a rank-14-team member per `../../quant/QUANT_PLAN.md`) |
| E12 | Dataset `gamesbond01/llama-cpp-cuda-mtp-build` v2 | `llama-server` + libs with MTP; no CUDA runtime bundled; GPU arch not stated | 10 files, 65 MB | binary | U | Unknown (README: MIT) | 09-28 | 14 dl |
| E13 | Datasets `foysalemonshanto/vllm-0-30-0-runtime` v1 (8.07 GB) and `cosmicbe/vllm-v0-32-0-image` v1 (9.21 GB + static proot) | OCI container layers of vLLM 0.30 / 0.32 | | image | needs an in-notebook unpacker or proot [U] | Apache 2.0 / Other | 09-26 / 10-24 | not attractive |

### 2c. 27B assets and interpreters

| # | Asset (kind, ref, version) | Content | Size | Licence | Updated | Notes |
|---|---|---|---|---|---|---|
| Q1 | Model `mikedan7/qwen3-8-27b-fp8-official` PyTorch/hf-fp8 v1 (**ours**) | Qwen/Qwen3.8-27B-FP8 @017b9c7a, byte-for-byte | 82 files, 30.89 GB | Apache 2.0 | 08-22 | 32,721 dl |
| Q2 | Model `nisshokuitsuki/qwen3-8-27b-fp8` transformers/fp8 v1 | HF-format copy of the same FP8 weights, resharded into 8 `model-0000N` shards | 20 files, 30.89 GB | Apache 2.0 | 10-04 | #10's copy |
| Q3 | Model `nisshokuitsuki/qwen3-8-27b-dflash2` v1; same weights in Model `dangkhoa2016/z-lab-qwen3-8-27b-dflash2` v1 | z-lab DFlash2 drafter @50307d4c (`model.safetensors` 3,848,817,896 B in both) | 3.85 GB | Apache 2.0 | 10-04 / 08-23 | 14 / 3,675 dl |
| Q4 | Model `nisshokuitsuki/qwen3-8-27b-dspark` v1 | RedHatAI DSpark drafter, ships `config.py` (remote code) | 3.98 GB | Apache 2.0 | 10-04 | 25 dl |
| Q5 | Model `nisshokuitsuki/flashinfer-jit-cache` other/cu129 v1 | `flashinfer_jit_cache-0.6.18.post1+cu129` wheel stored as `.bin` | 1.02 GB | Apache 2.0 | 10-02 | cu129, while E2 is cu130; whether it loads is U. E2 already carries AOT sm89 kernels |
| Q6 | Dataset `kibuna/qwen38-27b-fp8-rowwise` v1 | row-wise FP8. `conversion.json`: converted on CPU from **Qwen/Qwen3.8-27B BF16 @1d4bf0f2** (= HF main sha), 407 tensors. The README is Qwen's block-FP8 card | 83 files, 30.90 GB | Apache 2.0 | 10-17 | 77 dl. QUANT_PLAN's "official FP8 files converted" is wrong on the source [V `../../forum2/kaggle_assets/kibuna/dl_rowwise/conversion.json`] |
| Q7 | Dataset `kibuna/qwen38-27b-gptq-int4` v1 | = sokada4 GPTQ g128 (QUANT_PLAN) | 19.58 GB | Apache 2.0 | 10-15 | 56 dl |
| Q8 | Model `nischaydnk/qwen38-27b-dflash2-fp8` | (was public on 10-24) | | | | **GetModel 403 now: not attachable** [V] |
| P1 | Model `nisshokuitsuki/cpython-312-standalone` other/standalone v3 | python-build-standalone CPython 3.12.15, install_only | 122.8 MB | Apache 2.0 tag | 10-02 | same minor as ours |
| P2 | Dataset `zbigniewkirchner/gemma-4-agent-local-eval-pythons` v1 | python-build-standalone **CPython 3.13.16** and 3.12.15 install_only (`.tgz.bin`, 75.8 / 67.0 MB) + 13 cp312 wheels | 0.16 GB | Other (PSF) | 10-21 | 139 dl. **The only public 3.13 interpreter found**; needed for E1 / E7 / E8 |
| P3 | Dataset `destinyfire1/arc3-cpython312-runtime` v1 | CPython 3.12.14 | 107 MB | Other | 10-08 | alternative |

### 2d. HF / GitHub only (no Kaggle mirror found)

- exllamav3 1.6.4 (10-20) and 1.6.5 (10-25) wheels: cp312 / cp313 for cu128 torch 2.8-2.11 and cu132 torch 2.11-2.13,
  e.g. `exllamav3-1.6.5+cu128.torch2.11.0-cp312` (160,854,131 B) [V `../integration/raw/exl3_releases.json`].
- Other turboderp EXL3 branches [V `raw/hf2/tree_turboderp_*`]:

  | Branch | Non-n-gram GB | n-gram GB | Note |
  |---|---|---|---|
  | 1.66 bpw h4 ng3 | 30.4 | 19.8 | |
  | 2.05 bpw h4 ng4 | 36.6 | 26.2 | |
  | 2.18 bpw h6 ng8 | 38.9 | 51.8 | |
  | 2.68 bpw h6 ng8 | 46.6 | 51.8 | re-uploaded 10-19 |
  | 3.18 bpw h6 ng8 | 54.6 | 51.8 | |

- `doth4580/Qwen3.8-Flash-Next-EXL3-4.05bpw` (10-27, 108.4 GB; for the veloGB10 engine).
- Merlin 2.5.3 (10-12, source bundle only).
- Merlin 3.0.0 wheel (`vllm-0.32.0+merlin.7002f56537-cp313`, 227 MB; needs glibc >= 2.38).
- `halt95/Qwen3.8-27B-W4A16-Merlin` (17.05 GB, Apache-2.0).
- incoai Flash-Next DFlash2 is mirrored (W12).

---------------------------------------------------------------------------------------------------------------------

## 3. Minimal asset set per candidate path

Throughput ratios are from `../miner-engine/MINER_ENGINE.md`, against our 391 tok/s baseline. They are [M], unmeasured.

**PA. Flash-Next EXL3 3.05 bpw on exllamav3 1.6.3 + tabbyAPI (kibuna's stack)**
- Ratio: p50 1.04 calibrated, 1.40 raw. The only path with real upside.
- **Minimal set:** W1 `kibuna/qw-mirror-d` + E1 `kibuna/qw-runtime-e` + P2 `zbigniewkirchner/gemma-4-agent-local-eval-pythons`.
  That is **89.5 GB**, all public today.
- Install:
  1. untar CPython 3.13.16;
  2. make a venv;
  3. `pip install --no-index --find-links .../wheels` (exllamav3, torch 2.11 cu128, tabby deps);
  4. run tabbyAPI from the source tree;
  5. hold the n-gram table in RAM (`ngram_ram: true`; 32.6 GB of 135.8 GiB).
- Our py3.12 venv cannot be reused.
- **Gaps:**
  - 1.6.3 lacks the 1.6.4/1.6.5 TP/shmem, scheduling and prompt-cache fixes;
  - open #474 (TP + MTP + concurrent long context kills all TP workers).
  - Getting 1.6.5 onto Kaggle means Eesh's own asset built by an internet-on CPU kernel (section 0.9): the cp312 cu128
    torch 2.11 wheel plus torch 2.11 cp312 deps.
  - v7.3's inline thinking budget does not exist on tabby's `/v1/completions`. v7 needs small client changes
    (MINER_ENGINE section 3).
- **Optional:** W12 DFlash2 drafter (compatibility U).

**PB. Flash-Next GGUF on llama.cpp** (NO-GO: 0.31-0.47x)
- Either W3 (IQ3_S, complete, 83.62 GB), or W2 + W4's shard 2 symlinked as `weights-c-00002-of-00002.gguf`
  (75.84 GB used, 113.5 GB attached).
- Plus E11 (0.66 GB).
- The upstream shard-2 sha256 is the same across quants [V]; the Kaggle copies' hashes are unverified.

**PC. Flash-Next W4A16 on Merlin 2.5.2 / vLLM 0.30 sm89 (the #42 / #48 path)**
- Ratio: 0.87-1.18x; pool ~517K at 8 seqs.
- **Minimal set:** E2 + our CPython 3.12.15 (or P1) + W5 + W6. That is **127.6 GB**, plus 0.85 GB for E3 only if
  codjjj's exact config (PP2 x TP2, 8 seqs, 262K, `/tmp/fn-merlin`) is copied.
- Gotchas:
  - rename the vLLM wheel to restore its `+`;
  - symlink W5 and W6 into one directory (the index points at `model-plefp8-*`);
  - about 48 GiB of FP8 PLE in host RAM;
  - Merlin's L4 profile caps at 8 seqs.

**PD. Flash-Next on stock vLLM 0.32**
- **Minimal set:** E4 + our CPython 3.12.15 + W7 (124.83 GB). That is **~128.9 GB**.
- MTP needs W8 (+4.16 GB), because the W7 mirror removed albucino's bundled MTP. How stock vLLM consumes a separate
  MTP drafter is U.
- Alternative: the W5 + W6 pair, which already contains the MTP routed experts; stock-vLLM loadability U.
- PLE forces PP = 1, so TP4 only.
- Avoid the BF16-PLE builds (W9, W10, W11): about 95 GiB of host RAM [M].

**PE. Faster 27B: Merlin 2.5.2 + 27B FP8 (+ drafter) (the #10 path)**
- Ratio: 0.93-1.15x.
- **Minimal set:** E2 + our CPython 3.12.15 + Q1 (ours). That is **34.7 GB**.
- Q3 or Q4 adds about 4 GB. Our L4 measurement makes DFlash2 0.85-0.93x of MTP-2, so the drafters are optional and
  probably negative.

**PF. Faster 27B on stock vLLM 0.31 / 0.32**
- **Minimal set:** E4 or E5 + our CPython 3.12.15 + Q1. That is **~35-37 GB**.
- Q6 (row-wise FP8) adds 30.9 GB for the CUTLASS row-wise FP8 test in QUANT_PLAN.

**PG. SGLang 0.5.21**
- **Minimal set:** E9 + our CPython 3.12.15 + Q1 or W7. Untested on L4; no sm89 evidence.

---------------------------------------------------------------------------------------------------------------------

## 4. Corrections to earlier notes

- **forum2 1.2 / 7.3 / 7.4:** `qw-mirror-d` is turboderp's 3.05bpw_h5_ng5 branch exactly. doth4580 is a repack
  (config patched + vision tower); the shard bytes match both.
- **forum2 7.5 and the MINER_ENGINE P3 heading:** the Kaggle-usable Merlin is 2.5.2 on vLLM **0.30**. The vLLM 0.32
  Merlin 3.0.0 has no Kaggle-compatible wheel.
- **Merlin wheelhouse "gpu_tested false":** codjjj's cache VERIFY shows this build booted on a Vast 4x L4 (author claim).
- **QUANT_PLAN:** kibuna's row-wise FP8 was converted from BF16 @1d4bf0f2, not from the official FP8 files.
- **`nischaydnk/qwen38-27b-dflash2-fp8`** (listed in the 10-24 extract) is no longer public.

## 5. Files

- `MINER_ASSETS.md` (this file).
- `raw/listing_summary.txt`: per-listing file count, bytes, ABI tags, key versions.
- `raw/r2/`:
  - `owner_ds_versions.json` (versions, licences, privacy for 28 owners);
  - `fresh_search_since1024.json`;
  - `models_recheck.json`;
  - `dsfiles_*` / `dsmeta_*` / `getmodel_*` / `mdfiles_*`;
  - `files/` (7 small text files);
  - `pulled/gravity20_dl_g1/`;
  - `exl3_v163_gated_delta_rule.py`.
- `raw/hf2/`:
  - `hf_summary.txt`, `info_*`, `refs_*`, `tree_*`, `commits.json`;
  - `exl3_305_three_way_compare.txt`;
  - `search_*` (HF quant searches).
- `scripts/`: `harvest.py`, `hf_meta.py`, `hf_tree.py`, `owner_ds_versions.py`, `fresh_search.py`,
  `recheck_models.py`, `listing_summary.py`.
