# EXP-Q: quantized Qwen3.8-27B on Kaggle 4x L4 (research + rental plan), 2026-10-27

Scope: read-only research (HF API, vLLM v0.27.1 source, our logs, Kaggle listings, forum dumps) plus a 1-2 h test
plan for tomorrow's 4x L4 rental. No Kaggle writes, no submissions, nothing rented. Labels: **[V]** read in a file,
log, source or API response; **[M]** my model or estimate; **[U]** someone else's unverified claim.

Kit for the rental (scp the whole folder to `/workspace/kit`): `work_2026-10-27/quant/kit/`
(`setup.sh`, `serve_arm.sh`, `bench_multi.py`, `fidelity.py`, `tune_fp8_l4.py`, `tok_gate.py`, `g2c.py`, `bench.py`, `qwen_phase.py` (v7),
eval2 challenges + solutions, `g2c_traces.jsonl`, `g2c_replay.jsonl`, `g2c_targets.json` (the 48 G2c keys; the
10-07 copy of that file was empty)). `bench_multi.py`, `fidelity.py` and the merge step of `tune_fp8_l4.py` were
smoke-tested here against fake vLLM / llama.cpp servers (and `tok_gate.py` on a toy tokenizer); nothing has touched a GPU yet.
vLLM v0.27.1 source excerpts used below: `work_2026-10-27/quant/vllm_src/`. Raw listings: `work_2026-10-27/quant/raw/`.

---------------------------------------------------------------------------------------------------------------

## 0. Bottom line (ranked)

**New finding first [V]:** our FP8 server does not run a tuned GEMM on L4. The v5 Kaggle log
(`work_2026-10-23/v4b_v5_commit/vllm_server.log`) says `Selected TritonFp8BlockScaledMMKernel for Fp8LinearMethod`
and then, for all five GEMM shapes, `Using default W8A8 Block FP8 kernel config. Performance might be sub-optimal!
Config file not found at .../configs/N=4096,K=5120,device_name=NVIDIA_L4,...`. vLLM 0.27.1 ships no L4 configs
(it has L40S/L20/H100/... only), CUTLASS block-FP8 needs SM90 (`cutlass_scaled_mm_supports_block_fp8`: cap >= 90),
and FP8 Marlin is disabled on SM >= 89 unless `VLLM_TEST_FORCE_FP8_MARLIN=1`. The default Triton config is
BLOCK_M 64 / BLOCK_N 128 / BLOCK_K 128 / 4 warps / 2 stages for every M.

| Rank | Option | What changes | Expected effect [M] | Accuracy risk | Kaggle cost |
|---|---|---|---|---|---|
| 1 | **A3: FP8 + L4-tuned Triton block-FP8 configs** | 5 small JSON files from vLLM's own tuner (`kit/tune_fp8_l4.py`, ~15-25 min on the rental) copied into the venv's `quantization/utils/configs/` | +4-12% tok/s at our 24 x 32K point | none (same weights; tile order only) | embed 5 JSONs in the notebook |
| 2 | **B: RedHatAI/Qwen3.8-27B-INT4** (W4A16 g128 sym, GPTQ + AWQ smoothing, calibrated FP8 KV scales, BF16 MTP) | Marlin W4A16; weights 7.1 -> ~4.3 GiB/GPU | KV pool 1.23M -> ~1.52M tokens (+23%); +8-17% tok/s at 24 x 32K, +15-30% where FP8 preempts (>= 52K contexts or > 24 streams) | published recovery vs BF16: GPQA-D 98.5%, AIME25 98.7%, MATH-500 99.5%, MMLU-Pro 98.8% | no Kaggle mirror: our own ~19.5 GB dataset upload (Eesh) |
| 3 | **C: cyankiwi/Qwen3.8-27B-AWQ-INT4** (W4A16 asym g32) | as B; zero-point Marlin path | KV ~1.48M (+20%); a few % slower than B [M] | no published evals; smaller groups usually help | **already on Kaggle** (`jamalsaeedi/qwen3-8-27b-awq-int4`, `jsday96/qwen3-8-27b-awq`); tokenizer files identical to official |
| 4 | D: sokada4/Qwen3.8-27B-GPTQ-Int4 | GPTQ g128 sym | like B | no evals; author ran it on vLLM 0.26 TP2 + MTP | on Kaggle as `kibuna/qwen38-27b-gptq-int4` (byte-identical shard sizes) |
| 5 | A2: FP8 + `VLLM_TEST_FORCE_FP8_MARLIN=1` | Marlin W8A16 instead of untuned Triton W8A8 | unknown, -5..+15% | none (activations stay BF16) | one env var |
| 6 | llama.cpp, 4 x 1-GPU Q4_K_M replicas | different engine + client | per stream 17-22 tok/s, but only ~2-3 slots of 61K per L4 -> ~180-260 tok/s aggregate at 12 streams (vs 340-400 today) | Q4_K_M ~ W4 class | runtime + GGUF exist on Kaggle; client rewrite |

Not recommended: `pearsonkyle/Qwen3.8-27B-GPTQ-W4A16` (Kaggle `josephayanda/qwen3-8-27b-gptq-w4a16`; it quantizes
the GDN gates `in_proj_a/b`, which vLLM only replicates for AWQ/GPTQ/INC configs, so at TP4 the compressed-tensors
`in_proj_ba` has 24 columns per rank and cannot use Marlin; it was built for TP1 on RTX PRO 6000); NVFP4 builds (on
SM89 they become Marlin FP4-W4A16 + FP8 layers, with less KV gain than INT4 and no Kaggle 27B mirror we can verify);
INT8 W8A8/W8A16 (no KV gain over FP8); anything 3-bit (W3 costs -4 to -14 points on AIME in the literature, sec. 4).

Expected value [M]: Qwen's phase added about +6.4 LB points (v5 34.44 vs NVARC-only 28.06) from ~94 outputs.
+15-20% Qwen tokens might add +0.5..+1.0; a 3-8% relative accuracy loss from INT4 on ARC (harder than AIME,
long traces) might cost -0.2..-0.5. Net INT4 ~ +0.1..+0.7, inside one draw's noise. A3 has no accuracy cost, so
it is the first thing to ship if it measures >= +5%.

**Decision rule for tomorrow** (details in 6.8): ship A3 if P1 >= +5% vs A. Ship INT4 (B or C) only if it beats the
best FP8 variant (A or A3) by >= +10% at P1 **and** >= +15% at P2, with MTP acceptance >= 0.70, zero garbage, and the
fidelity gate passing. Otherwise stay on FP8.

**The competitor's claim [U]** (17-34 tok/s per stream, KV 96% -> 30-60%, zero preemption, +35%): per-stream 17-34
fits INT4 TP4 at <= 24 streams or llama.cpp with MTP at 1-4 slots per GPU. INT4 alone gives at most ~23% more KV
pool, i.e. 96% -> ~78%, not 30-60%. Halving KV use needs FP8 KV instead of BF16 KV (which we already have) or
fewer/shorter streams. +35% is plausible only from a KV-starved baseline that was preempting (sec. 3.5).

---------------------------------------------------------------------------------------------------------------

## 1. Q1: which quantized Qwen3.8-27B builds exist (HF + Kaggle)

**Official [V]:** the Qwen org has no INT4/AWQ/GPTQ build of 3.8-27B: `Qwen/Qwen3.8-27B` (BF16, @1d4bf0f2,
55.59 GB), `Qwen/Qwen3.8-27B-FP8` (@017b9c7a, 30.89 GB incl. vision), Flash-Next (+FP8), 2.4T-A95B (+FP8).
Everything else is community or vendor (RedHatAI, NVIDIA, AMD, Intel, unsloth, ggml-org). All checked repos are
Apache-2.0. Architecture `Qwen3_5ForConditionalGeneration` / llama.cpp `qwen35`.

### 1a. vLLM-loadable checkpoints (sizes = HF file totals incl. the ~0.92 GB vision tower)

| HF repo @ revision (date) | Format -> vLLM 0.27.1 kernel on SM89 | Size | MTP head | GDN `in_proj_a/b` | Calibration / evals | Kaggle mirror |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3.8-27B-FP8` @017b9c7af6b5 (08-14) | fp8 block 128x128, dynamic act -> TritonFp8BlockScaledMM (untuned on L4) | 30.89 GB | FP8 (+BF16 fc) | BF16 | official | many, e.g. `mikedan7/qwen3-8-27b-fp8-official` (ours) |
| `RedHatAI/Qwen3.8-27B-INT4` @91bd022d5b49 (09-28) | compressed-tensors W4A16 int4 sym g128, actorder static, AWQ smoothing + GPTQ; `kv_cache_scheme` FP8 static per-tensor (k/v scales in ckpt) -> Marlin | 19.47 GB (model.safetensors 18.60 + model_mtp.safetensors 0.85) | BF16, ignore `re:^mtp.*` | BF16 (ignored) | 512 perfectblend x 4K; recovery table in sec. 4 | none found |
| `cyankiwi/Qwen3.8-27B-AWQ-INT4` @e3a700906e6a (weights 08-15 @63768c10; MTP-ignore fix 09-11 @6e134bae) | compressed-tensors W4A16 int4 **asym** g32 -> Marlin uint4 + zero points | 21.04 GB (5 shards) | BF16, explicit ignore incl. fused names | BF16; layer-0 out_proj BF16 | `cyankiwi/calibration-medium`; no evals | **yes** (below) |
| `sokada4/Qwen3.8-27B-GPTQ-Int4` @2232b67a2ef5 (08-15) | GPTQ v1 int4 sym g128, desc_act false (GPTQModel 7.3.4) -> AutoGPTQ + Marlin | 19.58 GB | BF16 (not in quant list; vLLM finds it by safetensors dtype scan) | BF16 | c4 + code, 256 x 4K; no accuracy evals; vLLM 0.26 TP2 + MTP: 74.8% acceptance (k=1), 64.6 tok/s c1 / 154 tok/s c8 on 2x3090 | **yes** (`kibuna/...`) |
| `pearsonkyle/Qwen3.8-27B-GPTQ-W4A16` @4e2c2d8f592d (09-03) | CT W4A16 sym g128, 32K calibration | 19.45 GB | BF16 (`re:.*mtp.*`) | **quantized** (TP4 problem, see 2) | KLD vs BF16 0.002-0.02; 1.71x decode at 71.2% MTP acceptance (k=3) [U] | yes (`josephayanda/qwen3-8-27b-gptq-w4a16`), avoid |
| `Vishva007/Qwen3.8-27B-W4A16-AutoRound-GPTQ` @1b9d56b428 | GPTQ int4 sym g64 (AutoRound 0.15) | 20.05 GB | BF16 | BF16 | none | no |
| `abhishekchohan/Qwen3.8-27B-GPTQ-INT4-FP8KV` @0df6f780a4 (10-09) | CT W4A16 asym g32 GPTQ + calibrated FP8 KV, 262K-token calibration | 20.99 GB | BF16 | BF16 | 10-task average recovery 100.4% (8K generation cap) [U] | no |
| `nvidia/Qwen3.8-27B-NVFP4` @482ca0f383 | ModelOpt mixed: NVFP4 MLP + FP8 attention/GDN -> Marlin FP4 + CUTLASS FP8 on SM89 | 21.95 GB | BF16 (`mtp*` excluded) | n/a | n/a | no verified mirror |
| `RedHatAI/Qwen3.8-27B-NVFP4` @2889ddeeda | CT mixed NVFP4 MLP / FP8 attention + last 8 MLPs, FP8 KV scales | 24.71 GB | BF16 | BF16 | AIME25 98.3%, GPQA-D 99.6%, SWE-Bench 99.0% | no |
| `lued/Qwen3.8-27B-INT8-W8A16-MTP` @7c12373712 | CT int8 sym g128 W8A16 | 31.64 GB | BF16 | BF16 | mean KLD vs BF16 0.0009, top-1 99.36% (official FP8: 0.0044, 98.53%) [U] | no |
| `Freaksterz/Qwen3.8-27B-SmoothQuant-W8A8-INT8` @2df4e3b00d | CT W8A8 int8 -> CUTLASS int8 | 31.27 GB | BF16 | BF16 | none | probably `helltester2/qwen3.8-27b-smoothquant-w8a8-int8` (model) |

### 1b. Kaggle mirrors usable offline [V `kaggle datasets list/files`, `kaggle models list`, 10-27]
Kaggle's listed size is the compressed size; file sizes are the real ones.

| Kaggle ref | Contents (verified) | Notes |
|---|---|---|
| `jamalsaeedi/qwen3-8-27b-awq-int4` (dataset, 10-15, Apache-2.0, 83 dl) | cyankiwi AWQ, 5 shards with exactly HF's sizes, config.json 21,007 B (= post-09-11 fix), `manifest.sha256` | "Unmodified mirror of cyankiwi/Qwen3.8-27B-AWQ-INT4" |
| `jsday96/qwen3-8-27b-awq` (dataset, 09-22, 127 dl) | same 5 shard sizes and config size | no manifest |
| `surajkumarramagirii/qwen38-27b-awq` (dataset, 10-11) | 18.59 GB compressed, same size as the two above | not listed file-by-file |
| `kibuna/qwen38-27b-gptq-int4` (dataset "Qwen-family weights mirror A", 10-15, rank-33 team) | shard sizes 3,516,829,256 / 4,276,744,040 / 4,260,057,672 / 4,284,981,464 / 3,220,838,576 = sokada4 @2232b67 exactly; `quantize_config.json`, `sha256.json`, sokada4's re-saved tokenizer.json (19,989,325 B) | GPTQ g128; serve with `--tokenizer` = official |
| `kibuna/qwen38-27b-fp8-rowwise` ("mirror B", 10-17) | official FP8 layer files converted (`conversion.json`, `.sft_revision`), each layers-N file +199 KB | probably row-wise FP8 scales -> CUTLASS FP8 on SM89 [M]; unverified |
| `josephayanda/qwen3-8-27b-gptq-w4a16` (model PyTorch/default v2) | pearsonkyle @4e2c2d8f | avoid at TP4 |
| `nguyenminhtric/qwen3-8-27b-gptq-int4` (model Transformers/gptq-int4 v1, 09-15) | file list not retrievable via CLI | unknown source |
| `teupaikakakakak/qwen38-int8-a` + `-b` (10-15) | W8A8 (8 shards + `VLLM_LOAD.json`) + a 3.8 GB `drafter/` | unknown source |
| `quarkliu/qwen38-27b-q4km-20261003` (dataset, 10-03, Apache-2.0, 155 dl, **rank-14 team**) | `model.gguf` 16,810,714,912 B + provenance.json + payload-manifest.json | "quantized to Q4_K_M with calibration from public ARC training only" (an ARC imatrix); same size class as lmstudio's Q4_K_M (16,810,714,336 B), so most likely the same tensor mix incl. the MTP block [M] |
| `quarkliu/qwen38-llama-sm89-archive` (10-03, 72 dl) | `qwen38_llama_sm89_runtime.tar.zst` 655 MB | "offline llama.cpp f20f944 runtime built for NVIDIA L4 (sm89), including shared libraries" (third-party binary) |
| `vaibhavpatel/llamacpp-inkling-cuda-sm89` (08-15) | llama-server/-cli/-bench, static, commit 368b24c (08-12), CUDA 12.5.82, sm89, FA_ALL_QUANTS | third-party binary |
| `mikelou1/llama-cpp-python-cu124` (06-26, **rank-12 team**) | llama_cpp_python 0.3.31 wheel (1.83 GB) | probably predates Qwen3.8 MTP support |
| `soltmaks/qwen38-27b-ud-q4-k-m-gguf`, `happytimez/qwen3-8-27b-gguf` | unsloth UD-Q4_K_M 16,464,440,224 B | |
| `ugvfpdcuwfnh/qwen3-8-27b-ud-q4-k-xl` (model), `ugvfpdcuwfnh/qwen3-8-27b-ud-q5-k-m`, `professorice/qwen3-8-27b-gguf` (Q5_K_M), `tecepeipe/qwen3-8-27b-q4-k-m`, `andregcastro/qwen3-8-27b-ud-iq3-s` | unsloth / other GGUFs | |

Top-band usage [V owner_assets.json]: rank 12 (mikelou1) owns the llama-cpp-python wheel; rank 14 (Sakayori Lab /
quarkliu) owns the sm89 llama.cpp runtime + ARC-imatrix Q4_K_M; rank 33 (kibuna) owns the GPTQ-int4 and FP8
row-wise mirrors; rank 28 (Daniel Franzen) and others hold Qwen3.8-Flash-Next W4A16 AutoRound copies (a different,
MoE model; not studied here). Their notebooks are private; forum posts only say "I just run as many attempts as I
can until 12h budget" (quarkliu, 749415).

### 1c. GGUF builds on HF [V HF tree API + GGUF header parse of the first 24 MB]

| Repo @ rev | File | Bytes | Notes |
|---|---|---|---|
| `lmstudio-community/Qwen3.8-27B-GGUF` @5a7da681 | Q4_K_M | 16,810,714,336 (sha256 e00082f7...) | no imatrix; 65 blocks: blk.64 = MTP (`nextn.*`, Q4_K/Q6_K); `ssm_alpha/beta` Q4_K; output Q6_K |
| `unsloth/Qwen3.8-27B-GGUF` @4ca72078 | UD-Q4_K_M / UD-Q4_K_XL / UD-IQ4_XS / UD-Q5_K_M | 16,464,440,224 / 17,559,178,144 / 14,252,845,984 / 19,771,509,664 | unsloth imatrix; MTP blk.64 kept at Q6_K/Q8_0; also a separate `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` |
| `ggml-org/Qwen3.8-27B-GGUF` @a316ea52 | Q4_K_M 18.97 GB, Q8_0 | | MTP shipped as separate `mtp-*.gguf` |
| `bartowski/Qwen3.8-27B-GGUF` @87410e7b | Q4_K_M 17.44 GB, IQ4_XS 15.48 GB, ... | | imatrix |
| `byteshape/Qwen3.8-27B-GGUF` @3fdfbd9b | IQ4_XS-3.84bpw 13.08 GB | | MTP embedded |
| `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` | IQ2_XS..IQ3_S | 8.4-11.8 GB | the best published evals (sec. 4) |

---------------------------------------------------------------------------------------------------------------

## 2. Q2: vLLM 0.27.1 support on SM89 for this hybrid (source-level) [V]

Files are in `work_2026-10-27/quant/vllm_src/` (fetched from tag v0.27.1).

1. **Kernel choice for W4A16** (`kernels_linear___init__.py`, `_POSSIBLE_KERNELS[CUDA]`): CutlassW4A8 (SM90),
   Machete (SM90), AllSpark, **Marlin**, Conch, Exllama, TritonW4A16, Humming. On SM89 Marlin wins. Marlin supports
   uint4b8 (GPTQ sym) and uint4 + runtime zero points (AWQ/asym), group sizes -1/32/64/128, min thread N 64 / K 128
   (`marlin_utils.py`). The log line to look for: `Using MarlinLinearKernel for CompressedTensorsWNA16` /
   `... for AutoGPTQLinearMethod`.
2. **Per-rank shapes at TP4 all pass Marlin's checks**: GDN in_proj_qkvz N=4096, out_proj K=1536, attention qkv
   N=3584, o_proj K=1536, gate_up N=8704, down K=4352 (all % 64 / % 128 and divisible by g32/g128).
   `actorder: static` (RedHat, pearsonkyle) means no g_idx at runtime; `desc_act: false` (sokada4) likewise.
3. **GDN gates**: `qwen_gdn_linear_attn.maybe_disable_tp` replicates `in_proj_ba` only for AWQ/GPTQ/INC configs
   (Marlin needs >= 64 columns; 2 x 48 heads / 4 ranks = 24). A **compressed-tensors** checkpoint that quantizes
   `in_proj_a/b` (pearsonkyle) stays TP-sharded, cannot use Marlin, and falls through to a slower kernel or fails.
   RedHat, cyankiwi, sokada4, Vishva007, abhishekchohan keep them BF16.
4. **MTP with a quantized target**: `qwen3_5_mtp.py` builds the drafter's layers with the target's quant config
   (special cases only for ModelOpt FP4 `mtp.fc` and GPTQ `dynamic` "-:...mtp" rules). It works when the checkpoint
   excludes MTP: RedHat `ignore: re:^mtp.*`; cyankiwi lists `mtp.fc`, `mtp.layers.0.*` incl. fused
   `gate_up_proj`/`qkv_proj`; GPTQ (sokada4) via `AutoGPTQConfig.maybe_update_config`, which scans safetensors
   dtypes, so BF16 MTP layers resolve to `UnquantizedLinearMethod`. Issue **#52480** (open: drafter shape mismatch at
   TP >= 2) is the case where MTP is NOT excluded (a ModelOpt NVFP4 finetune); the maintainer confirmed loading works
   with the exclusions. Issue **#53887** (open, PR #54201): the drafter temporarily allocates its own embedding and
   LM head (2 x 0.59 GiB per GPU at TP4) before sharing them: load-time peak only; reported with RedHat INT4 on a
   single 24 GB 3090.
5. **FP8 KV with W4A16**: independent of weight quant; TRITON_ATTN FP8 KV as today. RedHat ships calibrated static
   per-tensor k/v scales (`kv_cache_scheme`, 16 `k_scale`/`v_scale` tensors) that load with `--kv-cache-dtype fp8`
   (today we run scale 1.0). cyankiwi/sokada4 have no scales (same as today).
6. **Tokenizer**: RedHat and sokada4 ship re-saved tokenizer files (tokenizer.json 19,989,325 B and a 1.1 KB
   tokenizer_config.json vs the official 12,809,320 B / 17,928 B). Serve them with `--tokenizer <official FP8 dir>`
   and point our harness's AutoTokenizer there too. cyankiwi's tokenizer/vocab/merges/chat_template files have the
   official LFS/git oids (tokenizer.json oid 0997f410...), so no override is needed.
7. **W4A8-FP8 Marlin** (`VLLM_MARLIN_INPUT_DTYPE=fp8`): `get_marlin_input_dtype` allows it only on SM89/SM12x; kernels
   are generated for uint4b8 and uint4 with group_blocks -1/2/4/8 (g -1/32/64/128). This doubles tensor throughput
   once decode M is compute-bound (M >= ~96). Activations become per-token FP8 (ours today: per-token-group-128 FP8).
   Stretch arm B2.
8. **Today's FP8 path** (see sec. 0): Triton block-FP8 with the default config on all 5 shapes; `VLLM_TEST_FORCE_FP8_MARLIN`
   still exists in 0.27.1 (removed in 0.29, #52182); custom all-reduce is off ("not supported on more than two
   PCIe-only GPUs"), PyNCCL is used.
9. **Release notes 0.28-0.32** list no CUDA W4A16 correctness fix for this path (the int4/int8 fixes #52112 #48998
   #51632 #53110 are ROCm; the -26% zero-point TPOT win #54965 is ROCm). Still relevant: #53912 (MTP + hybrid
   prefix-cache align garbage race; keep prefix caching off) and #53305 ("!!!!" in long sessions; keep the guard).
10. **prompt_logprobs** (for the fidelity test) is supported in MRV2 and computed in 1,024-token chunks
    (`v1/worker/gpu/sample/prompt_logprob.py`); still materialises [1024, 248320] fp32 per chunk, hence the separate
    eager, lower-memory server for that test.

---------------------------------------------------------------------------------------------------------------

## 3. Q3: memory and throughput math (4x L4, TP4, FP8 KV)

### 3.1 Model facts [V config.json]
64 layers = 48 Gated-DeltaNet + 16 full attention (every 4th); hidden 5120; MLP 17408; attention 24 q heads / 4 KV
heads x 256 (+ output gate); GDN 16 key heads x 128, 48 value heads x 128, conv 4, `mamba_ssm_dtype` fp32;
vocab 248,320 (untied embed + LM head, 1.27 B params each); 1 MTP layer; linear params ~24.35 B.
- KV per token per GPU (FP8, 1 KV head/GPU, 16 layers, K+V): 8 KiB. GDN state per sequence per GPU: 48 x 12 x 128 x
  128 x 4 B = 37.7 MB + conv ~0.7 MB = ~38.5 MB (matches SGLang's "38.5 MB per rank").
- Kaggle v5 [V]: `Model loading took 7.1 GiB`, `Available KV cache memory: 11.9 GiB`, `GPU KV cache size:
  1,231,485 tokens`, 15.03x at 81,920 -> **~103.5K tokens per GiB of KV memory** (incl. hybrid state overhead).

### 3.2 Per-GPU memory and KV pool [M, anchored on the v5 numbers]

| Build | Weights/GPU | KV mem/GPU | KV pool | Max conc. @81,920 | @ ~69.6K (8K prompt + 61,440 cap) | @ 40K |
|---|---|---|---|---|---|---|
| FP8 official (measured) | 7.1 GiB | 11.9 GiB | 1.23M | 15.0 | 17.7 | 30.8 |
| RedHat INT4 / sokada4 GPTQ (g128) | ~4.3 GiB | ~14.7 GiB | **~1.52M (+23%)** | 18.5 | 21.8 | 38.0 |
| cyankiwi AWQ (asym g32: +1.9 GB scales/zeros total) | ~4.7 GiB | ~14.3 GiB | ~1.48M (+20%) | 18.1 | 21.3 | 37.0 |

Weight arithmetic: FP8 linear 24.35 GB + embed + LM head 5.09 GB (BF16) + MTP ~0.5 GB over 4 GPUs = ~7.0 GiB
(log: 7.1). INT4 g128: 12.18 GB packed + 0.38 GB scales; g32 asym: + 1.52 GB scales + 0.38 GB zeros; MTP BF16 0.85 GB.
Checks against the HF file sizes (LM part): RedHat 18.53 GB, cyankiwi 20.1 GB, as computed.

KV demand vs pool (sum of live contexts):

| Load | Demand | FP8 1.23M | INT4 1.52M |
|---|---|---|---|
| 24 streams x ~38K (P1) | 0.91M | 74% | 60% |
| 24 x 53-61K (P2) | 1.27-1.46M | 103-119%: queueing/preemption | 84-96% |
| 24 x 69.6K (all at the cap at once) | 1.67M | 136% | 110% |
| 32 x ~38K (P3) | 1.22M | 99% (10-07: 93% mean, -14% tok/s) | 80% |
| 48 x ~38K | 1.82M | no | no (120%) |

So INT4 makes 24 streams at our 61K cap mostly preemption-free, makes ~28-32 streams possible at ~40K, and
**48 long streams do not fit any TP4 build on 4x L4.**

### 3.3 Step-time model calibrated on our own rental numbers [V 10-07, `qwen38/g2_results/results.jsonl`]

| FP8 TP4, C=24 | tok/s | MTP accept | KV mean | step time [M] |
|---|---|---|---|---|
| MTP2, short (~9K ctx) | 613.6 | 0.774 | 44% | ~100 ms |
| MTP2, 32K pad (~36K ctx) | 400.1 | 0.801 | 83% | ~155 ms |
| no spec, short | 419.1 | | 20% | ~57 ms |
| no spec, 32K pad | 270.2 | | 57% | ~89 ms |
| MTP2, C=32, 32K pad | 342.7 | 0.831 | 93% | KV-bound |

Fit [M]: step ~ 46 ms + 5.9 ms per GB of per-GPU KV read (no spec); ~82 ms + 10.4 ms/GB with MTP2 (the k+1 query
tokens seem to cost an extra KV pass in TRITON_ATTN). At 24 x 36K the per-GPU KV read (~6.3 GB) is as large as the
FP8 weight read (~6.1 GB), so weight quantization can only remove part of the step:
- INT4: weights 6.1 -> 3.1 GB/GPU; at decode M = 72 (24 streams x 3 tokens) Marlin W4A16 sits near the L4
  compute/bandwidth balance (~0.9 TFLOP per GPU per step), so the GEMM part drops from ~30-35 ms (untuned Triton
  FP8) to ~15-20 ms -> **P1 +8-17%**, short contexts +15-20%, M = 144 (48 streams) only ~+5% (compute-bound).
- A3 tuning: GEMM ~30-35 -> ~20-26 ms -> **P1 +4-12%**.
- KV-starved points (P2, C >= 28) gain the most from INT4's larger pool: **+15-30%**.
- Per stream: FP8 P1 16.7 tok/s (Kaggle full run 15.6) -> INT4 ~18-19.

### 3.4 Other measured numbers
- Forum 745787 [U]: "350 tokens/s on a 4x L4 seems plausible for the FP8 quantized model" (rank 45); rank 7 asks
  whether anyone exceeds 500 aggregate. 750546 [U]: "around 300-500 tps i had ~19-20 %". Kaggle v5 commit [V]: 342.
- Forum 732723 [V post]: Nex-N2-mini (35B-A3B MoE) on 4x L4: W4A16 (compressed-tensors, experts only) "22.8 GiB vs
  65.4 GiB bf16, same score, 20% higher throughput".
- Web [U]: sokada4 GPTQ on 2x RTX 3090 TP2 + MTP: 64.6 tok/s at c1, 154 at c8; RTX 3090 Q4_K_M 41 tok/s, 60 with
  MTP; byteshape IQ4_XS (13.1 GB) on RTX 5090: 94 tok/s, 147 with MTP, 167 with DFlash2. Scaled to L4's 300 GB/s
  [M]: single-stream Q4_K_M ~13-15 tok/s, ~18-22 with MTP.

### 3.5 The competitor's numbers, checked against this math
INT4 cuts KV use by ~19% relative at fixed load (96% -> ~78%). Their "30-60%" needs a 1.6-3x bigger pool: going from
BF16 KV to FP8 KV (2x) plus INT4 weights would do it; we already run FP8 KV. "Zero preemption" matches INT4 at
<= 24 streams below ~60K. "+35%" matches a previously preempting baseline (our P2-like regime). For our current
operating point (24 x ~36K, KV ~83%) expect roughly half of that.

---------------------------------------------------------------------------------------------------------------

## 4. Q4: accuracy cost of 4-bit / 8-bit on hard reasoning

| Source | Model / build | Numbers |
|---|---|---|
| RedHatAI card [V] | Qwen3.8-27B INT4 (W4A16 g128) vs BF16 | GPQA-D 89.23 -> 87.88 (98.5%); AIME25 95.42 -> 94.17 (98.7%, 8 seeds); MATH-500 83.73 -> 83.33; MMLU-Pro 84.46 -> 83.45; IFEval 99.7%; GSM8K-Platinum 101% |
| RedHatAI card [V] | Qwen3.8-27B NVFP4/FP8 mixed | AIME25 96.67 -> 95.00 (98.3%); GPQA-D 99.6%; SWE-Bench 78.8 -> 78.0. Other NVFP4 builds: unsloth AIME 93.75, Inferact 91.66 (build quality matters) |
| abhishekchohan card [U] | Qwen3.8-27B GPTQ INT4 asym g32 + FP8 KV | 10-task average 70.04 -> 70.29 (100.4%), 8K generation cap |
| ISTA-DASLab card [U] | Qwen3.8-27B GGUF, BF16 = AIME25 100.0 / GPQA-D 89.90 / LCB-v6 85.71 | UD-IQ3_S (3.52 bpw): 96.67 / 89.90 / 84.00; UD-Q2_K_XL: 100.0 / 86.87 / 82.28; UD-IQ2_S: 86.67 / 76.26 / 72.00 (AIME n=30, one problem = 3.3 pts) |
| lued card [U] | Qwen3.8-27B | mean KLD vs BF16: official FP8 0.0044 (top-1 98.53%); INT8 W8A16 0.0009 (99.36%) |
| Liu et al. 2025, arXiv 2504.04823 [V paper] | QwQ-32B, BF16 avg 78.7 over AIME-120/MATH-500/GPQA-D/LCB | W4 AWQ 77.9 (-0.8; AIME 75.0 -> 73.3), W4 GPTQ 77.7 (-0.9), W3 AWQ 71.8 (-6.9; AIME 60.0), W3 GPTQ 74.3, W8A8 79.0, KV4 78.9, KV3 72.9 |
| same | R1-Distill-Qwen-32B, BF16 avg 74.8 | W4 AWQ -0.4, W4 GPTQ -1.9 (AIME 61.7 -> 57.5), W3 -3.9/-5.1 |
| same | Qwen3-8B, BF16 avg 75.8 | W4 AWQ -1.3, W4 GPTQ -1.5, W3 -13.0/-14.5, W8A8 +0.2 |
| same, conclusions | | W8A8 and W4A16 are near-lossless; harder tasks degrade up to ~4x more; quantized models with small drops do not produce longer outputs |
| Zheng et al. 2025, arXiv 2505.02214 [U summary] | Qwen3 family | 4-bit GPTQ costs ~1 MMLU point at 14B, ~10 at 0.6B; <= 3-bit degrades sharply; Qwen3 is more quantization-sensitive than LLaMA3 |

I found no ARC-AGI quantization study. Inference [M]: AIME-class drops at W4 range -7% to +3% relative (mean ~-2.5%);
ARC-AGI-2 traces are longer and harder, so budget -3% to -8% relative on Qwen's solves, i.e. -0.2..-0.5 LB points.
FP8 vs BF16 is itself not free (KLD 0.0044), so INT4's extra loss over our current FP8 is smaller than its loss vs BF16.

---------------------------------------------------------------------------------------------------------------

## 5. Q5: llama.cpp, one Q4 replica per GPU

**Feasibility offline [V listings]:** everything exists on Kaggle: the rank-14 team's runtime
(`quarkliu/qwen38-llama-sm89-archive`, "llama.cpp f20f944 runtime built for NVIDIA L4 (sm89), including shared
libraries"), an alternative static sm89 build (`vaibhavpatel/llamacpp-inkling-cuda-sm89`, CUDA 12.5, commit
368b24c 2026-08-12) and ARC-imatrix Q4_K_M weights (`quarkliu/qwen38-27b-q4km-20261003`). These are third-party
binaries: on the rental prefer building pinned upstream `b11905` (10-26) for sm_89; for Kaggle we would either trust
one of those archives or ship our own build plus its CUDA libraries (a separate, untested integration task).
MTP: the Q4_K_M GGUFs (lmstudio, unsloth, so quarkliu's too) contain the MTP layer (blk.64 `nextn.*`), usable with
`--spec-type draft-mtp --spec-draft-n-max 2`. Prompt caching: `cache_prompt` (default on) + `id_slot` pinning;
for the hybrid model a cached prefix is reusable only when the new prompt extends it, or from a context checkpoint
(`--ctx-checkpoints`, default 32/slot, `--checkpoint-min-step` 8192; each checkpoint holds the ~0.16 GB fp32
recurrent state in host RAM). Server needs `-sp` to emit `</think>` text and `min_p: 0` per request (default 0.05).

**Memory per L4 [M]:** ~22.0 GiB usable - Q4_K_M 15.7 GiB - compute buffers ~1.0 - MTP draft context ~0.4 =
~4.9 GiB for KV + recurrent states. KV per token (all 16 attention layers, 4 KV heads): f16 64 KB, q8_0 34.8 KB,
q4_0 18.4 KB; recurrent state ~157 MB per slot (fp32). q8_0: ~135K tokens -> **3 slots x 45K or 2 x 67K**;
q4_0: ~255K -> 4 x 64K; UD-IQ4_XS (14.25 GB): q8_0 ~210K -> 3 x 70K.

**Throughput [M]:** each replica reads all ~16 GB of weights per decode step (vs 6.1 GB per GPU under TP4) but has
no PCIe all-reduce. Single stream ~13-15 tok/s, ~18-22 with MTP. With 3 long slots: ~50-65 tok/s per GPU ->
**~180-260 tok/s aggregate for 12 streams** (vs 400 at 24 x 36K for vLLM FP8). Our engine-track model
(`work_2026-10-24/gold/engine/mt_throughput_model_output.txt`) had 147 (no spec) / 213 (MTP).
**At short contexts** (8-16K, e.g. a multi-turn code harness) a replica can hold 8+ slots and the picture flips:
~150-180 tok/s per GPU [M] -> up to ~600-700 aggregate, plus per-slot prompt caching that vLLM 0.27.1 cannot use
safely with MTP (#53912). That is the likely reason the rank-12/14 teams use it.

**Verdict:** not for v8's single-turn 61K-cap phase. Worth one measurement (LL1 long, LL3 short) only if the Mode R
code harness stays alive, because it changes that harness's engine choice.

---------------------------------------------------------------------------------------------------------------

## 6. EXP-Q runbook (rented 4x L4, 1-2 h)

### 6.0 Box
4x L4 24 GB, driver >= 12.8-capable, >= 32 vCPU nice to have (Triton tuning compiles), **>= 200 GB disk**
(FP8 31 + BF16 56 + RedHat 19.5 + cyankiwi 21 + GGUF 17 = 144 GB; +20 GB for sokada4). Venv via
`work_2026-10-07/qwen_box/setup.sh` (uv venv, `vllm==0.27.1`, hf_transfer). Copy `quant/kit/` to `/workspace/kit`.
Throughout: `nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -l 15 >
/workspace/logs/gpu.csv &` (L4 is a 72 W card; record throttling so arms are comparable).

### 6.1 Setup, downloads, tuning (T+0 to ~T+30, in parallel)
```bash
cd /workspace && bash kit/setup.sh            # 10-07 script: uv venv + vllm==0.27.1 + FP8 @017b9c7 into models/Qwen3.8-27B-FP8
export HF_HUB_ENABLE_HF_TRANSFER=1; H=/workspace/venv/bin/hf; M=/workspace/models
ln -sfn $M/Qwen3.8-27B-FP8 $M/fp8             # serve_arm.sh expects models/fp8
$H download RedHatAI/Qwen3.8-27B-INT4     --revision 91bd022d5b49442a868bc35008f6c21e1860edfa --local-dir $M/redhat_int4 &
$H download cyankiwi/Qwen3.8-27B-AWQ-INT4 --revision e3a700906e6a73ba4290b1873dc2ba8198527ab5 --local-dir $M/cyankiwi_awq &
$H download Qwen/Qwen3.8-27B              --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --local-dir $M/bf16 &   # fidelity reference
$H download lmstudio-community/Qwen3.8-27B-GGUF Qwen3.8-27B-Q4_K_M.gguf --revision 5a7da681f60570ab5b439a587e912d2e5eddb582 --local-dir $M/gguf &   # only if LL arms run
# optional: $H download sokada4/Qwen3.8-27B-GPTQ-Int4 --revision 2232b67a2ef5480e97c4450838a712de1346eccc --local-dir $M/sokada4_gptq &
# llama.cpp build on the CPU, only if LL arms will run (half the cores, so the Triton tuner keeps CPU for compiles):
( git clone --depth 1 --branch b11905 https://github.com/ggml-org/llama.cpp /workspace/llama.cpp &&   cmake -S /workspace/llama.cpp -B /workspace/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release &&   cmake --build /workspace/llama.cpp/build -j"$(( $(nproc) / 2 ))" --target llama-server llama-bench ) > /workspace/logs/llama_build.log 2>&1 &
# Triton block-FP8 tuning for L4 (GPU work, no model needed), in the foreground while the downloads run (~15-25 min):
curl -sLo /workspace/kit/benchmark_w8a8_block_fp8.py https://raw.githubusercontent.com/vllm-project/vllm/v0.27.1/benchmarks/kernels/benchmark_w8a8_block_fp8.py
cd /workspace/kit && /workspace/venv/bin/python tune_fp8_l4.py --save-path /workspace/fp8_l4_configs 2>&1 | tail -20   # must end with TUNE_DONE
# do NOT install the configs yet (arm A must run untuned)
wait   # downloads (+ llama.cpp build)
```
HF LFS sha256 values (check with `sha256sum` if a download looks odd, ~1-2 min per 20 GB): RedHat `model.safetensors` fd5c287e3a03f30b..., `model_mtp`
1d8268aa85ace093...; cyankiwi shards 54d83c1d..., 64be5fc2..., 7b90d6c7..., 03b2624e..., eb5ea1fb...; sokada4 shards
16cc514d..., cd2f56b0..., 1646e77f..., 2758d3c7..., 9ac48f2a...; GGUF Q4_K_M e00082f7...
If Eesh wants the Kaggle copies checked too: `kaggle datasets download jamalsaeedi/qwen3-8-27b-awq-int4 -f manifest.sha256`
on the rental and compare (his credentials, his call).

**Tokenizer gate (2 min, before any arm):** `/workspace/venv/bin/python /workspace/kit/tok_gate.py $M/fp8 $M/cyankiwi_awq
$M/redhat_int4` must print `TOKENIZER_GATE_OK` (48 G2c prompts + `<think>`/`</think>`/`<|im_end|>` ids). If RedHat's
re-saved files differ, that is fine because it is served with `--tokenizer $M/fp8`; cyankiwi must match.

### 6.2 Arms (one at a time; `bash kit/serve_arm.sh <ARM> [bench|fid]`)
All bench-mode arms use our v7 flags except `--max-num-seqs 32` (so P3 needs no restart):
`--tensor-parallel-size 4 --kv-cache-dtype fp8 --attention-backend TRITON_ATTN --max-model-len 81920
--gpu-memory-utilization 0.94 --reasoning-parser qwen3 --language-model-only
--speculative-config '{"method":"mtp","num_speculative_tokens":2,"attention_backend":"TRITON_ATTN"}'`, env
`VLLM_ATTENTION_BACKEND=TRITON_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_ALLOC_CONF=expandable_segments:True`.

| Arm | Model dir | Extra | Must see in the log |
|---|---|---|---|
| A | `$M/fp8` | none (configs NOT installed) | `TritonFp8BlockScaledMMKernel`, `Using default W8A8 Block FP8`; KV pool (record) |
| A3 | `$M/fp8` | after `cp /workspace/fp8_l4_configs/*.json /workspace/venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/configs/` | `Using configuration from ... for W8A8 Block FP8 kernel` for all 5 shapes |
| A2 (stretch) | `$M/fp8` | `VLLM_TEST_FORCE_FP8_MARLIN=1` | Marlin FP8 kernel selected |
| B | `$M/redhat_int4` | `--tokenizer $M/fp8` | `Using MarlinLinearKernel for CompressedTensorsWNA16`; `Model loading took` <= 4.9 GiB; KV pool >= 1.40M; drafter loads |
| B2 / B3 (stretch) | as B | `VLLM_MARLIN_INPUT_DTYPE=fp8` / MTP k=3 | |
| C | `$M/cyankiwi_awq` | none | as B; KV pool >= 1.40M |
| D (stretch) | `$M/sokada4_gptq` | `--tokenizer $M/fp8` | `Using MarlinLinearKernel for AutoGPTQLinearMethod` |
| A0 (fid only) | `$M/bf16` | `--tokenizer $M/fp8` | BF16 reference for fidelity |

### 6.3 Throughput points (`kit/bench_multi.py`, real eval2 prompts, xhigh, T=0.6)
```bash
BENCH="/workspace/venv/bin/python /workspace/kit/bench_multi.py --tasks /workspace/kit/arc-agi_evaluation2_challenges.json --out /workspace/bench/expq_bench.jsonl"
$BENCH --concurrency 24 --pad-tokens 32000 --max-tokens 16384 --warmup 240 --window 240 --tag ${ARM}_P1   # 24 x ~33-42K, almost pure decode
$BENCH --concurrency 24 --pad-tokens 52000 --max-tokens 8192  --warmup 240 --window 240 --tag ${ARM}_P2   # 24 x 53-61K: FP8 KV-starved
$BENCH --concurrency 32 --pad-tokens 32000 --max-tokens 16384 --warmup 300 --window 240 --tag ${ARM}_P3   # INT4 arms only
```
`--pad-tokens` pads with ~1 token per character of grid text (as bench.py). Warmup >= 240 s lets the initial
24 x 33K prefill burst finish; with 16K max_tokens no request ends inside the P1 window, so P1 measures decode at
~38K context. Each point ~8 min. Records: gen tok/s, per-stream tok/s, prompt tok/s, MTP acceptance, KV mean/max,
running/waiting, **preemptions**, errors, garbage ("!" x 32) count.

### 6.4 Fidelity (teacher-forced, `kit/fidelity.py`)
For each arm to compare: `bash kit/serve_arm.sh <ARM> fid` (eager, no MTP, `--max-model-len 49152 --max-num-seqs 4
--max-num-batched-tokens 2048 --gpu-memory-utilization 0.88`, ~2-3 min to start), then
```bash
/workspace/venv/bin/python /workspace/kit/fidelity.py score --url http://localhost:8000 --tok $M/fp8 --kit /workspace/kit \
  --tasks /workspace/kit/arc-agi_evaluation2_challenges.json --traces /workspace/kit/g2c_traces.jsonl --n 16 --reason-tokens 12288 \
  --out /workspace/bench/fid_${ARM}.jsonl          # ~4-6 min, 16 x ~20K-token prompts, ~197K scored positions
/workspace/venv/bin/python /workspace/kit/fidelity.py compare --ref /workspace/bench/fid_A0.jsonl \
  /workspace/bench/fid_A.jsonl /workspace/bench/fid_B.jsonl /workspace/bench/fid_C.jsonl
```
It scores the first 12,288 tokens of 16 FP8-generated G2c reasoning traces (NVARC-failed eval2 outputs) with
`prompt_logprobs=1`, identical token ids for every arm, and reports per arm vs the reference: mean NLL of the trace
tokens, dNLL, **argmax agreement** with the reference, and bootstrap 90% intervals over traces. With the BF16 arm as
reference, "FP8 vs BF16" and "INT4 vs BF16" agreement are directly comparable (primary metric; NLL is biased toward
FP8 because FP8 sampled the traces). If A0 is skipped, use `--ref fid_A.jsonl` and the absolute gate only.

### 6.5 llama.cpp arm (only if Mode R is alive and time remains)
```bash
G=/workspace/models/gguf/Qwen3.8-27B-Q4_K_M.gguf   # or the Kaggle quarkliu ARC-imatrix file if Eesh downloads it
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i nohup /workspace/llama.cpp/build/bin/llama-server -m $G --host 127.0.0.1 --port 810$i \
  -ngl 999 -fa on -c 135168 -np 3 --kv-unified -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --ctx-checkpoints 4 \
  --spec-type draft-mtp --spec-draft-n-max 2 --metrics -sp > /workspace/logs/llama_$i.log 2>&1 & done
U=http://127.0.0.1:8100,http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103
$BENCH --kind llamacpp --urls $U --concurrency 4  --pad-tokens 0     --max-tokens 4096  --warmup 60  --window 180 --tag LL0_single   # per-stream speed
$BENCH --kind llamacpp --urls $U --concurrency 12 --pad-tokens 32000 --max-tokens 16384 --warmup 300 --window 240 --tag LL1_long
# restart with -np 8 -c 98304 (8 slots sharing 96K tokens; ~4.7 GB incl. recurrent states) for the short-context point:
$BENCH --kind llamacpp --urls $U --concurrency 32 --pad-tokens 0     --max-tokens 8192  --warmup 120 --window 240 --tag LL3_short
```
Check each log for `llama_kv_cache` size and the compute buffer before benchmarking; lower `-c` if a server OOMs.
Compare LL3 with vLLM arm A/B at `--concurrency 32 --pad-tokens 0 --max-tokens 8192` (P0, add only if LL runs).

### 6.6 Optional live accuracy (only if >= 50 min remain; weak test)
Winner INT4 arm, bench-mode server: `python /workspace/kit/g2c.py run --url http://localhost:8000 --model-dir $M/fp8
--tasks /workspace/kit/arc-agi_evaluation2_challenges.json --solutions /workspace/kit/arc-agi_evaluation2_solutions.json
--targets /workspace/kit/g2c_targets.json --traces /workspace/bench/g2c_${ARM}_24k.jsonl
--max-outputs 48 --think-cap 24576 --admit-minutes 60` (48 outputs, 2 waves of 24, ~45-50 min; `--admit-minutes`
must exceed the first wave or the second wave is skipped). FP8 reference from the
10-07 replays at the same cap: **6/48** (unbiased: replays are truncations of FP8's own traces). Pass >= 4/48 and
parsed >= 46/48. It can only catch a catastrophic regression (binomial sd ~2.3 solves); real accuracy evidence is
the fidelity gate + published recovery + the LB.

### 6.7 Timeline (2 h; the 1 h version keeps only the rows marked 1h)

| T+min | Step | 1h |
|---|---|---|
| 0-30 | setup.sh (venv, vLLM, FP8), other downloads, Triton tuning (GPU), llama.cpp build (CPU) | yes (tune with `--batch-sizes 16,24,32,48,64,72,96,128,2048`, skip BF16/GGUF downloads) |
| 30-45 | tokenizer gate; A: start, P1, P2 | P1 only |
| 45-57 | install configs; A3: start, P1 | yes |
| 57-80 | B: start, P1, P2, P3 | P1, P2 |
| 80-97 | C: start, P1, P2 | no |
| 97-121 | fidelity A0, A, B, ~8 min each (C too if time; A0 needs the 56 GB BF16 download, skip it on a slow link) | no |
| stretch | A2, B2, B3, D at P1; LL0/LL1/LL3; 6.6 | no |

### 6.8 Gates and decision

| Gate | Pass condition |
|---|---|
| L (load) | server healthy; INT4 `Model loading took` <= 4.9 GiB and KV pool >= 1.40M tokens; Marlin selected; MTP drafter loaded; A3 log shows tuned configs for all 5 shapes |
| S (speed) | arm vs best FP8 variant on the same box: P1 >= +10%, P2 >= +15%; INT4 P2 preemptions <= 25% of A's; MTP acceptance >= 0.70; garbage = 0; errors = 0 |
| F (fidelity, with BF16 ref) | argmax agreement(INT4, BF16) >= agreement(FP8, BF16) - 1.5 pp and its 90% lower bound >= agreement(FP8, BF16) - 2.5 pp |
| F' (no BF16 ref) | agreement(INT4, FP8) >= 93% and dNLL vs FP8 <= +0.06 nats/token (catastrophe detector only) |
| T (tokenizer) | identical prompt ids across arms |

| Outcome | Action |
|---|---|
| A3 >= +5% vs A at P1 (and no errors) | ship A3 in v8 regardless of the INT4 result (embed the 5 JSONs; copy into the Kaggle venv before `vllm serve`) |
| B or C passes L, S, F, T | build v8-INT4 (prefer the higher-agreement arm; at a tie prefer C, it is already on Kaggle; B needs an Eesh upload) -> Kaggle commit test -> ask Eesh before any submission |
| INT4 passes S only at P2 | INT4 only pays together with more streams or longer caps; decide with Eesh, otherwise stay FP8 + A3 |
| INT4 fails F, or S < +5% at P1 and < +10% at P2 | stay on FP8 (+A3) |
| llama.cpp LL3 >= 1.2x vLLM P0 at short contexts | note it for the Mode R harness only; LL1 is expected to lose to vLLM at long contexts |

### 6.9 Results template (fill on the box, copy back to `work_2026-10-28/quant/`)
| Arm | weights GiB | KV pool | P1 tok/s | P2 tok/s | P3 tok/s | per-stream P1 | MTP acc | KV mean P2 | preempt P2 | agree vs ref | dNLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | | | | | | | | | | | |
| A3 | | | | | | | | | | | |
| B | | | | | | | | | | | |
| C | | | | | | | | | | | |

### 6.10 If something ships: v8 integration checklist (no Kaggle writes without Eesh)
- A3: write the 5 tuned JSONs into `/tmp/qenv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/configs/`
  in the notebook before the server starts; commit readout must show "Using configuration from" and no
  "Using default W8A8 Block FP8".
- INT4: attach the dataset (cyankiwi: `jamalsaeedi/qwen3-8-27b-awq-int4`; sokada4: `kibuna/qwen38-27b-gptq-int4`;
  RedHat: Eesh uploads `$M/redhat_int4` as a private dataset). `qwen_phase.py` finds the model with
  `--model-glob /kaggle/input/**/layers-0.safetensors` and the v6 storage-insurance copy in `build_hybrid.py` uses the
  same glob: switch both to an explicit `--model-dir` (NVARC's own model also has safetensors + config). Add a
  `--tokenizer` passthrough to the `vllm serve` command and to `AutoTokenizer` (RedHat/sokada4; not needed for
  cyankiwi). Update `v6_commit_readout.py` thresholds (KV >= 1.40M; loading <= 5.0 GiB) and `--seq-rate-prior`
  (15.0 -> the measured per-stream rate). Keep C = 24 unless P3 shows >= +8% with zero preemption. Loading from
  /kaggle/input gets ~35% faster (19.5-21 GB instead of 30.9 GB at ~107 MB/s with 16 streams).
- Commit test as in ENDGAME: server <= 10 min, PROBE_STAGE2 (64K stage-2 prompt) OK, 24/24 parsed, 0 errors,
  tok/s >= 1.1 x 342.

---------------------------------------------------------------------------------------------------------------

## 7. Sources
- HF API (models, trees with LFS sha256, config.json, model.safetensors.index.json, model cards) for every repo above,
  fetched 2026-10-27; GGUF headers parsed from the first 24 MB of the lmstudio Q4_K_M and unsloth UD-Q4_K_M files.
- vLLM v0.27.1 source: `quant/vllm_src/` (kernels_linear___init__.py, kernels_linear_scaled_mm_*.py,
  ..._marlin_utils.py, ..._compressed_tensors_wNa16.py, layers_quantization_auto_gptq.py, ..._gptq_utils.py,
  layers_mamba_gdn_qwen_gdn_linear_attn.py, ..._models_qwen3_5_mtp.py, csrc_scaled_mm_entry.cu,
  csrc_marlin_generate_kernels.py, mrv2_prompt_logprob.py, benchmark_w8a8_block_fp8.py); release notes in
  `work_2026-10-24/gold/engine/releases/`; issues #52480, #53887, #53912, #53305; PRs #54201, #52182.
- Our logs: `work_2026-10-23/v4b_v5_commit/vllm_server.log`; rental 10-07 `work_2026-10-07/qwen38/g2_results/results.jsonl`,
  `g2c_results/`.
- Kaggle: `quant/raw/models_search_1027.txt`, `ds_search_1027.txt`, `ds_files_1027.txt`;
  `work_2026-10-23/research2/top_band_forum/raw/owner_assets.json`; forum dumps `work_2026-10-27/forum/raw/arc2/`
  (745787, 746149, 732723, 749415, 750546).
- Papers: [Liu et al. 2025, Quantization Hurts Reasoning?](https://arxiv.org/abs/2504.04823);
  [Zheng et al. 2025, An Empirical Study of Qwen3 Quantization](https://arxiv.org/abs/2505.02214).
- llama.cpp server README (`work_2026-10-24/gold/engine/llamacpp/server_README.md`), release b11905 (2026-10-26).
