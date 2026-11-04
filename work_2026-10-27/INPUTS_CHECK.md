# Inputs check (GOLD2_PLAN critic 5.2.8)

Checked 2026-10-27 23:30-23:50 UTC, read-only: kaggle CLI 2.2.4 and kagglesdk metadata calls (logged in), plus the logged-out internal API via `forum2/scripts/kapi.py` (what a stranger sees, so "still public"). Nothing was downloaded, pushed or submitted, and no GPU was used.

- **Result: ALL PASS.** Every input that version 7 and the four Saturday builds attach is reachable today, every third-party input is still public, and each one is at the version version 7 used.
- **Re-run the guard** on Friday and right before every push:
  - command: `python -P work_2026-10-27/inputs_check.py` (about 1-2 min, CPU only);
  - it prints `RESULT ALL PASS` and exits 0, or names each FAIL and exits 1;
  - it checks the six metadata files, both kernels, both models, the competition files and the image pin against the values in section 2;
  - it also checks, as WARNs only, that the fallbacks of 4.1 (the 27B mirror) and 4.3.1 (the unsloth fork) are still public.
  - Verified 10-27 23:50 UTC: exit 0, `RESULT ALL PASS`, no warnings.
- **The one real trap is that kernel sources carry no version (section 3).** A push attaches each kernel source's CURRENT version. If sorokin publishes a version 3 before Saturday, our push silently gets a different NVARC stack. The guard FAILs in that case.
- **Fallbacks (section 4):**
  - The 27B FP8 weights have a public drop-in with the same file layout. Using it is a one-line metadata change.
  - The NVARC 4B model and the unsloth utility kernel have no identical public copy. The only real guard for them is a frozen copy under Eesh's account, made BEFORE they vanish (Eesh's call to push).

## 1. What our candidates attach

Six kernel-metadata.json files list the same sources and the same pin:
- `work_2026-10-07/hybrid/hybrid_nb_b/` (version 7);
- the four Saturday builds `v73_build/`, `v74_build/`, `v73notb_build/` and `v74notb_build/`;
- the rows8 bench `forge/nvarc-stage/kaggle_bench/`.

Each one has the same five sources: two kernel sources, two model sources and one competition source. None has a dataset source. All six use `NvidiaL4`, and all pin the docker image `gcr.io/kaggle-private-byod/python@sha256:320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868`.

`build_hybrid.py` adds the vLLM kernel and the 27B model (lines 479-480) to the NVARC base metadata `work_2026-10-07/v3_push/kernel-metadata.json`, which carries the two sorokin sources.

## 2. Per-source results

| Source | Owner | Reachable logged in / logged out | Version we use / current | Last updated | Files, size | Notes |
|---|---|---|---|---|---|---|
| kernel `eeshsaxena/qwen38-vllm0271-py312` | us | yes / no (403, expected: it is private by design) | v1 / v1 | not given by the API (see note a) | 200 output files: `manifest312.json`, `python312.tar.gz` and 198 cp312 wheels (vllm 0.27.1, torch 2.13.0, transformers 5.19.0, triton 3.7.1, flashinfer_python 0.6.16.post3, xgrammar 0.2.8). The API does not list sizes | Private works for our own submissions: version 7 scored 34.72 / 34.86 with it. Script kernel, status COMPLETE |
| kernel `sorokin/pip-install-unsloth-flash-patch` | sorokin ("ivan", the NVARC author) | yes / yes (public) | v2 / v2 | v2 = run 272622465, 2025-11-01 12:46 UTC. No newer version in about a year | 44,148 output files, 9,309,587,734 B (9.31 GB): a full py3.11 site-packages with 97 packages (appendix) | Utility-script notebook, 57 votes. The v2 run used T4 and the same image digest as ours |
| model `mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1` | mikedan7 | yes / yes (public, canUse) | v1 / v1 (the only version; instance 733563, version id 972203) | 2026-08-22 | 82 files, 30,890,068,612 B: 66 safetensors (`layers-0..63`, `mtp`, `outside`), `chat_template.jinja`, configs, tokenizer, `crc32.txt`, `safetensors-md5sum.txt`, `mirror_manifest.json` | Apache 2.0, 32,721 downloads. A byte-for-byte mirror of HF `Qwen/Qwen3.8-27B-FP8` @ `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`. Matches MINER_ASSETS Q1 |
| model `sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1` | sorokin | yes / yes (public, canUse) | v1 / v1 (the only version; instance 472720, version id 627758) | 2025-11-02 | 10 files, 7,267,271,302 B (2 safetensors shards + configs + the reduced grid tokenizer) | Apache 2.0, 17,537 downloads, 231 notebooks |
| competition `arc-prize-2026-arc-agi-2` | Kaggle / ARC Prize | yes (entered; userRank 114 of 3,446 teams; deadline 2026-11-02 23:59 UTC) | data bundle 16010536 | files dated 2026-03-10 | 6 files, 6,912,541 B: eval challenges + solutions, test challenges, training challenges + solutions, sample_submission | Public runs on 10-16, 10-26 and 10-27 all mount bundle 16010536, so the data has not changed. The hidden test set is swapped in at scoring |
| docker image pin `...@sha256:320043e1...e868` | Kaggle | yes: still served | the pinned digest | see note b | n/a | The same digest as `gcr.io/kaggle-gpu-images/python@sha256:320043e1...` (image id `sha256:24f4d3444a00...`). It is also the image sorokin's v2 output was built on, so the NVARC stack depends on it |

Notes:
- **(a) `lastRunTime` is not usable.** `GetKernel` returns 2026-10-24 23:2x for all our kernels, including the EXP kernels that first ran on 10-27, so the field does not track runs. The run dates in this table come from `ListKernelVersions` (logged out) or from `kaggle kernels list`.
- **(b) Evidence that the image is still served:**
  - The public `defiaudit/arc-agi2-lb33-89-minimal-perfpatch` v31 ran COMPLETE on 2026-10-26 21:11 UTC with this digest and the same two sorokin sources (kernel run 272622465, model version 627758).
  - Our EXP-T/F/P kernels ran on it on 10-27.
  - Version 7 draw 2 (57675966) scored 34.86 on 10-27.
- **Version identity across the field:** every public NVARC-based run checked mounts the same ids:
  - sorokin kernel run 272622465 (= v2);
  - model version 627758;
  - competition bundle 16010536.
  - Those runs are `junaid512/arc-agi-31-11` v11-v13 (10-21 to 10-27) and defiaudit v29-v31 (10-26).

## 3. The version trap: kernel sources are unpinned

- **What is pinned and what is not:**
  - `model_sources` carry a version (`/1`). Both models have only version 1.
  - `kernel_sources` carry only `owner/slug`. A push attaches that kernel's current version.
  - Version 7 therefore got sorokin v2 and our v1 because those were current at its push, and both are still current.
- **Two ways it bites before Saturday:**
  - sorokin publishes v3 (a re-run alone resolves fresh, unpinned dependencies, see 4.3). The next push then attaches a different NVARC stack, with no error.
  - We re-run `qwen38-vllm0271-py312`. That creates our v2 with freshly resolved wheels, and the next push attaches it. **Do not re-run or re-push that kernel before 11-02.**
- **Guard:** `inputs_check.py` FAILs when either kernel's current version is not the expected one (sorokin 2 with run 272622465 and its exact output bytes; ours 1).
  - If it FAILs on sorokin, do not push until it is resolved. Use 4.3, or ask Eesh.
  - Whether kernel-metadata can pin a kernel source's version is [U]. Nothing in the repo or in the CLI help shows a version syntax for `kernel_sources`.
- **The competition bundle cannot be pinned either,** but it has not changed since 03-10, and the scorer swaps the test file anyway.
- **When the exposure ends:** as 5.2.8 says, once a draw has landed, a source that vanishes later cannot change its score. The window runs from now until the last Saturday-to-Monday push.

## 4. Fallbacks if a third-party source vanishes before or during the Saturday pushes

### 4.1 `mikedan7/qwen3-8-27b-fp8-official` (the 27B FP8 weights of the Qwen phase)

- **Best fallback: a public drop-in with the same layout, `dangkhoa2016/qwen-qwen3-8-27b-fp8/Transformers/default/1`.**
  - It is public and canUse: v1, 30,890,049,471 B, 80 files, 36,092 downloads, updated 2026-08-22.
  - Its card says it is pinned to the same HF revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`.
  - **79 of our 82 files match it by name and byte size.** Those include all 66 safetensors, `chat_template.jinja`, `config.json`, `generation_config.json`, the tokenizer files and `crc32.txt`.
  - The only differences are mikedan7's own files: `README.md` (a different size), `mirror_manifest.json` and `safetensors-md5sum.txt`. No code of ours reads them [V grep of qwen_phase.py and build_hybrid.py].
- **What switching takes (about 15 min of CPU work, plus the G-C commit that is planned anyway):**
  1. In `work_2026-10-07/hybrid/build_hybrid.py` line 480, replace `mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1` with `dangkhoa2016/qwen-qwen3-8-27b-fp8/Transformers/default/1`. Make the same edit in `hybrid_nb_b/kernel-metadata.json`, because `make_saturday_builds.py` requires each build's metadata to equal hybrid_nb_b's apart from id and title.
  2. Rebuild with `python work_2026-10-27/make_saturday_builds.py`, and update SATURDAY_BUILDS.md from `saturday_builds.json`.
  3. Re-run the rows8 bench's `build_kernel.py`, which copies hybrid_nb_b's sources (line 172). The bench never loads the 27B, but a dead source would block that push too.
  4. In `inputs_check.py`, update `SOURCES` and `MODELS`.
  5. Run G-C as planned, and check its storage line and the Qwen phase load.
- **Why qwen_phase.py needs no edit:** the mount moves to `/kaggle/input/models/dangkhoa2016/qwen-qwen3-8-27b-fp8/transformers/default/1`. Both `find_model` (`/kaggle/input/**/layers-0.safetensors` next to `chat_template.jinja`) and cell 1's `/tmp/qwen` storage copy find it unchanged.
- **Caveat:** name plus size is strong evidence of identity, but it is not a hash. Two ways to settle it:
  - A CPU-only kernel (no GPU quota) could check the copy against mikedan7's `safetensors-md5sum.txt` [U whether a CPU session gets enough disk read speed for 31 GB in reasonable time]. Pushing that kernel is Eesh's call.
  - Otherwise G-C is the check.
- **Weaker fallbacks:**
  - `chewkokwahibrainai/qwen3.8-27b-fp8`: 78 of 82 files match, but it has no `chat_template.jinja`, so `find_model` fails, and the build would need a `--model-dir` plus a chat template.
  - `nisshokuitsuki/qwen3-8-27b-fp8` (MINER_ASSETS Q2) is resharded into 8 shards, so the `layers-0` glob fails. It needs `--model-dir` from the build, and the cell 1 copy would be skipped.
  - Other public 27B FP8 mirrors are repacked (16 shards) or nested one directory deeper: justnoone2026, foysalemonshanto, hark99. `jamalsaeedi/qwen3-8-27b-fp8` and `aaronflouro/qwen38-27b-fp8` list no instance logged out.
- **Last resort, our own copy:**
  - Two CPU-only, internet-on kernels `snapshot_download` HF `Qwen/Qwen3.8-27B-FP8` @ 017b9c7a into `/kaggle/working`, about half each, because the per-kernel output cap is about 20 GB [U]. This is codjjj's pattern in MINER_ASSETS item 9.
  - A build change then merges both mounts into `/tmp/qwen` before the Qwen phase.
  - Cost: about half a day of work, 2 CPU sessions and a G-C. No GPU quota.

### 4.2 `sorokin/qwen3_4b_grids15_sft139` (the NVARC 4B model: the base of the whole pipeline)

- **No identical public copy exists.** Searched: Kaggle models for "grids15", "sft139", "qwen3_4b", "qwen3-4b-arc" and "nvarc"; Kaggle datasets for "grids15", "sft139", "nvarc" and "qwen3-4b-grids".
  - `pranshubahadur/xcalibur-aa2-sft-500` is titled "qwen3_4b_grids15_sft139_gpt6-astra". Its `config.json` and both safetensors shards differ in size, so it is a fine-tune, not a copy.
  - `woguoat/grids15-sft140-official` is a different checkpoint (sft140).
- **If it vanished with no copy, there is no NVARC phase,** and that phase carries most of version 7's score. No build flag recovers that.
- **The only real guard is a frozen copy made BEFORE it vanishes:**
  - A CPU-only kernel (no GPU quota) attaches the model and copies its 10 files (7.27 GB) to `/kaggle/working`. Its output then becomes an `eeshsaxena/...` kernel source.
  - Alternatively, Eesh uploads it as his own Kaggle Model, but that passes 7.3 GB through the laptop.
  - [U] whether a CPU session can attach this model. HANDOFF only records that the unsloth utility kernel fails on CPU.
  - Pushing it is Eesh's call.
- **Using the copy:**
  - Move the model from `model_sources` to `kernel_sources` in the build.
  - Replace the hard-coded literal `/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1` in cell 5 (`arc_solver.py`, about line 340 of the embedded file) with the new mount path. This is a build_hybrid.py change, not a qwen_phase.py change.
  - The rows8 bench already falls back to a glob.
  - Then run G-C.
- **Likelihood:** low. It is the year-old public reference model of the 2025 winning team, used by 231 notebooks. The vanished `nischaydnk/qwen38-27b-dflash2-fp8` was a competitor's new upload. But the impact would be total.

### 4.3 `sorokin/pip-install-unsloth-flash-patch` (the NVARC training/inference stack, a utility script on PYTHONPATH)

- **No identical public fork exists.** Each fork was compared by its newest run's output bytes and image:

  | Fork | Newest run | Image | Output bytes | Comparison with sorokin v2 |
  |---|---|---|---|---|
  | `mirzamilanfarabi/pip-install-unsloth-flash-patch` | v1, 2026-03-26 | same image, T4 | 9,249,885,234 | the closest, but 59.7 MB smaller than sorokin v2's 9,309,587,734, so a different resolve |
  | `error1249x/pip-install-unsloth-flash-patch-forked` | v15, 08-27 | same image | 6.5 GB | different |
  | `bernicerobinson/pip-install-unsloth-flash-patch` | v18, 09-23 | same image | 0.30 GB | different |
  | `dipalimistri1/pip-install-unsloth-flash-patch-shriom` | v3, 10-22 | a different image | 9.90 GB | different |

  Package-level differences for the closest fork are in 4.3.1. In short, it has the same core stack and 37 bumped packages.
- **A rebuild from source does not reproduce v2.**
  - `reference/NVARC/ARC-AGI1/pip-install-unsloth-flash-patch.ipynb` pins only unsloth 2025.9.7, unsloth_zoo 2025.9.9, numpy 2.2.6, matplotlib 3.10.6 and scikit-learn 1.7.2.
  - flash-attn is `--upgrade` with no pin, and every other dependency floats. v2 resolved torch 2.8.0, transformers 4.55.4, flash_attn 2.8.2 and the rest (appendix).
  - A faithful rebuild has to pin all 97 packages from the appendix.
  - It also needs a GPU session, because CPU sessions cannot attach or run this stack (HANDOFF). It should then get an NVARC-phase check beyond G-C, because this stack drives most of the score.
- **Better: a frozen byte copy.**
  - A short GPU session (about 10-15 min of quota, so the earliest is the Saturday reset) attaches sorokin v2 and copies its mounted dir (9.31 GB) to `/kaggle/working`.
  - A plain kernel output is not put on PYTHONPATH the way a utility script is. So the build would add the copy's dir to `sys.path` in the NVARC cells (a build change plus G-C). [U] whether a CLI-pushed kernel can be flagged as a utility script.
  - The copy must be made while v2 still exists. It is Eesh's call, and it is worth it only if a quota hour is spare; the quota is not binding (8.8-11.8 of 30 h, critic 5.1).
- **Likelihood:** low. A year-old public reference with 57 votes, attached by every NVARC fork checked.

#### 4.3.1 Closest fork versus v2

`mirzamilanfarabi/pip-install-unsloth-flash-patch` v1 has 42,477 output files against v2's 44,148. Both full output listings were compared by their dist-info dirs.

- **The core stack is identical:**
  - torch 2.8.0, torchvision 0.23.0, triton 3.4.0, xformers 0.0.32.post2;
  - transformers 4.55.4, tokenizers 0.21.4, trl 0.22.2, flash_attn 2.8.2 (with the same cp311 `.so`);
  - unsloth 2025.9.7, unsloth_zoo 2025.9.9, cut_cross_entropy, datasets 3.6.0, numpy 2.2.6;
  - `qwen3.patch` and `pip_install_unsloth_flash_patch.py` are present too.
- **37 packages differ.** The ones that matter most:
  - peft 0.17.1 -> 0.18.1;
  - accelerate 1.11.0 -> 1.13.0;
  - bitsandbytes 0.48.2 -> 0.49.2;
  - torchao 0.14.1 -> 0.16.0;
  - safetensors 0.6.2 -> 0.7.0;
  - **pandas 2.3.3 -> 3.0.1** (a major version);
  - protobuf 6.33.0 -> 7.34.1;
  - plus 30 minor bumps.
- **Package set:** 7 packages exist only in v2 (rich, pygments, markdown_it_py, mdurl, shtab, pytz, tzdata), and 4 only in the fork (httpx, httpcore, h11, anyio).
- **Verdict:**
  - It is a usable emergency stand-in, because the training and inference core is unchanged.
  - It is not a drop-in. peft and accelerate sit inside the NVARC LoRA/TTT path, so it needs G-C plus a check that the NVARC phase runs to completion with a normal solve count.
  - Using it is a one-line `kernel_sources` swap in `v3_push/kernel-metadata.json` (or in build_hybrid.py), plus a rebuild.

### 4.4 Our own sources and Kaggle-controlled items

- **`eeshsaxena/qwen38-vllm0271-py312`** cannot vanish unless we delete it. The risk is a re-run (section 3).
  - If it ever had to be rebuilt, `work_2026-10-07/wheelhouse312/build312.py` holds the recipe (an internet-on CPU kernel).
  - `nisshokuitsuki/cpython-312-standalone` (MINER_ASSETS P1, CPython 3.12.15) is a public interpreter alternative.
- **Competition source:** no fallback is needed or possible.
- **Docker pin:** if Kaggle ever retired the digest, there would be no cheap fallback.
  - sorokin's site-packages are cp311 builds against torch 2.8.0 in this image (for example `flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so`), so a newer image would most likely break the NVARC phase.
  - The digest is about a year old and still ran on 10-26 and 10-27, so this is not a realistic 4-day risk.

## 5. What to do

1. **Friday, and right before every Saturday-to-Monday push:** `python -P work_2026-10-27/inputs_check.py`, and push only on `RESULT ALL PASS`.
2. **Do not re-run** `eeshsaxena/qwen38-vllm0271-py312` before 11-02.
3. **If the 27B source FAILs:** switch to dangkhoa2016 (4.1). The switch costs one metadata line plus the rebuild.
4. **If a sorokin source FAILs:** there is no clean fallback. Stop and ask Eesh. A pre-made frozen copy (4.2 / 4.3) is the only cheap guard.
   - For the utility kernel, the emergency stand-in is the mirzamilanfarabi fork (4.3.1), after G-C and an NVARC-phase check.
   - For the 4B model there is none.
   - Making one is optional insurance, and it is Eesh's call because it means pushing new kernels.
   - Ranked by impact: the 4B copy, which is CPU-only and costs zero GPU quota if CPU attach works; then the utility-kernel copy, which needs about 10-15 min of GPU quota after the reset.

## Appendix: sorokin v2 site-packages (97 packages, from the output listing's dist-info dirs)

These are the pins a faithful rebuild of 4.3 would need. Besides the packages, the top level holds:
- `flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so`;
- `pip_install_unsloth_flash_patch.py`;
- `qwen3.patch`;
- the patched `unsloth/models/qwen3.py`.

```
accelerate==1.11.0 aiohappyeyeballs==2.6.1 aiohttp==3.13.2 aiosignal==1.4.0 attrs==25.4.0 bitsandbytes==0.48.2
certifi==2025.10.5 charset_normalizer==3.4.4 contourpy==1.3.3 cut_cross_entropy==25.1.1 cycler==0.12.1 datasets==3.6.0
diffusers==0.35.2 dill==0.3.8 docstring_parser==0.17.0 filelock==3.20.0 flash_attn==2.8.2 fonttools==4.60.1
frozenlist==1.8.0 fsspec==2025.3.0 hf_transfer==0.1.9 hf_xet==1.2.0 huggingface_hub==0.36.0 idna==3.11
importlib_metadata==8.7.0 jinja2==3.1.6 joblib==1.5.2 kiwisolver==1.4.9 markdown_it_py==4.0.0 markupsafe==3.0.3
matplotlib==3.10.6 mdurl==0.1.2 mpmath==1.3.0 msgspec==0.19.0 multidict==6.7.0 multiprocess==0.70.16 networkx==3.5
numpy==2.2.6 nvidia_cublas_cu12==12.8.4.1 nvidia_cuda_cupti_cu12==12.8.90 nvidia_cuda_nvrtc_cu12==12.8.93
nvidia_cuda_runtime_cu12==12.8.90 nvidia_cudnn_cu12==9.10.2.21 nvidia_cufft_cu12==11.3.3.83 nvidia_cufile_cu12==1.13.1.3
nvidia_curand_cu12==10.3.9.90 nvidia_cusolver_cu12==11.7.3.90 nvidia_cusparse_cu12==12.5.8.93 nvidia_cusparselt_cu12==0.7.1
nvidia_nccl_cu12==2.27.3 nvidia_nvjitlink_cu12==12.8.93 nvidia_nvtx_cu12==12.8.90 packaging==25.0 pandas==2.3.3
peft==0.17.1 pillow==12.0.0 propcache==0.4.1 protobuf==6.33.0 psutil==7.1.2 pyarrow==22.0.0 pygments==2.19.2
pyparsing==3.2.5 python_dateutil==2.9.0.post0 pytz==2025.2 pyyaml==6.0.3 regex==2025.10.23 requests==2.32.5 rich==14.2.0
safetensors==0.6.2 scikit_learn==1.7.2 scipy==1.16.3 sentencepiece==0.2.1 setuptools==80.9.0 shtab==1.7.2 six==1.17.0
sympy==1.14.0 threadpoolctl==3.6.0 tokenizers==0.21.4 torch==2.8.0 torchao==0.14.1 torchvision==0.23.0 tqdm==4.67.1
transformers==4.55.4 triton==3.4.0 trl==0.22.2 typeguard==4.4.4 typing_extensions==4.15.0 tyro==0.9.35 tzdata==2025.2
unsloth==2025.9.7 unsloth_zoo==2025.9.9 urllib3==2.5.0 wheel==0.45.1 xformers==0.0.32.post2 xxhash==3.6.0 yarl==1.22.0
zipp==3.23.0
```
