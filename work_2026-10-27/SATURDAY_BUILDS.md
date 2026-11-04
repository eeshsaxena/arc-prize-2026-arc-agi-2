# Saturday 10-31 builds (WP-1)

Built 2026-10-27 23:2x UTC by WP-1 (GOLD2_PLAN sections 5.1, 5.2.4, 5.4). Nothing was pushed or submitted.
The four X1-T builds (QWEN_TEMP=1.0, section 1.3) were added 2026-10-28 ~05 UTC; the first four came out byte-identical.

- **Four candidates are prebuilt, each in its own dir and under its OWN new kernel slug** (critic 5.1), so two versions of `arc-agi2-hybrid-v4b` never run at once.
- **Rebuild and re-verify** all eight (the four below + the four T builds of section 1.3) with `python work_2026-10-27/make_saturday_builds.py`:
  - run it after any change to `work_2026-10-07/hybrid/qwen_phase.py`, for example a rehearsal fix;
  - it then rewrites the dirs and `saturday_builds.json`, and the table below must be updated from that file.
- **Verify only** with `python work_2026-10-27/make_saturday_builds.py --check-only`, right before every push.
- Both modes print `RESULT ALL PASS` (verified 10-27; with the T builds 10-28: --check-only 93 checks, 0 FAIL).
- `hybrid_nb/` was saved before the builds and restored after them: 0b0c5117 / 62e48479, the v7.1 build, as before.
- `hybrid_nb_b/` (version 7, 050e1c40) was not touched.

## 1. The builds

All four are built from `cd work_2026-10-07/hybrid` with `T_SWITCH_MIN=420 MAX_BATCHED=0` plus the flags below, with every other build flag cleared.

| Build | Flags | Dir | Kernel slug | Notebook sha256 | Embedded qwen_phase.py sha256 | Embedded holder sha256 | Cells |
|---|---|---|---|---|---|---|---|
| **v7.3** | `ROUTE_ORDER=r1 INLINE_COMMIT=1` | `work_2026-10-27/v73_build/` | `eeshsaxena/arc-agi2-hybrid-v73` | `1b27e0a28e9c658458b6b645b287d4a805f559c83c1adeac99520f7f6dd49566` | `2c8e552c3c8febd6511feeab56196a437d0b2fdc308e407ef8a59c3e7ac1ead5` | `3e93158af60ff646a5083a68400347e32ac61b4c5f9e3af91386b8077efcdbf0` | 12 |
| **v7.4** | `ROUTE_ORDER=r1 INLINE_COMMIT=1 ROWS8=1` | `work_2026-10-27/v74_build/` | `eeshsaxena/arc-agi2-hybrid-v74` | `50db52a277f55d8f158e83f68306bab85116ec6d11b698fa3e51c66b1b281924` | `2c8e552c...` (same) | `3e93158a...` (same) | 12 |
| **v7.3-noTB** | `ROUTE_ORDER=r1` | `work_2026-10-27/v73notb_build/` | `eeshsaxena/arc-agi2-hybrid-v73notb` | `b84bb2540593d16771b8093e079f12b185bf2803d8fdaf695bb15788c3483872` | `2c8e552c...` (same) | none | 11 |
| **v7.4-noTB** | `ROUTE_ORDER=r1 ROWS8=1` | `work_2026-10-27/v74notb_build/` | `eeshsaxena/arc-agi2-hybrid-v74notb` | `45768f38c5a98b4b112fe04fac007a52e7aa20f3b2c1053e9016467648db75d1` | `2c8e552c...` (same) | none | 11 |

Each dir holds:
- `arc-agi2-hybrid-v4.ipynb`;
- `kernel-metadata.json`: hybrid_nb_b's file byte for byte, apart from `"id"` and `"title"`. That means the same docker image, sources, models and `NvidiaL4`, private, and no internet.

The kernel-metadata sha256 values are:
- v73: 8f59ae33;
- v74: 4a98a94f;
- v73notb: 30a16dd9;
- v74notb: 624ca636.

### 1.1 What was checked (make_saturday_builds.py, all PASS)

- **Embedded qwen_phase.py:**
  - The cell text after `%%writefile qwen_phase.py` equals the current `work_2026-10-07/hybrid/qwen_phase.py` (sha 2c8e552c) byte for byte, in all four.
  - It also equals the rehearsal kit's copy (`gold_rental/kit_v73/build_info.json`).
  - The file did not change during the run.
- **Holder (TB builds):**
  - Executed into a temp file, the holder cell (cell 10) writes 26,200 bytes with sha 3e93158a.
  - That is TB_PATCHED_SHA, which equals both `forge/outside-in/thinking_budget_state_patched.py` and the kit's holder.
- **noTB builds:** there is no holder cell, and no `--inline-commit` or `--tb-patch` appears outside qwen_phase.py's own source.
- **Rehearsal identity:**
  - v73_build's notebook sha **equals the rehearsal kit's v7.3 notebook** (kit_v73/build_info.json `build_v73`, 1b27e0a2), and the commit qwen_extra strings are equal too.
  - So the running rehearsal (wf_d9130a9d-353) exercises exactly the qwen_phase.py and holder that v73_build and v74_build carry.
  - The rehearsal does not cover ROWS8, which is NVARC's cell 5. G-R and G-C cover that.
- **argparse:** both qwen_extra strings of every build parse with the embedded qwen_phase.py's own argparse.
  - Rerun: qwen_phase's defaults plus `route_order r1`, with `inline_commit True` (TB builds) or `False` (noTB builds) and `tb_patch /kaggle/working/thinking_budget_state_patched.py`.
  - Commit: version 7's commit args, parsed by the same argparse, plus the same three values. That gives max_outputs 24, probe, abort_at 6144, sweep_margin 480, admit_margin 300, min_start 600, max_num_batched_tokens 0, harness off and prefix_cache off.
- **Pairs:**
  - v7.4 equals v7.3, and v7.4-noTB equals v7.3-noTB, apart from cell 5.
  - Cell 5 is the same in v7.4 and v7.4-noTB.
  - v7.3 differs from v7.3-noTB only by the holder cell and ` --inline-commit --tb-patch ...` in both qwen_extra strings.
- **Notebook metadata** and every paired cell's non-source fields equal version 7's.

### 1.1b Build tests (run 10-27 after the builds, CPU)

| Test | Result | Notes |
|---|---|---|
| `test_rows8.py` | 37/37 ALL PASS | |
| `test_v73_inline.py` | 87/87 ALL PASS | about 5 min |
| `test_v8_build.py` | 36/40 | The 4 FAILs are the known stale notebooks: v8_build/ and v8a_build/ (dead Mode R / A) embed qwen_phase.py 061a9623, not the current 2c8e552c. Its hybrid_nb/, hybrid_nb_b/ and builder-identity checks PASS. |

Re-run 10-28 after the QWEN_TEMP flag (CPU): `test_qwen_temp.py` 25/25 (Python 3.14 and 3.12), `test_rows8.py` ALL PASS, `test_rows8_merged.py` ALL PASS, `test_v73_inline.py` ALL PASS, `test_v8_build.py` 36/40 (the same 4 stale FAILs), `test_v73_rehearsal.py` 28/28.
- `test_v73_rehearsal.py` needs `C:/Users/eeshs/AppData/Local/Programs/Python/Python312/python.exe`. Its dry runs use `python -I`, and under Python 3.14 transformers is only in the user site, which `-I` hides (8 FAILs, `ModuleNotFoundError: transformers`).
- QWEN_TEMP unset: the old and new build_hybrid.py give byte-identical notebooks, metadata and stdout on 10 recipes (bare default, 420/0, HARNESS R and A, FP8CFG, PREFIX_CACHE, ROWS8, ROUTE_ORDER r1 and v7, INLINE_COMMIT + ROWS8 + FP8CFG).

### 1.2 Cell by cell against version 7

The version 7 reference is `v7_snapshot/hybrid_nb_b_v7/`, which equals `hybrid_nb_b/` byte for byte (sha 050e1c40, 11 cells). Line counts are from version 7 to the build.

| Cell (v7 index) | v7.3 | v7.4 | v7.3-noTB | v7.4-noTB |
|---|---|---|---|---|
| 0-4, 6-8 (NVARC, markdown) | identical | identical | identical | identical |
| 5 `arc_solver.py` | identical | ROWS8 patch, +151/-54 lines (rows8_batches, rows8_dfs, per-task retry; compiles) | identical | the same ROWS8 patch |
| 9 `qwen_phase.py` | v7's (e9af5b5a) -> current (2c8e552c), +1399/-37 lines | same | same | same |
| new, before the run cell | holder cell (cell 10; writes `/kaggle/working/thinking_budget_state_patched.py`) | same holder cell | none | none |
| 10 run cell | cell 11; only the two qwen_extra strings differ (+2/-2 lines) | same as v7.3 | cell 10; only the two qwen_extra strings differ | same as v7.3-noTB |

The qwen_extra strings in the run cell are below. In version 7 the rerun string is `""` and the commit string is the v7 commit string with a trailing blank.

- **v7.3 and v7.4:**
  - rerun: `--route-order r1 --inline-commit --tb-patch /kaggle/working/thinking_budget_state_patched.py`
  - commit: `--max-outputs 24 --min-start 600 --admit-margin 300 --probe --sweep-margin 480 --abort-at 6144 --route-order r1 --inline-commit --tb-patch /kaggle/working/thinking_budget_state_patched.py`
- **v7.3-noTB and v7.4-noTB:**
  - rerun: `--route-order r1`
  - commit: `--max-outputs 24 --min-start 600 --admit-margin 300 --probe --sweep-margin 480 --abort-at 6144 --route-order r1`

### 1.3 X1-T builds: the same four at QWEN_TEMP=1.0 (added 10-28)

`build_hybrid.py` has a new build flag, `QWEN_TEMP=<float in [0.0, 2.0]>` (plain decimal; unset or '' = the build above, byte for byte):
- It is a BUILD-TIME patch of the embedded qwen_phase.py (cell 9) only. `work_2026-10-07/hybrid/qwen_phase.py` on disk keeps 0.6 and its sha 2c8e552c, which the rehearsal kit tests.
- It changes the one request body in `Runner.stream` (`"temperature": 0.6` -> `1.0`). Every Qwen request goes through it: stage 1, the two-stage commit, the TB inline request and its fallback commit, PROBE_TB, the harness generator.
- It adds one log line right after `model ...`: `QWEN_TEMP: temperature 1.0 on every request (version 7: 0.6; top_p 0.95, top_k 20 unchanged)`.
- The build refuses a bad value, and a qwen_phase.py with a second temperature, a second request site (`.post(`), no `"temperature": 0.6` literal or a moved `model ...` line.

| Build | Flags | Dir | Kernel slug | Notebook sha256 | kernel-metadata sha256 | T 0.6 twin |
|---|---|---|---|---|---|---|
| **v7.3-T** | `ROUTE_ORDER=r1 INLINE_COMMIT=1 QWEN_TEMP=1.0` | `work_2026-10-27/v73t_build/` | `eeshsaxena/arc-agi2-hybrid-v73t` | `cfc5dd60a18bdc0332a61571013a274cd9aab4adc066d146e51678130ba25576` | `225a689b...` | v73_build |
| **v7.4-T** | `ROUTE_ORDER=r1 INLINE_COMMIT=1 ROWS8=1 QWEN_TEMP=1.0` | `work_2026-10-27/v74t_build/` | `eeshsaxena/arc-agi2-hybrid-v74t` | `a53c2ca7446896ecb7acaa0f7a7f42f11991ea2ba389161c14faaaf30122fd6e` | `03e2164a...` | v74_build |
| **v7.3-noTB-T** | `ROUTE_ORDER=r1 QWEN_TEMP=1.0` | `work_2026-10-27/v73notb_t_build/` | `eeshsaxena/arc-agi2-hybrid-v73notbt` | `8e4e4f9ad97f321becb64d3d76c434bcb1e323c2ffec2e45e64aed26f0f31974` | `c3c459a4...` | v73notb_build |
| **v7.4-noTB-T** | `ROUTE_ORDER=r1 ROWS8=1 QWEN_TEMP=1.0` | `work_2026-10-27/v74notb_t_build/` | `eeshsaxena/arc-agi2-hybrid-v74notbt` | `9679baa5efa703a532384a85540a43e900f32df8bc011f091f51cecf30a702bd` | `bcaef9db...` | v74notb_build |

- Embedded qwen_phase.py: sha `925d990952a329f3...` in all four. With the temperature and the log line reverted it is 2c8e552c, the file and the kit's, byte for byte (checked).
- Holder (T TB builds): the same cell 10, sha 3e93158a.
- **Each T build equals its T 0.6 twin apart from cell 9**, and cell 9 differs only by the temperature value on the request-body line and the one log line. The notebook metadata is equal.
- **kernel-metadata.json equals the twin's apart from `"id"` and `"title"`**, byte for byte otherwise (same image, sources, models, `NvidiaL4`, private, no internet).
- Every other check of section 1.1 (argparse of both qwen_extra strings, run cell vs version 7, ROWS8 cell 5, no TB trace in the noTB builds) passes for the T builds too.
- Tests: `v8_tests/test_qwen_temp.py` (item (n) of run_all_v8.py). Scratch builds: unset / '' == the four prebuilt notebooks and the version-7 notebook; set == only the temperature + log line; bad values refused. Runtime against `v8_common.FakeServer`: every request at 1.0 with TB off and on (stage 1, two-stage commits, PROBE_TB, the in-stream commit, a fallback commit), and request bodies, records, submission and log lines equal to the T 0.6 run apart from the temperature and the one log line.
- **Use only on an X1-T GO** (`x1t_kaggle/x1tk_readout.py`, X1TK_PREREG.md). Per critic 5.2.1 a T build then replaces its twin only after its OWN G-C commit run passes (the twin's G-C does not cover it; saturday_go.py requires the T build's own PASS) AND the speed rule (c) passes (X1TK_PREREG.md "Speed rule", pre-registered 10-28: X1-T-K rho x the T commit's decode tok/s / its twin's >= 1.10, `v8_tests/t_speed_check.py`); the branch itself is in SATURDAY_RUNBOOK2.md 4.3 / saturday_go.py.

## 2. Push commands (NOT run; each push starts a commit run that bills GPU quota)

Run these from the repo root (`C:/Users/eeshs/Downloads/arc-prize-2026`).

**Before each push:**
- `python work_2026-10-27/make_saturday_builds.py --check-only` must print `RESULT ALL PASS`.
- Do the source check of critic 5.2.8, below.

| Build | Push | Status | Fetch the commit output when COMPLETE |
|---|---|---|---|
| v7.3 | `kaggle kernels push -p work_2026-10-27/v73_build` | `kaggle kernels status eeshsaxena/arc-agi2-hybrid-v73` | `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v73 -p work_2026-10-27/v73_commit` |
| v7.4 | `kaggle kernels push -p work_2026-10-27/v74_build` | `kaggle kernels status eeshsaxena/arc-agi2-hybrid-v74` | `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v74 -p work_2026-10-27/v74_commit` |
| v7.3-noTB | `kaggle kernels push -p work_2026-10-27/v73notb_build` | `kaggle kernels status eeshsaxena/arc-agi2-hybrid-v73notb` | `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v73notb -p work_2026-10-27/v73notb_commit` |
| v7.4-noTB | `kaggle kernels push -p work_2026-10-27/v74notb_build` | `kaggle kernels status eeshsaxena/arc-agi2-hybrid-v74notb` | `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v74notb -p work_2026-10-27/v74notb_commit` |
| v7.3-T | `kaggle kernels push -p work_2026-10-27/v73t_build` | `kaggle kernels status eeshsaxena/arc-agi2-hybrid-v73t` | `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v73t -p work_2026-10-27/v73t_commit` |
| v7.4-T | `kaggle kernels push -p work_2026-10-27/v74t_build` | `kaggle kernels status eeshsaxena/arc-agi2-hybrid-v74t` | `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v74t -p work_2026-10-27/v74t_commit` |
| v7.3-noTB-T | `kaggle kernels push -p work_2026-10-27/v73notb_t_build` | `kaggle kernels status eeshsaxena/arc-agi2-hybrid-v73notbt` | `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v73notbt -p work_2026-10-27/v73notbt_commit` |
| v7.4-noTB-T | `kaggle kernels push -p work_2026-10-27/v74notb_t_build` | `kaggle kernels status eeshsaxena/arc-agi2-hybrid-v74notbt` | `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v74notbt -p work_2026-10-27/v74notbt_commit` |

The four T slugs were not checked against Kaggle (no Kaggle call on 10-28); like the other four they should not exist yet.

- **The slugs do not exist yet** (checked 10-27 23:2x UTC):
  - `kaggle kernels status` on each of them returns "Permission 'kernels.get' was denied", while `arc-agi2-hybrid-v4b` reads COMPLETE;
  - `kaggle kernels list --mine --search arc-agi2-hybrid` lists only v4 and v4b.
  - So the first push of each creates a new private kernel.
- **The output log** is `<slug>.log`, for example `arc-agi2-hybrid-v74.log`. The readouts find any `*.log` other than vllm_server.log, so the new names need no flag.
- **The HANDOFF runbook step 1(b)** says to copy to `hybrid_nb_b/` and push that dir. That step is superseded by critic 5.1: push the build dir under its own slug instead, and leave `hybrid_nb_b/` as version 7.

**Submitting a build (each submission only with Eesh's OK; not run).** Added by the WP-1 review, 10-27 23:5x UTC.
- The kernel version to submit is the one its push prints ("Kernel version N successfully pushed"). On a new slug that is 1, unless the dir was pushed again.
- **Direct:** `kaggle competitions submit arc-prize-2026-arc-agi-2 -k eeshsaxena/<slug> -v <N> -f submission.json -m "<slug minus arc-agi2-> version <N>: <what>"`, as version 7 was submitted.
- **Poller:** `bash work_2026-10-07/hybrid/submit_poller.sh <N> 30 <slug>`, for example `bash work_2026-10-07/hybrid/submit_poller.sh 1 30 arc-agi2-hybrid-v74`.
  - For a second draw of a version already submitted (S2 / S3), add the draw number: `... 1 30 arc-agi2-hybrid-v74 2`. Without it the poller's "already submitted" check matches S1's tag and exits.
  - Tested against a stub kaggle CLI (no Kaggle call): the tag is `hybrid-v74 version 1` (`... draw 2`), and it never matches the noTB slugs.
- **Never pass these builds' version without the slug.** The slug defaults to `arc-agi2-hybrid-v4b`, so `submit_poller.sh 1` would submit v4b version 1, an old hybrid. `submit_hybrid.sh` is v4b-only as well; do not use it.

**Source check (critic 5.2.8)**, read-only. On Friday, and again right before every push, run:

```
kaggle models instances versions files mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1 --page-size 5
kaggle models instances versions files sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1 --page-size 5
kaggle kernels list --user sorokin --search pip-install-unsloth-flash-patch
kaggle kernels list --mine --search qwen38-vllm0271-py312
```

- On 10-27 at 23:2x UTC, all four sources were present: both models list their files, and both kernels are listed.
- If one is gone, stop: do not push, and ask Eesh.

**Push order (critic 5.1 and 5.4; the reset time is [U]):**
- **At the reset, push two kernels:**
  - K1 = the rows8 bench (`cd work_2026-10-27/forge/nvarc-stage/kaggle_bench && kaggle kernels push -p .`);
  - K4 = **v7.4**.
- **K2 = v7.3:**
  - push it at once if a third GPU session can run, otherwise when K1 frees;
  - it is needed only if G-R or v7.4's G-C fails.
- **noTB builds:** push one only on the 5.2.4 branch (section 3.3).

## 3. Commit readouts per build

The readouts are CPU-only and make no Kaggle call. Their default baseline is `work_2026-10-23/v4b_v7_commit`, version 7's own commit test.

| Build | Readout (all must end `=> PASS`) |
|---|---|
| v7.3 | `python work_2026-10-27/v8_tests/v8_commit_readout.py work_2026-10-27/v73_commit --mode off --expect-route-order r1 --inline-commit` |
| v7.4 | `python work_2026-10-27/v8_tests/v8_commit_readout.py work_2026-10-27/v74_commit --mode off --expect-route-order r1 --inline-commit`, then `python work_2026-10-27/v8_tests/rows8_commit_check.py work_2026-10-27/v74_commit` |
| v7.3-noTB | `python work_2026-10-27/v8_tests/v8_commit_readout.py work_2026-10-27/v73notb_commit --mode off --expect-route-order r1` |
| v7.4-noTB | `python work_2026-10-27/v8_tests/v8_commit_readout.py work_2026-10-27/v74notb_commit --mode off --expect-route-order r1`, then `python work_2026-10-27/v8_tests/rows8_commit_check.py work_2026-10-27/v74notb_commit` |
| a T build | its twin's readout(s) on `<dir>_commit` as above, plus the temperature line: `grep -c "QWEN_TEMP: temperature 1.0 on every request" <commit dir>/*.log` must print 1 (a T 0.6 build prints 0). v8_commit_readout.py does not read this line. |

### 3.1 What the readout covers in off mode

Off mode is G-C for a harness-off build (FORGE_PLAN section 3). It checks:
- version 7's criteria;
- 1a: NVARC pass-A-only score 3.0;
  - **Read a 1a FAIL by its value before branching (added by the WP-1 review).** The readout PASSes only exactly 3.0, WARNs at 2.5 and FAILs everything else, including a HIGHER score.
  - The score is noisy: the v6 and version 7 commits have identical NVARC cells (v7 = v6 minus a Qwen-side flag) and read 2.5 and 3.0. The v4 and v5 commits also read 2.5.
  - So 1a at 3.5 or 4.0 is not a failure: treat it as PASS and judge the rest of G-C. At 2.0 or below it stays a FAIL, as pre-registered.
  - This holds for every build, not only ROWS8. The readout's own rule (`nv == GC_NVARC`) is not changed here.
- 1b: hybrid >= NVARC-only;
- 3b: 24/24 parsed. Not counted (3.4): an A1 abort that keeps NVARC's candidate (no commit by design), and in a TB run a known defect-1 record (3c WARNs). At least 1 record must parse;
- G1: the run completes. **A Traceback alone WARNs.** This is the G-TB1 gotcha: vLLM's optional deep_gemm import probe logs a WARNING-level Traceback at startup, even in stock version 7.
- G2: submission.json valid;
- G3: routed count equal to version 7's;
- G4: garbage 0;
- G5: no 'sweep timed out';
- G6: server args as version 7's. reasoning_config is ignored for TB runs, because TB7 checks it.
- G7: route order r1 (from `--expect-route-order r1`);
- H0: harness off;
- T1-T3 (INFO) and R1: the route-order line, with 0 route() exceptions.

### 3.2 How the TB checks apply

**TB builds (v7.3, v7.4):** `--inline-commit` makes TB0-TB7 mandatory, so TB0 FAILs if the log has no `inline commit:` line.

| Check | What it requires |
|---|---|
| TB0 | `inline commit: ON` |
| TB1 | `PROBE_TB OK`. SKIP WARNs, FAIL or a missing line FAILs. |
| TB2 | The final summary line: exact == forced, fallbacks 0, guard on. Forced 0 WARNs. |
| TB3 | No TB-off line mid-run. |
| TB4 | Every forced record has `tb_exact` with `tb_p0`, and there is no `tb_fallback`. This is the runbook's "phrase at the budget in every forced record". |
| TB5 | Streamed token_ids: the probe got more than 0 ids, and no record was re-tokenized. On PROBE_TB SKIP (its line has no id count): at least 1 TB record classified on streamed ids instead (3.4). |
| TB6 | No ENGINE_DEATH or ENGINE_RESTART. Lost streams on a live server, or a `watchdog error` line, WARN. |
| TB7 | The server ran with `--reasoning-config`, ending in TB_PHRASE. INFO when TB was off at start, or when the TB server did not come up and the plain restart's log replaced its log (3.4). |

**noTB builds:**
- Run the readout without `--inline-commit`. A noTB run logs no `inline commit:` line, so no TB line appears.
- If TB lines do appear, a TB notebook ran under a noTB slug. Stop and re-check the dir with `--check-only`.

**ROWS8 builds (v7.4, v7.4-noTB):** `rows8_commit_check.py` reads the G-C ROWS8 line from the notebook log, which v8_commit_readout.py does not read.

| Check | What it requires | On failure |
|---|---|---|
| R1 | 36a08778 DFS <= 680 s (0.82 x 832) and total < 1,000 s | FAIL |
| R2 | The other 3 tasks' totals <= 1.10 x version 7's. Faster is fine; this is my reading of "within +-10%". | FAIL |
| R3 | At least one `rows8: 8 rows` line | FAIL |
| R4 | No rows8 OOM or failure-fallback line | WARN |

How rows8_commit_check.py was checked:
- DFS is the sum per rank of `decoding` to the next scoring / decoding / allocated-for-inference line.
- On version 7's own commit it reproduces 36a08778 = 832.2 s and total 1142.5 s.
- Version 7 itself therefore FAILs R1 and R3, as it should.
- **R1 is an absolute bound on one draw (WP-1 review note, gate unchanged).** 36a08778's DFS read 846 / 791 / 895 / 832 s in the v4-v7 commits (mean 841, sd about 43 s).
  - At a true DFS ratio of 0.75, R1 passes about 94% of the time; at 0.80 about 58%; at 0.82, G-R's cut, about 39%.
  - So an R1 FAIL after a G-R pass near 0.82 can be noise. The table in 3.3 still sends S1 to v7.3 then.

### 3.3 Pre-registered branches (critic 5.1 and 5.2.4)

| Outcome | S1 (each submission only with Eesh's OK) |
|---|---|
| G-R passes and v7.4's G-C passes (both readouts) | **v7.4** |
| G-R fails, or v7.4's G-C fails for a reason other than TB0-TB5, and v7.3's G-C passes | **v7.3** |
| v7.4's G-C passes everything except TB0-TB5, and G-R passes | push **v7.4-noTB**; S1 = v7.4-noTB if its own G-C passes |
| v7.3's G-C passes everything except TB0-TB5 (S1 would otherwise be v7.3) | push **v7.3-noTB**; S1 = v7.3-noTB if its own G-C passes |

- **Why the noTB branch exists:** "TB0-TB5 only" is the streamed-token_ids failure. PROBE_TB FAILs and TB switches off, so qwen_phase runs version 7's two-stage loop and the run itself is healthy.
- **Cost:** one extra commit, about 1.5 h of wall time.
- **1a above 3.0 is not a G-C failure** in any row (section 3.1). Without this, a lucky NVARC draw on v7.4 would send S1 to v7.3.
- **Row order since the 10-28 final review (before any result):** saturday_go checks row 2 (v7.3) BEFORE row 3, to match Eesh's approved wording of 10-28 ~12:50 UTC ("S1 = v7.4 if G-R and its own G-C pass, else v7.3, else noTB"). So v7.4 failing only on TB0-TB5 with G-R PASS and v7.3 PASS now gives v7.3 at once (EV +0.53 vs +0.55 for v7.4-noTB, no extra commit); v7.4-noTB is used only when v7.3 is out too. Runbook 4.1.
- **No row passes** (v7.3 and the matching noTB build both fail, or a FAIL that is not TB_ONLY, e.g. TB6 ENGINE_DEATH): there is no pre-registered S1. Ask Eesh.
- **S2 / S3:** a second draw of S1's config once S1 lands and G-H passes (GOLD2_PLAN 5.4). If S1 is unhealthy, runbook 4.4 applies since Eesh's 10-28 scope ("further draws of the best healthy config"): ask Eesh. decide names v7.3 as the fallback but prints no command.

### 3.4 Real-TB fixtures and the pre-registered readout rules (FIXTURES, 2026-10-28 ~13:00-14:00 UTC)

Why: until 10-28 the G-C readouts were tested on version 7's real commit and on hand-edited copies of it. Those copies
never held what a real TB run writes. A false FAIL on Saturday pushes S1 down the 4.1 chain (or to "ask Eesh"); a false
PASS ships a broken config. Every rule below was written down before the fixed readouts ran on the mutations; the
unfixed verdicts are in the table for comparison.

**Fixtures** (`work_2026-10-27/v8_tests/fixtures/`, built by `make_realtb_fixtures.py`; `--check` rebuilds them from
the sources into a temp dir and compares byte for byte; `realtb_provenance.json` holds the source sha256 values):
- `v73_commit_realtb/`: version 7's real Kaggle commit (`work_2026-10-23/v4b_v7_commit`: NVARC, `[storage]`, commit
  eval, the 4x L4 server log, the qwen clock) with the REAL TB artifacts of the 10-28 rehearsal R1
  (`gold_rental/v73_rehearsal_out/v73/R1_v73`) grafted in:
  - its `route order r1`, `inline commit: ON` and `PROBE_TB OK ... 788 ids` lines, plus the guard and summary lines in
    its format, at version 7's clock;
  - version 7's 24 records rewritten as qwen_phase's classify_tb writes them (R1's field order). Every record has
    `tb: true`. The 8 forced records get the phrase exactly at p0 = cap - 1, `stage1 = p0 + 20` and `finish: stop`
    (R1: true on all 11 of its forced records). The final merge's token count is recomputed from them;
  - R1's `ReasoningConfig(...)` in the server's non-default args;
  - a timing file: R1's start line plus version 7's PROBE_STAGE2 commit.
- `v74_commit_realtb/`: + ROWS8. Rank 2's 36a08778 decode is rebuilt the way rows8_batches pairs it (8 four-row
  batches become 4 eight-row batches, pairs (0,5) (1,4) (2,7) (3,6)), each at 0.75 x the two halves' DFS. That gives
  DFS 624 s and a total of 934 s. Each merged batch gets a `rows8: 8 rows, ctx 2695, window ...s, dfs ...s` line in
  build_hybrid's format. The other tasks are unchanged.
- `v73t_commit_realtb/`: + build_hybrid's `QWEN_TEMP: temperature 1.0 ...` line after the `model ...` line. The server
  log is identical, so Q = 1.000 against v73.
- `realtb_mut/m01..m20/`: one mutation each (table below).
- Test: `v8_tests/test_v73_realtb.py`, item (t) of run_all_v8.py. Each dir goes through saturday_go's own
  `readout_cmds` and `verdict_of`.

**Pre-registered rules** (code in v8_commit_readout.py and t_speed_check.py):
1. **3b / 3c, qwen_phase defect 1 (HANDOFF 10:30 UTC).**
   - The defect: A1's `--abort-at` check counts the whole budgeted request, so with a cap within 19 tokens below
     6144 it fires INSIDE the server's forced phrase.
   - Signature in the records (`defect1()`): a TB record (`tb: true`) with mode `aborted`, finish `a1_abort` and stage1
     in [p0, p0 + 19], where p0 = cap - 1.
   - R1 checks it: its 13 such records sit at p0 + 16 / p0 + 17, and their tb_stream events have t_p0 set and
     t_phrase null.
   - Classified as the KNOWN DEFECT, not as a TB failure and not as a G-C failure:
     - it is not counted in 3b;
     - a 3c line WARNs and names each record;
     - 3c never FAILs.
   - Why:
     - it is commit-only, because the rerun has no `--abort-at`;
     - it lives in qwen_phase 2c8e552c, which must not change;
     - a G-C cap is ~17.7K, so it is near impossible on Saturday anyway.
   - Outside a TB run the same shape FAILs 3b.
2. **3b, NVARC-candidate aborts.**
   - An A1 abort with votes > 0 and no stage2 keeps NVARC's attempts and sends no commit (version 7's A1 design), so it
     is unparsed by construction. It is not counted, and 3b names it.
   - In the v4-v7 commits every routed output had votes 0, but a different NVARC draw (ROWS8 changes cell 5) can route
     a low-vote candidate. Before this rule that FAILed 3b, which is a false FAIL.
   - 3b still needs at least 1 parsed record.
   - A blank abort (votes 0) whose commit did not parse still FAILs (control m16).
3. **TB5 on PROBE_TB SKIP.**
   - The SKIP line carries no id count, so TB5 FAILed. Verdict TB_ONLY, which sends S1 to the noTB build: a false
     TB_ONLY.
   - Now, on SKIP, TB5 PASSes if at least 1 TB record was classified (natural / continued / forced, not requeued) and
     none is `retokenized`. classify_tb marks every record it read without streamed ids.
4. **TB7 and 2a after the TB server's plain-restart fallback at start.**
   - `start_server` opens vllm_server.log with "w", so the plain server's log replaces the TB server's. TB7 then
     FAILed (no reasoning_config), and TB7 is not in TB0-TB5.
   - 2a counted both starts (705 s in the fixture).
   - Before this rule the verdict was FAIL. It is now:
     - TB7 INFO;
     - 2a measured on the plain server's own start ("GPU memory used before the plain restart" -> "server up").
   - So the branch reads TB_ONLY (TB3 names the fallback), which is what 3.3's noTB row is for.
5. **TB6:** a `watchdog error (ignored)` line WARNs; it was PASS. No verdict changes.
6. **t_speed_check order guard.**
   - INVALID unless the T dir's notebook log has a `QWEN_TEMP: temperature <t>` line with t != 0.6, and the twin's has
     none.
   - Why: swapped arguments inverted Q, so a slower T run read as faster, a false PASS on a hand run.
   - saturday_go's call order was already right.

**Verdicts** (saturday_go.verdict_of on the real readouts; the "before" column is the readouts as they were at 13:00 UTC 10-28, before these fixes):

| Fixture | Models | Before | After (pre-registered) | Readout FAIL ids |
|---|---|---|---|---|
| v73 / v74 / v73t | good v7.3 / v7.4 / v7.3-T | PASS | PASS | none (0 WARN; rows8 0 WARN) |
| m01 | defect 1 (R1's records), votes 1 | FAIL | PASS | none; 3c + G3 WARN |
| m02 | defect 1 on blank aborts (1 unparsed) | FAIL | PASS | none; 3c WARN |
| m03 | a normal A1 abort of an NVARC candidate | FAIL | PASS | none; G3 WARN |
| m04 | PROBE_TB line missing | TB_ONLY | TB_ONLY | TB1, TB5 |
| m05 | PROBE_TB SKIP, forced records exact | TB_ONLY | PASS | none; TB1 WARN |
| m06 | holder sha refusal (TB off at start) | TB_ONLY | TB_ONLY | TB0, TB1, TB2, TB4, TB5 |
| m07 | TB server did not come up: plain restart at start | FAIL | TB_ONLY | TB1-TB5; G1 WARN |
| m08 | mid-run guard flip | TB_ONLY | TB_ONLY | TB2, TB3, TB4 |
| m09 | ENGINE_DEATH + plain restart + 8 requeued | FAIL | FAIL | 7b, TB2, TB3, TB6, TB7 |
| m10 | a stream lost on a live server | PASS | PASS | none; TB6 WARN |
| m11 | WARNING-level deep_gemm Traceback in vllm_server.log | PASS | PASS | none (lines identical to v73) |
| m12 | the same Traceback in the notebook log | PASS | PASS | none; G1 WARN |
| m13 | QWEN_TEMP line in a non-T build | FAIL | FAIL | none (saturday_go's QWEN_TEMP check) |
| m14 | no streamed token_ids | TB_ONLY | TB_ONLY | TB1, TB2, TB3, TB5 |
| m15 | TB lines split across Kaggle log entries | PASS | PASS | none |
| m16 | control: blank abort, commit unparsed | FAIL | FAIL | 3b |
| m17 | v7.4 without `rows8: 8 rows` lines | FAIL | FAIL | none; rows8 R3 FAIL |
| m18 | v7.4, PROBE_TB line missing | TB_ONLY | TB_ONLY | TB1, TB5 (rows8 PASS) |
| m19 | v7.4, one task's rows8 decode fell back | PASS | PASS | none; G1 WARN, rows8 R4 WARN |
| m20 | a T build without its QWEN_TEMP line | FAIL | FAIL | none (saturday_go's QWEN_TEMP check) |

- The R1 rehearsal dir itself: 3c WARNs on its 13 defect-1 records, and 3b PASSes on the 11 others. The NVARC-less
  rehearsal still FAILs 1a / 1b / 8a / G1, as before.
- t_speed_check on the pair:
  - v73t vs v73 at rho 1.25: PASS (Q 1.000, 65 matched lines);
  - a T run 15 % slower: 1.0625, FAIL;
  - swapped, a twin with a QWEN_TEMP line, or a T run without one: INVALID.
- **Not changed, for the TIMELINE owner / Eesh:** m09.
  - ENGINE_DEATH reads FAIL, as pre-registered: TB6 is not in saturday_go's TB_ONLY_IDS.
  - If a death on Kaggle were TB-caused (the patched holder), S1 would go v7.4 -> v7.3, which would likely die the
    same way, ending in "no pre-registered S1: ask Eesh" rather than the noTB row.

## 4. Open items that would change these builds

- **The v7.3 rehearsal is still running** (wf_d9130a9d-353; `gold_rental/v73_rehearsal_out/` was not there yet at build time).
  - If it finds a defect in qwen_phase.py, the file is fixed and all four builds are redone with `make_saturday_builds.py`.
  - The check "v73_build == the rehearsal kit's v7.3 notebook" will then FAIL. That is correct: the new builds are no longer what the rehearsal ran. Restage the kit (`gold_rental/kit_v73/make_kit_v73.py`) only if the fix is rehearsed again.
- **X1-T (critic 5.2.1, temperature 1.0):** the `QWEN_TEMP` flag now exists and the four T builds are prebuilt (section 1.3), so a GO needs no rebuild.
- **Other build dirs:**
  - `v8_build/` and `v8a_build/` (dead Mode R / A) still embed an older qwen_phase.py (061a9623). That is why test_v8_build.py has 4 stale-notebook FAILs.
  - They were not rebuilt, and none of them is a Saturday candidate.
