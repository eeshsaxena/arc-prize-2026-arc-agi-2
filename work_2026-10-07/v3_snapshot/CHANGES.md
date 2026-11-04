# arc-agi2-nvarc-v3: changes vs our LB 30.14 notebook (arc-agi2-nvarc-repro)

Nothing was pushed or submitted to Kaggle.

## Files

| File | What it is |
|---|---|
| `arc-agi2-nvarc-v3.ipynb` | The v3 notebook. Same 9 cells, same notebook/kaggle metadata and the same compact JSON layout as ours. |
| `kernel-metadata.json` | Copied from ours. `id` = `eeshsaxena/arc-agi2-nvarc-v3`, `title` = `arc-agi2-nvarc-v3`, `code_file` = `arc-agi2-nvarc-v3.ipynb`, `is_private` = true. **`id_no` is removed too** (see the note below). |
| `v3_extracted.py` | Every code cell joined into one file, with `# ===== CELL n =====` markers. |
| `v3_cells.diff` | Unified diff of the changed code cells (5, 6, 8) against ours. Cells 5 and 6 change 11 original lines; cell 8's original block is re-indented inside a try (same statements except the guarded loader and the atomic write). Everything else is added. |
| `cells/`, `cells_orig/`, `build.py` | The cell sources (v3 and ours). `py -3.12 build.py` rebuilds the notebook, the metadata and the extracted file from `cells/`. |
| `cells_v3_pre_review/` | The v3 cells before the review round (for diffing the review fixes). |
| `tests/` | CPU-only test suite: `py -3.12 tests/run_all.py`. See "Verification". |

**Why `id_no` is removed.** Our metadata has `"id_no": 133950120`, the numeric id of the existing repro kernel. The Kaggle CLI prefers `id_no` over `id`. If it stayed, `kaggle kernels push` would add v3 as a new version of the 30.14 kernel (and retitle it) instead of creating `eeshsaxena/arc-agi2-nvarc-v3`. Removing it is the only change beyond the four fields in the spec. If you really do want v3 pushed onto the old kernel, add `id_no` back.

## Cell-by-cell

Cells 1, 2, 3 (`arc_loader.py`), 4 (`arc_decoder.py`) and 7 (the `!python starter.py` launch line) are byte-identical to ours. So are `global_end_time = start + 12h - 600 s`, the model path, the LoRA config, the TTT augmentation (n=16, 128 sequences), the per-task decode cap of 1200 s, the 540 s DFS window and `score_kgmon` selection.

### Cell 0 (markdown)
- Adds a short English "v3" section at the top. The original text follows unchanged. This has no runtime effect.
- The v3 section ends with a note that the Chinese v38 text's claim (starter.py, result writing, queue strategy and submission logic unchanged) applies to v38 only, so the notebook no longer contradicts itself.

### Cell 5 (`arc_solver.py`): worker parametrised, pass A unchanged
- New `PASS_A_CFG` dict. It holds exactly the original literals: `lora_seed=42`, `train_aug_seed=1`, `eval_aug_seed=2`, `n_eval_aug=2`, `min_prob=0.2`, `score_seed_off=0`, `out_dir="/kaggle/inference_outputs"`, `start_deadline=None`, `only_outputs=None`, `batch_by_length=False`.
- `worker(rank, queue, end_time)` becomes `worker(rank, queue, end_time, cfg=None)`, and its first line is `cfg = dict(PASS_A_CFG, **(cfg or {}))`. Pass A still calls it with no cfg (`local_worker` is unchanged).
- Literal-to-cfg substitutions. Each one evaluates to the original value when cfg is None:
  - `random_state=42` -> `cfg["lora_seed"]`
  - trainer `seed=42` -> `cfg["lora_seed"]`
  - `-np.log(0.2)` -> `-np.log(cfg["min_prob"])`
  - `dir_outputs` -> `cfg["out_dir"]`
  - train augmentation `seed=1` -> `cfg["train_aug_seed"]`
  - eval augmentation `n=2, seed=2` -> `cfg["n_eval_aug"], cfg["eval_aug_seed"]`
  - scoring seed `hash(bk) % 1024**2` -> `(hash(bk) + cfg["score_seed_off"]) % 1024**2`. With offset 0 this is identical for every int.
- The task-start check becomes `time.time() > end_time or (cfg["start_deadline"] is not None and time.time() > cfg["start_deadline"])`. With `None` this is the old check.
- `only_outputs` (pass B only): after `split_multi_replies()`, keep only the targeted `taskid_testidx` outputs. A multi-test task therefore decodes only its targeted test indices. TTT uses only the train pairs, so it is unaffected.
- `batch_by_length` (pass B only): after the original fixed-offset batches are built (that code is untouched), they are replaced by `length_batches(...)`. The fixed offsets assume 2 views per geometry. `length_batches` groups each output's views by prompt token length, so every batch has equal-length prompts as batched DFS requires. It cuts them into chunks of at most 4, which is the baseline batch size, so peak memory is unchanged. It then interleaves the chunks round-robin. A side benefit: unlike the fixed offsets, a batch can never be ragged after `cut_to_len`.

### Cell 6 (`starter.py`): cheap-first queue, 600 s flush, bounded pass B
1. **Cheap-first queue (requirement 1).** The same task set is collected (alphabetical, debug-key filter unchanged). It is then ordered by `estimated_work`, ported from lux (`train_tokens*16 + test_tokens*8*len(test)`) with guards for empty lists. The sort is stable, so ties stay alphabetical. Any error falls back to alphabetical order.
2. **Flush interval (requirement 2).** `ctx.join(timeout=120)` becomes a 600 s wait. A flush still also runs every time a worker exits, plus the t0 and final flushes.
2b. **Pass-A hard stop (review fix).** The wait is `min(600, grace_end - now)` (at least 5 s), with `grace_end = end_time + PASSA_GRACE` (120 s). If pass-A workers are still alive after `grace_end`, they get SIGTERM, then SIGKILL after 15 s (`_stop_processes(..., tag="pass-A")`), and the final flush runs. The old `break` at `end_time + 30` without a stop is gone: after it, the interpreter's exit joined the non-daemon workers with no timeout, so an uncapped TTT running past end_time could eat the final cell's 600 s buffer. Cheap-first makes the task in flight at the deadline a heavy one, which made that much more likely. After `end_time` a worker cannot start a task or a decode batch, and DFS stops at `end_time`. A worker still alive 120 s later is therefore inside a TTT whose decode would stop at once, or (pathologically) still scoring its last batch, so the stop loses nothing in practice. When pass A ends normally nothing changes.
3. **Pass B (requirement 3).** After the final pass-A flush, `run_pass_b(...)` is called only if every pass-A process has exited. It is wrapped in try/except, so any failure leaves the pass-A `submission.json` in place.
   - **Gate:** skip unless at least 25 min remain before `end_time`.
   - **Targets** (`select_pass_b_targets`): outputs whose pass-A pool has fewer than 2 distinct grids, including outputs with no candidates at all, or whose `getter_kgmon` top-1 minus top-2 is below `PASSB_MARGIN = 3.0`. Unreadable dumps are skipped.
   - **Order:** cheap-first, by `estimated_work` of each task restricted to its targeted test indices. **Review fix:** a task whose targeted outputs are all "confident singles" (the only pass-A grid came from at least `PASSB_CONFIDENT_VOTES` = 12 of the 16 views) is queued after every other target, still cheap-first among themselves. Those are mostly the cheap, easy outputs, where attempt_1 is very likely right already, so they no longer take the front of the ~50 min budget. The target set is unchanged. The log line reports how many tasks were demoted.
   - **Config** (`PASSB_CFG`): LoRA seed 137 (also used as the trainer seed, as in lux), train-aug seed 17, eval-aug seed 29, scoring offset +7, `n_eval_aug=3` (24 views), `min_prob=0.1`, length batching. Dumps go to `/kaggle/inference_outputs_b`. TTT stays n=16, and the 1200 s cap and 540 s DFS window are unchanged.
   - **Workers:** `mp.spawn(local_worker_b, nprocs=4, join=False)`, one per L4, on a new shared Manager queue. `local_worker_b` is a twin of `local_worker`:
     - Its own markers (`/kaggle/workerB{rank}`), so the Unsloth import stays serialised. The wait is bounded at 600 s and the marker is written even if the import fails.
     - It catches worker exceptions and retries once while time remains, so one failing rank never stops the others.
     - The main process monitors the processes itself and deliberately never calls `ctx.join()`, because torch would then terminate every rank as soon as one rank failed.
     - **Review fix:** `mp.spawn` now runs inside the `try`. If it raises part-way, the `finally` stops every child started after the snapshot taken just before the spawn (`multiprocessing.active_children()`, so both Manager servers are excluded).
   - **Timing** (TTT is uncapped):
     - No target starts with less than **8 min** left (`start_deadline`).
     - Pass-B DFS and decode loops stop **7 min** before `end_time`.
     - At **6 min** before `end_time`, any pass-B process still alive gets SIGTERM, then SIGKILL after 15 s. So pass B is gone at least ~5.6 min before `end_time`, and the final cell starts with at least 5 min plus the 10-minute global buffer.
     - A dump half-written at the kill is skipped by the pooling loader.
     - **Review fix:** `_stop_processes` (used for both passes) first collects each worker's descendants with `psutil` (installed on Kaggle as an accelerate dependency; skipped silently if missing). After the workers are gone it kills those descendants too, so a helper such as an Inductor compile worker cannot keep the `!python starter.py` cell's pty open.

### Cell 8 (final selection): pooled attempt_2 (requirements 4 and 5)
- The original code runs first and writes the pass-A-only `submission.json` exactly as before, with two review fixes:
  - **Guarded pass-A loader.** `decoder.load_decoded_results("/kaggle/inference_outputs")` is replaced by the same loop (same `os.listdir` order, same `f"{key}.out{i}"` keys), with two differences: a missing store or an unreadable dump is skipped (and printed) instead of raising. A dump half-written when a pass-A worker is killed (by our hard stop, or by torch after a rank crash) previously made the whole cell raise, so the notebook threw an exception and the submission was lost. With every dump readable, the result is byte-identical.
  - **Rerun-mode guard.** The block (dataset load to write) sits in a `try`. In rerun mode, a failure leaves the starter's flushed, complete `submission.json` in place, skips pooling and does not raise. In commit mode it still raises, so a broken environment shows up. The write is now atomic (`.tmp` + `os.replace`), so a failed write cannot truncate the starter's file. The content is unchanged.
- Then, inside try/except:
  - Load `/kaggle/inference_outputs_b`. Unreadable files are skipped, and a sample is used only if it is a 2-D grid of at most 30x30 with finite `score_aug`.
  - For each output **that has pass-B samples**: pool the pass-A samples (`decoder.decoded_results`) with the pass-B samples under `score_kgmon`. `attempt_2` becomes the first pooled grid that differs from `attempt_1`. If there is none, `attempt_2` is left as it was.
  - `attempt_1` (pass-A kgmon #1) is never modified wherever pass A has a candidate.
  - **Review fix (reading of the spec):** where pass A has **no** candidate, `attempt_1` is only the `[[0]]` placeholder from `get_submission`, not a pass-A #1. There, pass-B kgmon #1 goes into `attempt_1` and #2 into `attempt_2` (if there is one), instead of wasting a slot on the placeholder. To restore the literal spec, delete the `if not decoder.decoded_results.get(bk): ... continue` block. The pooled-attempt_2 path then handles these outputs as before.
  - Outputs without pass-B samples are never touched.
  - The file is rewritten atomically (`submission.json.tmp` + `os.replace`) and only if something changed.
- On any exception: `submission.json` is atomically restored to the pass-A-only version. The rewrite is itself guarded, so the cell never raises from this block.
- Commit (non-rerun) mode also prints the pass-A-only score next to the existing benchmark and the reload score.
- `get_submission` still yields every task id and every test index with both attempts. Pooling only replaces attempt values inside existing entries.

## Verification (CPU only, no GPU touched; `py -3.12 tests/run_all.py`, all 8 pass)

Unsloth and PEFT are stubbed. The "model" is a deterministic fake 16-token LM that copies the test input and branches at the first token: several beams for outputs with an even number of cells, a single beam in pass A for odd ones. `torch.cuda` calls are stubbed out. All `/kaggle/` paths in the test copies are rewritten to a temp root.

- **t_worker:**
  - Pass A: the original worker and the v3 worker (cfg=None) produce **byte-identical dumps** (112 files). They also make identical model / LoRA / TrainingArguments / TTT-dataset calls and identical DFS batches.
  - Pass B: dumps only for the targeted outputs (24 views each), only in the separate store. All batches are 4 equal-length prompts, seeds 137 are applied, the TTT data differs from pass A, and min_prob 0.1 finds a second beam that pass A does not.
  - A start deadline in the past starts nothing.
- **t_targets:**
  - Target rules: no dumps, 1 distinct grid, small margin, multi-test with only one test index targeted, margin exactly 3.0 not targeted. Corrupt and non-list dumps are skipped.
  - `cheap_first` on the 120 real ARC-AGI-2 evaluation tasks gives a monotone order. On error it falls back to alphabetical.
- **t_orch** (stub solver, second-scale budgets):
  - The time gate skips pass B.
  - A hung worker (simulated uncapped TTT) is terminated at the hard stop. `run_pass_b` returned at 40.1 s against a 40.0 s kill time.
  - No task started after the start cutoff (last start 34.8 s against a 35 s cutoff).
  - A crashing rank was retried and kept working without affecting the other ranks. The order was cheap-first.
- **t_orch (review additions):**
  - A confident single-grid target among the cheapest tasks is never started, because it is queued last. A same-size tier-0 task does start. The pass-A store is left untouched.
  - A spawn that raises after starting 2 of 4 ranks (one of them hung) propagates the error, and both ranks are dead within about 2.5 s. Negative control: the pre-review `run_pass_b` leaves them alive (the test fails on it).
- **t_passa_stop (new):** the real `starter.py` main (4 stub workers, rerun mode, grace patched to 8 s). One pass-A task hangs past end_time (a simulated uncapped TTT) after half-writing a dump and starting a grandchild process.
  - main returns about 9 s after end_time (grace 8 s). The hung worker and its grandchild are dead, and pass B is skipped.
  - The flushed submission.json is complete.
  - The original cell 8 crashes on the half-written dump. The v3 cell 8 skips it and keeps every completed task's attempt_1.
  - A readable but malformed pass-A dump makes the selection raise. In rerun mode the v3 cell 8 then keeps the starter's file byte-for-byte and exits 0. In commit mode it raises.
- **t_cell8:**
  - (a) With no pass-B store, the output is byte-identical to our original cell 8.
  - (b) attempt_1 is never changed where pass A has a candidate, and attempt_2 changes exactly where expected: `[[0]]` -> pass-B grid; pooled better grid. With no pass-A candidate, attempt_1/attempt_2 = pass-B #1/#2. It stays unchanged when the only pooled grid equals attempt_1, and when the pooled #1 differs from attempt_1 but the best grid distinct from attempt_1 is still the old attempt_2.
  - (c) Corrupt or invalid pass-B dumps are ignored.
  - (d) An exception inside pooling restores the byte-identical pass-A file.
  - (e) The commit-mode branch runs.
  - (f) A half-written pass-A dump: the original cell 8 raises. v3 skips it, and the file is identical to (b).
- **t_e2e:** the real `starter.py` main (4 spawned workers, pass A, then pass B) followed by cell 8.
  - Pass A covered all outputs with 16 views, in cheap-first order.
  - Pass B ran only on the 4 single-candidate outputs (24 views each), into the separate store.
  - The final file keeps every attempt_1 of the original cell 8 and changes only those 4 attempt_2 values (`[[0]]` -> a real grid).
- **t_verify (independent check, no torch import, reads the shipped .ipynb):**
  - Every code cell (IPython `!`/`%` lines neutralised) and every `%%writefile` file compiles, in v3 and in ours. pyflakes reports no new messages.
  - `estimated_work` equals the lux function on all 1000 ARC-AGI-2 training and 120 evaluation tasks. `cheap_first` is monotone, keeps the task set, and breaks ties alphabetically.
  - `select_pass_b_targets`, `flush_submission` and cell 8 are compared against an independent reference implementation of score_kgmon selection and pooling, on synthetic bz2 dumps (`beam_score`, `score_aug`, `solution`) with 3 multi-test tasks. Covered: outputs without pass-B dumps are identical to ours; 1 pass-A grid plus pass B keeps attempt_1 and fills attempt_2; a missing, empty, file-instead-of-dir or corrupt-only pass-B store gives a byte-identical pass-A file; an exception in pooling restores the pass-A file; every task id and test index is present; every grid is a 2-D int list. The flush output equals ours' cell 8 and never reads the pass-B store.
  - The real `run_pass_b` runs on a fake clock in 3000 random scenarios: real constants, the real guard expressions taken from cell 5 / `local_worker_b`, uncapped TTT, and workers that ignore SIGTERM. No target started with less than 8.0 min left. The smallest reserve at return was 5.73 min.
  - The real `starter.py` `__main__` block runs on a fake clock. The queue is cheap-first. Flushes are at most 600 s apart. A hung pass-A worker is stopped at end_time + 125 s. A rank crash leads to pass B.
  - The diff against ours: cells 1, 2, 3, 4 and 7 and the notebook metadata are identical. Cell 5 changes only the 9 literal-to-cfg lines, and substituting `PASS_A_CFG` back reproduces ours. Cell 6 drops only the 2 loop lines. Cell 8 keeps every statement except the loader call and the plain write, which become the guarded loader and the atomic write. `v3_extracted.py` and `cells/` are in sync.
- **t_mutations (negative controls):** 10 broken copies of the notebook each make the intended t_verify check fail. The breaks: no 8-min cutoff, a late hard stop, attempt_2 allowed to equal attempt_1, attempt_1 overwritten, expensive-first order, a 1200 s flush, `>` instead of `>=` for the margin, a changed pass-A LoRA seed, the flush reading the pass-B store, and no pooling fallback.

## Judgment calls (not fixed by the spec)
- **`PASSB_MARGIN = 3.0`.** "Small margin" is in kgmon units (votes minus mean augmented NLL; 16 votes max in pass A). It is uncalibrated: no candidate dumps are available locally.
- **7 min soft end, 6 min hard stop.** These sit between the spec's 8 min start cutoff and its 5 min final-writing reserve.
- **Pass-B trainer seed = 137,** the same as the LoRA seed, following lux.
- **Length-grouped pass-B batches of at most 4,** rather than 6-view batches, to keep pass-A peak memory.
- **One retry per pass-B rank.**
- **`PASSA_GRACE = 120 s`.** Worst case after end_time: 120 s grace, plus a possible in-progress flush, plus 20 s to stop, plus the final flush, plus cell 8. That totals about 4-5 min of the 10-min buffer. A last scoring of more than 120 s (only for very large grids with many distinct beams) loses that batch's dumps.
- **`PASSB_CONFIDENT_VOTES = 12`**, and two tiers instead of the reviewer's three. Zero-candidate and small-margin targets are not promoted ahead of cheaper ones, because they are often the tasks that hit the 1200 s cap in pass A, and front-loading them would spend the short budget on a few tasks. Only confident singles are demoted.

## Review round: issues not changed as suggested
- **No pass-A queue drain at end_time - 15 min, and no pass-A start deadline.** Either would change pass A in deadline-bound runs. A heavy task started at end_time - 15 min can still finish its TTT and decode for several minutes. The hard stop alone bounds the overrun.
- **No deletion of unreadable pass-A dumps in starter.py.** Cell 8's loader is now guarded (as are the flush and the target selection), so deleting files is not needed. It would only add a destructive step.
- **`psutil` descendant sweep instead of `os.setpgrp()` + `os.killpg()`.** Putting workers into their own process group makes them a background group on the notebook's pty. They could then be stopped by SIGTTOU/SIGTTIN if the tty has TOSTOP set, or if anything touches the terminal settings. That is a new risk we cannot verify off Kaggle. The psutil sweep reaches the same descendants without changing process groups.

## Notes
- **The +7 scoring offset is nominal.** `hash(bk)` is randomised per process because PYTHONHASHSEED is unset on Kaggle. Pass-A scoring seeds therefore already vary from run to run, and pass B runs in new processes.
- **The commit run now exercises pass B.** In commit (non-rerun) mode, pass A runs on the 4 debug tasks and then pass B runs on their targets. The commit therefore takes longer than v2's ~26 min, an estimated 45-60 min of L4x4 time.

## Post-review change (2026-10-07, margin)
- Pass-B timing widened so a v3 run can never end later than v2's pass A would: `PASSB_MIN_REMAINING` 25 -> 45 min, `PASSB_START_CUTOFF` 8 -> 23 min, `PASSB_SOFT_END` 7 -> 22 min, `PASSB_HARD_STOP` 6 -> 21 min. With end_time = 12 h - 10 min, pass B is gone at least 31 min before the 12 h limit (forum: infra slowdowns of up to ~2 h have been reported). Pass A is unchanged.
- Tests updated to the new constants (t_verify 3a/4c, t_e2e end_time 60 min). All 8 groups pass (tests/run_all_margin.log).
