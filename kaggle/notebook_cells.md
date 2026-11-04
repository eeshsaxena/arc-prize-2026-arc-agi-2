# Kaggle submission notebook — copy-paste cells

Assembles the validated pieces into an offline 4xL4 submission. The Qwen 4-GPU
queue is NVARC's proven driver (do not re-implement); our contribution is the
`gapfill` ensemble packaging (`tools/make_submission.py`) swapped in for their
arc_decoder selection at the end.

**Kaggle datasets to attach** (Add data):
- `sorokin/qwen3_4b_grids15_sft139` (Transformers/bfloat16) -> Qwen model
- `cpmpml/arc-prize-trm-031` -> TRM checkpoint `step_220708`
- a **utility dataset with THIS repo** (`arc/`, `tools/`, `reference/kernels/qwen/extracted/`, `TRM/`) so the modules import offline
- the competition test data (attached automatically for code comps)
- a pip wheels dataset (transformers/peft/bitsandbytes/numba) for offline install

---
### Cell 1 - offline setup
```python
import sys, os, subprocess
# offline installs from a wheels dataset (adjust path)
subprocess.run("pip install --no-index --find-links=/kaggle/input/arc-wheels "
               "transformers peft bitsandbytes numba adam-atan2-pytorch coolname "
               "hydra-core omegaconf einops".split(), check=False)
REPO = "/kaggle/input/arc-repo"          # the utility dataset with this repo
sys.path.insert(0, REPO)                  # for `import arc...`, `import tools...`
sys.path.insert(0, f"{REPO}/reference/kernels/qwen/extracted")  # qwen_arm, arc_loader
WORK = "/kaggle/working"
TEST = "/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"  # confirm exact path
```

### Cell 2 - QWEN ARM (NVARC 4-GPU queue) -> per-subkey dumps
Paste the arm cells from `reference/kernels/qwen/arc2-qwen3-unsloth-flash-lora-batch4-queue.ipynb`
verbatim (the 4xL4 queue that distributes puzzles across GPUs). Config that
reproduces ~33.89% (forum 733930):
```
LoRA r=256 + rslora incl embed_tokens/lm_head ; DFS p>=0.2 ; 1200s/puzzle
max_seq_length >= 4096 (96 GB allows it) ; bf16
```
It writes per-subkey bz2 dumps to e.g. `/kaggle/working/qwen_out/`.
NOTE: keep the reference `max_score=-log(0.2)`; our local `-log(3e-4)` relaxation
was a 16 GB coverage work-around, unneeded with long context on 96 GB.

### Cell 3 - TRM ARM (optional, our ensemble edge) -> votes.json
```python
os.chdir(f"{REPO}/TRM")
subprocess.run([sys.executable, "run_eval_arc.py",
  "arch=trm", f"data_paths=[{REPO}/TRM/arc2test-aug-128]",  # build with build_arc_dataset on the TEST set
  "arch.L_layers=2","arch.H_cycles=4","arch.L_cycles=4","arch.halt_max_steps=10",
  "freeze_weights=False","+load_checkpoint=/kaggle/input/arc-prize-trm-031/step_220708",
  f"+checkpoint_path={WORK}/trm_eval","ema=True","lr_warmup_steps=200","lr=0.0001",
  "global_batch_size=128","eval_interval=4000","epochs=4000"], check=False)
# -> {WORK}/trm_eval/evaluator_ARC_step_<N>/votes.json   (4x L4 gbs=128 ~= reference ~4h)
```
On 4xL4 this is the reference run; drop this cell for Qwen-only.

### Cell 4 - OUR ENSEMBLE PACKAGING -> submission.json
```python
import glob
os.chdir(REPO)
votes = glob.glob(f"{WORK}/trm_eval/evaluator_ARC_step_*/votes.json")
cmd = [sys.executable, "-m", "tools.make_submission",
       "--challenges", TEST, "--qwen", f"{WORK}/qwen_out",
       "--trm-mode", "gapfill", "--out", f"{WORK}/submission.json"]
if votes: cmd += ["--trm-votes", sorted(votes)[-1]]   # gapfill: TRM fills Qwen-blank tests
subprocess.run(cmd, check=True)
# make_submission guarantees a complete submission: every test gets attempt_1/attempt_2,
# blanks get a safe default. gapfill was our best local mode (Qwen + TRM on blanks).
```

---
### Time budget
~12 h wall. The Qwen queue self-gates 1200 s/puzzle; watch total time and stop
early if needed (a partial run still scores what finished). Runtime tracker:
arc3.huikang.dev/leaderboard/?comp=arc2.

### Expected
Qwen arm ~30-33% (public repro 33.89); + gapfill TRM = our edge (fills coverage
gaps). Local eval2 numbers (17.4% Qwen / 18.6% gapfill) are 16 GB lower bounds.

### Verified locally
`tools/make_submission.py` produces a complete, deterministic submission
(120 tasks / 172 tests / 0 missing on eval2). This cell is the exact packaging.
```python
# local dry-run that was verified:
# python -m tools.make_submission --challenges eval2_challenges.json \
#   --qwen scratch-qwen/out --trm-votes .../votes.json --trm-mode gapfill --out sub.json
# -> 32/172 = 18.6% (eval2), reproducible
```

---
## CRITICAL ROBUSTNESS FIX (why submission #1 ERRORED, 2026-09-12)

Submission #1 (56164204, single-L4 minimal repro) -> **ERROR / no score** after
~17h queue. Root cause: the reference flow writes `submission.json` ONLY at the
very end (all puzzles -> final decode). Any 12h timeout OR crash BEFORE that
final step => no submission.json => ERROR => 0. (It had a global 12h-10min gate,
but the gate didn't produce a partial submission.)

FIX for every future submission — write submission.json INCREMENTALLY so a
timeout/crash always leaves a scoreable partial:

### After EACH puzzle (or every few), regenerate a COMPLETE submission from
### the dumps produced so far. make_submission fills all not-yet-done tests with
### defaults, so submission.json is ALWAYS valid and complete on disk.
```python
import subprocess, sys, time
# ... inside/after the Qwen arm loop, called periodically ...
def flush_submission():
    subprocess.run([sys.executable, "-m", "tools.make_submission",
        "--challenges", TEST, "--qwen", f"{WORK}/qwen_out",
        "--trm-mode", "gapfill", "--out", f"{WORK}/submission.json"], check=False)
# call flush_submission() after every puzzle's dumps are written, AND once at the
# end. Cheap (CPU, <1s). Guarantees submission.json exists no matter when the
# run stops. Also enforce: if time.time() > global_end_time: flush_submission(); break
```

### Also for speed (avoid the timeout in the first place):
- Use the 4-GPU queue (machine_shape must be the 4xL4 option, NOT single L4;
  submission #1 used single NvidiaL4 -> ~4x too slow on the full hidden set).
- Keep per-puzzle 1200s cap AND the global 12h-10min gate that calls
  flush_submission() then stops.

NET: incremental flush = can't score 0 from a timeout/crash; 4xL4 = actually
finishes more puzzles. Both needed for the resubmit.
