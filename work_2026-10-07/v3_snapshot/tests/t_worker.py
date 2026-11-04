"""Worker tests (run with cwd = a harness run dir; CPU only, fake model).
1. pass A: original vs v3 worker (cfg=None) -> identical dumps, identical TTT/LoRA/train-arg
   calls and identical DFS batches (byte-for-byte).
2. pass B: v3 worker with PASSB_CFG + only_outputs -> 24 views per targeted output only, separate
   store, batches of <= 4 equal-length prompts, seeds 137 used, min_prob 0.1 finds extra beams.
3. start_deadline in the past -> no task started.
"""
import bz2
import hashlib
import json
import os
import pickle
import queue
import shutil
import sys
import time

RUN = os.getcwd()
sys.path.insert(0, RUN)
os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"

import unsloth  # stub
import arc_solver_orig
import arc_solver
import starter

ROOT = RUN.replace("\\", "/")
OUT_A = ROOT + "/kaggle/inference_outputs"
OUT_B = ROOT + "/kaggle/inference_outputs_b"
with open(ROOT + "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json") as f:
    TASKS = json.load(f)
KEYS = sorted(TASKS)


def spy_batches(mod):
    rec = []
    real = mod.inference_turbo_dfs

    def spy(model, prefix_tokens, *a, **k):
        rec.append((len(prefix_tokens), sorted({len(t) for t in prefix_tokens}),
                    hashlib.sha1(json.dumps(prefix_tokens).encode()).hexdigest()))
        return real(model, prefix_tokens, *a, **k)

    mod.inference_turbo_dfs = spy
    return rec, real


def run_worker(mod, dest, keys, cfg=None):
    shutil.rmtree(OUT_A, ignore_errors=True)
    unsloth.LOG.clear()
    rec, real = spy_batches(mod)
    q = queue.Queue()
    for k in keys:
        q.put(k)
    q.put(None)
    if cfg is None:
        mod.worker(0, q, time.time() + 3600)
    else:
        mod.worker(0, q, time.time() + 3600, cfg)
    mod.inference_turbo_dfs = real
    if dest and os.path.isdir(OUT_A):
        shutil.move(OUT_A, dest)
    return list(unsloth.LOG), rec


def read(d):
    return {fn: open(os.path.join(d, fn), "rb").read() for fn in sorted(os.listdir(d))}


res = {}

# 1. pass-A equivalence -------------------------------------------------------------------
log_o, rec_o = run_worker(arc_solver_orig, ROOT + "/outA_orig", KEYS)
log_n, rec_n = run_worker(arc_solver, ROOT + "/outA_new", KEYS)
fo, fn_ = read(ROOT + "/outA_orig"), read(ROOT + "/outA_new")
assert len(fo) > 0 and fo == fn_, "pass-A dumps differ"
assert log_o == log_n, "pass-A stub calls differ"
assert rec_o == rec_n, "pass-A DFS batches differ"
assert all(n == 4 for n, _, _ in rec_n)
n_out = sum(len(TASKS[k]["test"]) for k in KEYS)
assert len(fo) == 16 * n_out, (len(fo), n_out)
res["passA_identical_files"] = len(fo)
res["passA_dfs_batches"] = len(rec_n)
res["passA_peft"] = [x for x in log_n if x[0] == "peft"][0][1]

# 2. pass-B worker -----------------------------------------------------------------------
targets = ["a0000002_0", "a0000003_0", "a0000005_1"]
cfg = dict(starter.PASSB_CFG, out_dir=OUT_B, start_deadline=time.time() + 3600, only_outputs=targets)
shutil.rmtree(OUT_B, ignore_errors=True)
log_b, rec_b = run_worker(arc_solver, None, sorted({t.split("_")[0] for t in targets}), cfg)
assert not os.path.exists(OUT_A), "pass B wrote into the pass-A store"
files_b = sorted(os.listdir(OUT_B))
assert {f.split(".")[0] for f in files_b} == set(targets), {f.split(".")[0] for f in files_b}
for t in targets:
    assert sum(f.startswith(t + ".") for f in files_b) == 24, t
assert all(n <= 4 and len(lens) == 1 for n, lens, _ in rec_b), rec_b
assert sum(n for n, _, _ in rec_b) == 24 * len(targets)
peft_b = [x for x in log_b if x[0] == "peft"][0][1]
args_b = [x for x in log_b if x[0] == "train_args"][0][1]
assert "('random_state', 137)" in peft_b and "('seed', 137)" in args_b
beams = []
for fn in files_b:
    with bz2.BZ2File(os.path.join(OUT_B, fn)) as f:
        beams.append(len(pickle.load(f)))
assert min(beams) >= 2, beams  # odd-cell outputs: pass A finds 1 beam, pass B (p>=0.1) finds 2
# pass-A dumps of the same outputs have exactly 1 beam per view (single candidate)
for fn, raw in fo.items():
    if fn.split(".")[0] in targets:
        assert len(pickle.loads(bz2.decompress(raw))) == 1
ttt_a = {x for x in log_n if x[0] == "ttt_data"}
ttt_b = {x for x in log_b if x[0] == "ttt_data"}
assert not (ttt_a & ttt_b), "pass-B TTT data identical to pass A (train-aug seed not applied)"
res["passB_files"] = len(files_b)
res["passB_batches"] = [n for n, _, _ in rec_b]
res["passB_beams_per_view"] = sorted(set(beams))

# 3. start deadline ------------------------------------------------------------------------
cfg2 = dict(cfg, out_dir=ROOT + "/outB_none", start_deadline=time.time() - 1)
q = queue.Queue()
q.put(KEYS[0])
q.put(None)
arc_solver.worker(0, q, time.time() + 3600, cfg2)
assert q.qsize() == 2 and os.listdir(ROOT + "/outB_none") == []
res["start_deadline_respected"] = True

print("RESULT", json.dumps(res))
