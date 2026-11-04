"""run_pass_b orchestration test with a stub solver (cwd = harness run dir, CPU only).
Checks: time gate, cheap-first targets, start cutoff, a hung worker terminated at the hard stop,
a crashing rank retried without killing the other ranks, separate store, a confident single-grid
target queued after all others, and a spawn that fails part-way leaves no live rank."""
import bz2
import json
import os
import pickle
import sys
import time

import numpy as np

RUN = os.getcwd()
sys.path.insert(0, RUN)

if __name__ == "__main__":
    import starter

    ROOT = RUN.replace("\\", "/")
    store_a = ROOT + "/kaggle/inference_outputs"
    store_b = ROOT + "/kaggle/inference_outputs_b"
    os.makedirs(ROOT + "/kaggle", exist_ok=True)

    g = lambda n: [[1] * n for _ in range(n)]
    tasks = {"h0000001": {"train": [{"input": g(1), "output": g(1)}], "test": [{"input": g(1)}]},
             "b0000001": {"train": [{"input": g(2), "output": g(2)}], "test": [{"input": g(2)}]}}
    for i in range(150):
        n = 3 + i % 20
        tasks[f"c{i:07d}"] = {"train": [{"input": g(n), "output": g(n)}] * 2, "test": [{"input": g(n)}]}
    test_path = ROOT + "/tasks.json"
    json.dump(tasks, open(test_path, "w"))

    # c0000000 (3x3, among the cheapest) has one pass-A grid from 12 views: a confident single -> last
    os.makedirs(store_a)
    for v in range(12):
        with bz2.BZ2File(f"{store_a}/c0000000_0.v{v}", "w") as f:
            pickle.dump([{"beam_score": 0.1, "score_aug": [0.2] * 8, "solution": np.array(g(3))}], f)
    store_a_files = sorted(os.listdir(store_a))

    captured = []
    real_spawn = starter.mp.spawn

    def spy_spawn(*a, **k):
        ctx = real_spawn(*a, **k)
        captured.append(ctx)
        return ctx

    starter.mp.spawn = spy_spawn
    res = {}

    # 1. time gate: not enough time left -> nothing spawned
    starter.run_pass_b(test_path, sorted(tasks), time.time() + 20, store_a=store_a, store_b=store_b,
                       marker=ROOT + "/kaggle/workerB", min_remaining=60)
    assert not captured and not os.path.exists(store_b)
    res["gate_skips"] = True

    # 2. full run with second-scale budgets
    t0 = time.time()
    end_time = t0 + 70
    kw = dict(min_remaining=40, start_cutoff=35, soft_end=33, hard_stop=30)
    starter.run_pass_b(test_path, sorted(tasks), end_time, store_a=store_a, store_b=store_b,
                       marker=ROOT + "/kaggle/workerB", **kw)
    t_ret = time.time()
    kill_at = end_time - kw["hard_stop"]
    start_deadline = end_time - kw["start_cutoff"]
    assert len(captured) == 1
    assert all(not p.is_alive() for p in captured[0].processes), "pass-B worker survived the hard stop"
    assert kill_at - 1 <= t_ret <= kill_at + 25, (t_ret - t0, kill_at - t0)
    log = sorted(os.listdir(store_b + "_log"))
    starts = [(l.split("_")[1], int(l.split("_")[2]), float(l.split("_")[3])) for l in log if l.startswith("start_")]
    dones = [(l.split("_")[1], int(l.split("_")[2]), float(l.split("_")[3])) for l in log if l.startswith("done_")]
    assert all(t <= start_deadline + 0.5 for _, _, t in starts), "a target started after the start cutoff"
    assert starts and min(starts, key=lambda s: s[2])[0] in ("h0000001", "b0000001"), "not cheap-first"
    boom = [s for s in starts if s[0] == "b0000001"][0]
    assert any(r == boom[1] and t > boom[2] for _, r, t in dones), "crashed rank was not retried"
    assert not any(s[0] == "h0000001" for s in dones)
    n_done = len(dones)
    assert n_done >= 3 and n_done < 150, n_done  # some processed, the start cutoff stopped the rest
    files_b = os.listdir(store_b)
    assert len(files_b) == n_done and sorted(os.listdir(store_a)) == store_a_files
    assert not any(s[0] == "c0000000" for s in starts), "confident single-grid target was not queued last"
    assert any(s[0] == "c0000020" for s in starts)  # same size, tier 0
    res.update(returned_after_s=round(t_ret - t0, 1), kill_at_s=round(kill_at - t0, 1),
               start_deadline_s=round(start_deadline - t0, 1), started=len(starts), done=n_done,
               last_start_s=round(max(t for _, _, t in starts) - t0, 1))

    # 3. spawn fails after starting 2 of the 4 ranks: the started ranks (one hangs) are stopped
    partial = []

    def partial_spawn(fn, args=(), nprocs=1, join=True, **k):
        partial.append(real_spawn(fn, args=args, nprocs=2, join=False))
        raise RuntimeError("simulated spawn failure after 2 ranks")

    starter.mp.spawn = partial_spawn
    t1 = time.time()
    try:
        starter.run_pass_b(test_path, sorted(tasks), t1 + 70, store_a=store_a, store_b=store_b + "2",
                           marker=ROOT + "/kaggle/workerB", **kw)
        raise AssertionError("spawn failure was swallowed")
    except RuntimeError as e:
        assert "simulated spawn failure" in str(e), e
    assert len(partial) == 1 and len(partial[0].processes) == 2
    assert all(not p.is_alive() for p in partial[0].processes), "a partially spawned rank survived"
    res["partial_spawn_stopped_after_s"] = round(time.time() - t1, 1)
    print("RESULT", json.dumps(res))
