%%writefile starter.py
import os
import time
import json
import bz2
import pickle
import torch
import argparse
import traceback
import torch.multiprocessing as mp
from multiprocessing.connection import wait as mp_wait


def _test_path():
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
        return "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"
    return "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"


def flush_submission(test_path):
    """Write a COMPLETE submission.json from whatever dumps exist so far, so a
    timeout/crash ALWAYS leaves a scoreable file (root-cause fix for the ERROR:
    the baseline wrote submission.json only after all workers returned)."""
    sub = {}
    try:
        from arc_loader import ArcDataset
        from arc_decoder import ArcDecoder
        data = ArcDataset.from_file(test_path)
        dec = ArcDecoder(data.split_multi_replies(), n_guesses=2)
        store = "/kaggle/inference_outputs"
        if os.path.isdir(store):
            for key in os.listdir(store):
                fp = os.path.join(store, key)
                if not os.path.isfile(fp):
                    continue
                try:
                    with bz2.BZ2File(fp) as f:
                        outputs = pickle.load(f)
                except Exception:
                    continue  # skip half-written / unreadable dump
                base = key.split(".")[0]
                dec.decoded_results.setdefault(base, {})
                for i, sample in enumerate(outputs):
                    dec.decoded_results[base][f"{key}.out{i}"] = sample
        sub = data.get_submission(dec.run_selection_algo())
    except Exception as e:
        print("[flush] decode failed:", repr(e))
        sub = {}
    # completeness fill: every task/test must have attempt_1/attempt_2
    try:
        raw = json.load(open(test_path))
        if not isinstance(sub, dict):
            sub = {}
        for tid, task in raw.items():
            nt = len(task["test"])
            lst = sub.get(tid) or []
            while len(lst) < nt:
                inp = task["test"][len(lst)]["input"]
                lst.append({"attempt_1": inp, "attempt_2": [[0]]})
            for i in range(nt):
                inp = task["test"][i]["input"]
                if not isinstance(lst[i], dict):
                    lst[i] = {}
                for a in ("attempt_1", "attempt_2"):
                    if not lst[i].get(a):
                        lst[i][a] = inp
            sub[tid] = lst
        with open("submission.json", "w") as f:
            json.dump(sub, f)
        print(f"[flush] wrote submission.json ({len(sub)} tasks)", flush=True)
    except Exception as e:
        print("[flush] completeness/write failed:", repr(e), flush=True)


def local_worker(rank, queue, end_time):

    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)

    torch.set_default_device("cpu")

    # Fix Unsloth patching issue
    if rank > 0:
        while not os.path.exists(f"/kaggle/worker{rank-1}"):
            time.sleep(5)

    from arc_solver import worker

    with open(f"/kaggle/worker{rank}", "w") as f:
        f.write("Ok")

    print(f"[Rank {rank}] start!")

    worker(rank, queue, end_time)

    print(f"[Rank {rank}] done!")


# ---------------------------------------------------------------------------
# v3 additions: cheap-first pass-A queue + bounded leftover pass B.
# ---------------------------------------------------------------------------

def estimated_work(task):
    """Cost proxy ported from lux arc2-nvarc-v1 (guarded for empty lists): tokens of all train
    pairs (TTT + context) plus an estimate of the decoded output sizes."""
    def ntok(g):
        return len(g) * (len(g[0]) + 1) if len(g) else 0
    train_tokens = sum(ntok(p["input"]) + ntok(p["output"]) for p in task["train"])
    ratios = sorted(ntok(p["output"]) / max(1, ntok(p["input"])) for p in task["train"])
    ratio = ratios[len(ratios) // 2] if ratios else 1.0
    test_tokens = sum(ntok(t["input"]) * (1 + ratio) for t in task["test"])
    return train_tokens * 16 + test_tokens * 8 * len(task["test"])


def cheap_first(keys, data):
    """Same task set, cheapest first (stable sort, ties stay alphabetical). On any error the
    given (alphabetical) order is kept."""
    try:
        return sorted(keys, key=lambda k: estimated_work(data[k]))
    except Exception as e:
        print("[main] cheap-first ordering failed, keeping alphabetical order:", repr(e), flush=True)
        return list(keys)


PASSB_DIR = "/kaggle/inference_outputs_b"   # separate store: pass-A dumps are never touched
PASSB_MIN_REMAINING = 25 * 60   # run pass B only if this much time is left after pass A
PASSB_START_CUTOFF = 8 * 60     # never start a target with less than this left (TTT is uncapped)
PASSB_SOFT_END = 7 * 60         # DFS / decode loops of pass B stop this long before end_time
PASSB_HARD_STOP = 6 * 60        # pass-B workers still alive are terminated this long before end_time
PASSB_MARGIN = 3.0              # kgmon top-1 minus top-2 below this counts as a "small margin"
PASSB_CFG = dict(               # overrides of arc_solver.PASS_A_CFG
    lora_seed=137,
    train_aug_seed=17,
    eval_aug_seed=29,
    score_seed_off=7,
    n_eval_aug=3,               # 3 x 8 = 24 decoded views
    min_prob=0.1,               # max_score = -ln(0.1)
    batch_by_length=True,
)


def select_pass_b_targets(data, keys, store_a, margin=PASSB_MARGIN):
    """Outputs (taskid_testidx) whose pass-A pool has fewer than 2 distinct grids, or whose
    score_kgmon top-1 minus top-2 is below `margin`. Returns {task_id: [test_idx, ...]}."""
    from arc_decoder import getter_kgmon, hashable
    groups = {}
    if os.path.isdir(store_a):
        for fn in os.listdir(store_a):
            fp = os.path.join(store_a, fn)
            if not os.path.isfile(fp):
                continue
            try:
                with bz2.BZ2File(fp) as f:
                    outputs = pickle.load(f)
                pool = groups.setdefault(fn.split(".")[0], {})
                for sample in outputs:
                    pool.setdefault(hashable(sample["solution"]), []).append(sample)
            except Exception:
                continue  # half-written / unreadable dump
    targets = {}
    for tid in keys:
        for i in range(len(data[tid]["test"])):
            pool = groups.get(f"{tid}_{i}", {})
            if len(pool) >= 2:
                scores = sorted((getter_kgmon(v) for v in pool.values()), reverse=True)
                if scores[0] - scores[1] >= margin:
                    continue
            targets.setdefault(tid, []).append(i)
    return targets


def local_worker_b(rank, queue, end_time, cfg, marker):
    """Pass-B twin of local_worker: own marker files (the Unsloth import stays serialized, with a
    bounded wait), and an exception ends only this rank's pass B (one retry while time remains)."""

    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)

    torch.set_default_device("cpu")

    if rank > 0:
        waited = 0
        while not os.path.exists(f"{marker}{rank-1}") and waited < 600:
            time.sleep(5)
            waited += 5

    try:
        from arc_solver import worker
    finally:
        with open(f"{marker}{rank}", "w") as f:
            f.write("Ok")

    print(f"[Rank {rank}] pass-B start!", flush=True)

    for attempt in range(2):
        if attempt:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        if time.time() > cfg["start_deadline"]:
            break
        try:
            worker(rank, queue, end_time, cfg)
            break
        except Exception as e:
            print(f"[Rank {rank}] pass-B worker error (attempt {attempt + 1}): {e!r}", flush=True)
            traceback.print_exc()

    print(f"[Rank {rank}] pass-B done!", flush=True)


def _stop_processes(procs, grace=15):
    alive = [p for p in procs if p.is_alive()]
    for p in alive:
        print(f"[pass-B] terminating worker pid {p.pid}", flush=True)
        p.terminate()
    t_end = time.time() + grace
    for p in alive:
        p.join(timeout=max(0.1, t_end - time.time()))
    for p in alive:
        if p.is_alive():
            p.kill()
            p.join(timeout=5)


def run_pass_b(test_path, keys, end_time, store_a="/kaggle/inference_outputs", store_b=PASSB_DIR,
               marker="/kaggle/workerB", nprocs=4, min_remaining=PASSB_MIN_REMAINING,
               start_cutoff=PASSB_START_CUTOFF, soft_end=PASSB_SOFT_END, hard_stop=PASSB_HARD_STOP):
    """Bounded leftover pass B, called only after every pass-A worker has exited. Dumps go to
    store_b only; cell 8 pools them into attempt_2 (attempt_1 = pass-A #1, never changed)."""
    left = end_time - time.time()
    if left < min_remaining:
        print(f"[pass-B] skipped: {left / 60:.1f} min left (< {min_remaining / 60:.0f} min)", flush=True)
        return
    with open(test_path, "r") as f:
        data = json.load(f)
    targets = select_pass_b_targets(data, keys, store_a)

    def work(tid):
        try:
            task = data[tid]
            return estimated_work({"train": task["train"], "test": [task["test"][i] for i in targets[tid]]})
        except Exception:
            return float("inf")

    order = sorted(targets, key=work)  # cheap-first over the targeted outputs only
    n_out = sum(len(v) for v in targets.values())
    print(f"[pass-B] {n_out} target outputs in {len(order)} tasks, {left / 60:.1f} min left; first: {order[:10]}", flush=True)
    if not order:
        return
    cfg = dict(PASSB_CFG, out_dir=store_b, start_deadline=end_time - start_cutoff,
               only_outputs=sorted(f"{tid}_{i}" for tid in order for i in targets[tid]))
    for r in range(nprocs):
        try:
            os.remove(f"{marker}{r}")
        except OSError:
            pass
    queue = mp.Manager().Queue()
    for tid in order:
        queue.put(tid)
    for _ in range(nprocs):
        queue.put(None)
    t0 = time.time()
    ctx = mp.spawn(local_worker_b, args=(queue, end_time - soft_end, cfg, marker), nprocs=nprocs, join=False)
    kill_at = end_time - hard_stop
    try:
        # Never ctx.join(): it would terminate every rank as soon as one rank fails.
        while time.time() < kill_at:
            alive = [p.sentinel for p in ctx.processes if p.is_alive()]
            if not alive:
                break
            mp_wait(alive, timeout=max(1.0, min(60.0, kill_at - time.time())))
    finally:
        _stop_processes(ctx.processes)
    n_files = len(os.listdir(store_b)) if os.path.isdir(store_b) else 0
    print(f"[pass-B] finished in {(time.time() - t0) / 60:.1f} min, {n_files} dumps in {store_b}, "
          f"{(end_time - time.time()) / 60:.1f} min left", flush=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--end-time", type=float, default=0.0)
    args = parser.parse_args()

    rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")

    test_path = _test_path()

    with open(test_path, "r") as f:
        data = json.load(f)

    queue = mp.Manager().Queue()

    keys = []
    for key in sorted(data.keys()):
        if not rerun_mode:
            if key not in ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]:
                continue
        keys.append(key)
    keys = cheap_first(keys, data)  # v3: cheapest tasks first (was alphabetical)
    for key in keys:
        queue.put(key)
    for _ in range(4):
        queue.put(None)

    # NON-BLOCKING spawn + periodic incremental submission flush. Guarantees a
    # complete submission.json on disk no matter when the run stops.
    ctx = mp.spawn(local_worker, args=(queue, args.end_time), nprocs=4, join=False)
    flush_submission(test_path)  # t0: an all-default file always exists
    while True:
        try:
            done = ctx.join(timeout=600)  # v3: flush every 600 s (was 120 s)
        except Exception as e:
            print("[main] a worker exited abnormally:", repr(e), flush=True)
            done = False
            if all(not p.is_alive() for p in ctx.processes):
                done = True
        flush_submission(test_path)
        if done or time.time() > args.end_time + 30:
            break
    flush_submission(test_path)  # final

    # v3: bounded leftover pass B, only once every pass-A worker has exited. The pass-A
    # submission.json written above stays the fallback whatever happens here.
    try:
        if all(not p.is_alive() for p in ctx.processes):
            run_pass_b(test_path, keys, args.end_time)
        else:
            print("[pass-B] skipped: pass-A workers still running", flush=True)
    except Exception as e:
        print("[pass-B] failed, keeping the pass-A submission:", repr(e), flush=True)
        traceback.print_exc()
