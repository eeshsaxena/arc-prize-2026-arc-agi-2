%%writefile starter.py
import os
import time
import json
import bz2
import pickle
import torch
import argparse
import torch.multiprocessing as mp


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


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--end-time", type=float, default=0.0)
    args = parser.parse_args()

    rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")

    test_path = _test_path()

    with open(test_path, "r") as f:
        data = json.load(f)

    queue = mp.Manager().Queue()

    for key in sorted(data.keys()):
        if not rerun_mode:
            if key not in ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]:
                continue
        queue.put(key)
    for _ in range(4):
        queue.put(None)

    # NON-BLOCKING spawn + periodic incremental submission flush. Guarantees a
    # complete submission.json on disk no matter when the run stops.
    ctx = mp.spawn(local_worker, args=(queue, args.end_time), nprocs=4, join=False)
    flush_submission(test_path)  # t0: an all-default file always exists
    while True:
        try:
            done = ctx.join(timeout=120)
        except Exception as e:
            print("[main] a worker exited abnormally:", repr(e), flush=True)
            done = False
            if all(not p.is_alive() for p in ctx.processes):
                done = True
        flush_submission(test_path)
        if done or time.time() > args.end_time + 30:
            break
    flush_submission(test_path)  # final
