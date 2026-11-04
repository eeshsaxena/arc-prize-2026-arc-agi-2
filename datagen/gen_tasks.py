#!/usr/bin/env python3
"""Parallel ARC task generator (drives russcore/arc-generator-bundle directly).

Each of the 450 generators owns a Racket rule; run_batch opens one Racket
bridge per generator and derives n verifiable tasks from it. We fan generators
out across worker processes (one bridge per worker at a time, so Racket startup
is amortised over --n-per-gen tasks) and stream results to sharded JSONL.

Output: <out>/raw/<generator_hash>.jsonl  (one task per line), resumable — a
generator whose shard already has >= n-per-gen lines is skipped. Each record:
    {task_id, generator_hash, difficulty, instance_hash, train:[{input,output}],
     test:[{input,output}]}
Outputs are DERIVED by executing the rule, so every task is self-verifying.

Env (source env.sh first): RACKET_PATH, LD_LIBRARY_PATH, PLTCOLLECTS,
PLTUSERHOME, PYTHONPATH=<bundle>. Be a good neighbour on the shared box:
run this niced, and keep --workers well under spare cores.

Usage:
  source env.sh
  $PY gen_tasks.py --out out --n-per-gen 200 --workers 6 \
      --instance-difficulty hard
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed


def _manifest_path() -> str:
    return os.environ.get("ARC_DATAGEN_MANIFEST") or os.path.join(
        os.environ.get("ARC_DATAGEN_BUNDLE", "."), "manifest.json")


def _instance_hash(train, test) -> str:
    payload = json.dumps({"train": train, "test": test}, sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _shard_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


def gen_one(args) -> tuple[str, int, float, str]:
    """Worker: generate n tasks for one generator, write its shard. Returns
    (generator_hash, n_written, seconds, error-or-empty)."""
    gen_hash, task_id, difficulty, n, n_train, n_test, seed_start, \
        inst_diff, out_dir = args
    shard = os.path.join(out_dir, "raw", f"{gen_hash}.jsonl")
    if _shard_lines(shard) >= n:
        return (gen_hash, 0, 0.0, "")            # already done — resume skip
    # Import inside the worker so each process loads the bundle once.
    from puzzle_generators.runner import run_batch
    t0 = time.time()
    axes = {}
    if inst_diff:
        axes["difficulty"] = inst_diff           # per-instance surface knob
    try:
        tasks = run_batch(task_id, n, n_train=n_train, n_test=n_test,
                          seed_start=seed_start, **axes)
    except Exception as e:                        # a generator may reject/raise
        return (gen_hash, 0, time.time() - t0, f"{type(e).__name__}: {e}")
    tmp = shard + ".tmp"
    seen, written = set(), 0
    with open(tmp, "w") as f:
        for t in tasks:
            train, test = t.get("train"), t.get("test")
            if not train or not test:
                continue
            ih = _instance_hash(train, test)
            if ih in seen:                        # in-shard dedup
                continue
            seen.add(ih)
            f.write(json.dumps({
                "task_id": task_id, "generator_hash": gen_hash,
                "difficulty": difficulty, "instance_hash": ih,
                "seed": t.get("seed"), "train": train, "test": test,
            }, separators=(",", ":")) + "\n")
            written += 1
    os.replace(tmp, shard)
    return (gen_hash, written, time.time() - t0, "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--n-per-gen", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-train", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--difficulty", default="all",
                    help="generator-tier filter: all|easy|medium|hard")
    ap.add_argument("--instance-difficulty", default="hard",
                    help="per-instance surface knob passed to the generator "
                         "(easy|medium|hard); '' to let it self-schedule")
    ap.add_argument("--limit", type=int, default=0, help="cap #generators (0=all)")
    args = ap.parse_args()

    manifest = json.load(open(_manifest_path()))
    os.makedirs(os.path.join(args.out, "raw"), exist_ok=True)

    jobs = []
    for gen_hash, entry in manifest.items():
        tier = str(entry.get("difficulty") or "")
        if args.difficulty != "all" and tier != args.difficulty:
            continue
        tid = entry.get("task_id")
        if not tid:
            continue
        jobs.append((gen_hash, tid, tier, args.n_per_gen, args.n_train,
                     args.n_test, args.seed_start, args.instance_difficulty,
                     args.out))
    if args.limit:
        jobs = jobs[:args.limit]

    print(f"[gen] {len(jobs)} generators | n_per_gen={args.n_per_gen} | "
          f"workers={args.workers} | target ~{len(jobs)*args.n_per_gen} tasks",
          flush=True)
    t0 = time.time()
    total, done, failed = 0, 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(gen_one, j): j[0] for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            gh, n, dt, err = fut.result()
            total += n
            done += 1
            if err:
                failed += 1
                print(f"[gen] ! {gh} {err}", flush=True)
            if i % 10 == 0 or i == len(jobs):
                rate = total / max(time.time() - t0, 1e-9)
                print(f"[gen] {done}/{len(jobs)} gens | {total} tasks | "
                      f"{rate:.1f} tasks/s | {failed} failed", flush=True)
    print(f"[gen] DONE {total} tasks from {done-failed}/{len(jobs)} generators "
          f"in {(time.time()-t0)/60:.1f} min ({failed} failed)", flush=True)


if __name__ == "__main__":
    main()
