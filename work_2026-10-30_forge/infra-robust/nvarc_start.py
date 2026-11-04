"""NVARC-phase start-up timeline of the real Kaggle commit runs (v4-v7, 10-23): what sits on NVARC's critical path
before all 4 GPUs train. Times are the Kaggle log's own clock (s since the kernel started).
Usage: python -X utf8 nvarc_start.py"""
import json, os, re
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RUNS = [(v, f"work_2026-10-23/v4b_{v}_commit/arc-agi2-hybrid-v4b.log") for v in ("v4", "v5", "v6", "v7")]


def lines(p):
    for r in json.load(open(p, encoding="utf-8")):
        for l in r["data"].replace("\r", "\n").split("\n"):
            if l.strip():
                yield r["time"], l


print(f"{'run':4} {'cell1':>6} {'cell7':>6} {'main imp':>8} {'r0 start':>8} {'r0 load':>7} {'r1':>6} {'r2':>6} {'r3':>6} "
      f"{'imp/rank':>8} {'r3 train':>8} {'1st r0 dump':>11} {'switch':>7} {'srv up':>6} {'copy':>28}")
for v, rel in RUNS:
    L = list(lines(os.path.join(ROOT, rel)))
    f = lambda pat: next((t for t, l in L if re.search(pat, l)), None)  # noqa: E731
    c1 = f(r"venv install started")
    c7 = f(r"Writing starter.py")
    g0 = f(r"Generating submission for 0 outputs")
    starts = [f(rf"\[Rank {k}\] start!") for k in range(4)]
    loads = [float(m.group(1)) * 60 + float(m.group(2)) for t, l in L for m in [re.search(r"Loading checkpoint shards: 100%.*?\[(\d\d):(\d\d)<", l)] if m]
    r0load = max(loads) if loads else None
    train3 = f(r"\[Rank 3\] allocated .* for training")
    d0 = f(r"Generating submission for [1-9]")
    sw = f(r"\[qwen \+0\.0m\]")
    up = f(r"server up")
    cp = next((l for t, l in L if "[storage] copy" in l), "")
    m = re.search(r"(\d+) s after cell 1\): ([\d.]+) of ([\d.]+) GiB.*?(\d+) s, (\d+) MB/s", cp)
    cps = f"start +{m.group(1)} s, {m.group(4)} s @{m.group(5)} MB/s" if m else "no copy (v4/v5)"
    imp = [b - a for a, b in zip(starts, starts[1:]) if a and b]
    fm = lambda x: "    ?" if x is None else f"{x:6.0f}"  # noqa: E731
    print(f"{v:4} {fm(c1)} {fm(c7)} {fm(g0 - c7 if g0 and c7 else None):>8} {fm(starts[0]):>8} {fm(r0load):>7} {fm(starts[1])} {fm(starts[2])} {fm(starts[3])} "
          f"{(sum(imp) / len(imp) if imp else 0):8.0f} {fm(train3):>8} {fm(d0):>11} {fm(sw):>7} {fm(up - sw if up and sw else None):>6} {cps:>28}")
print("\nmain imp = cell 7 start -> starter's first flush (main process imports torch etc. from the unsloth utility script on gcsfuse);"
      "\nimp/rank = mean gap between successive '[Rank k] start!' (serialized: rank k waits for rank k-1's arc_solver/unsloth import);"
      "\nr0 load = rank 0's cold read of the 4B NVARC model (Kaggle Model on NFS; ranks 1-3 hit the page cache in 1-3 s).")
