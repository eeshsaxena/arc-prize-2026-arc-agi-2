#!/usr/bin/env python3
"""skeptic-grace: audit of the grace-extension evidence (cq_grace.py).
Checks (1) how much of the conservative +5 comes from units whose base commit at the virtual cap was NOT replayed
(counted wrong by cq_grace), (2) an exact evaluation on the cap pairs where BOTH the commit at c and the commit at c+8K
were replayed (G2c 24->32K, 32->40K, 40->48K), (3) the natural-close hazard by cap depth (does it fall toward 61K?),
(4) the real-cap risk: what the flagged forced traces already hold, (5) persistence of right commits.
Run: python -I sg_audit.py  (writes sg_audit_output.txt)"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
sys.path.insert(0, ROOT + "work_2026-10-23/research2/trace_mining")
from grid_extract import parse_row_line  # noqa
from tokenizers import Tokenizer  # noqa
tok = Tokenizer.from_file(ROOT + "work_2026-10-23/qwen38_tokenizer/tokenizer.json")
CH = json.load(open(ROOT + "work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json"))
SETS = {"G2c": (ROOT + "work_2026-10-27/gold_rental/kit/g2c_traces.jsonl", ROOT + "work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl"),
        "HOLD": (ROOT + "work_2026-10-27/meas1/holdout_traces.jsonl", ROOT + "work_2026-10-27/meas1/holdout_replay.jsonl")}
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s)


T = lambda g: tuple(map(tuple, g))
shape = lambda g: (len(g), len(g[0]))


def expected_shape(task, ti):
    tr = task["train"]
    tin = task["test"][ti]["input"]
    if all(shape(p["input"]) == shape(p["output"]) for p in tr):
        return shape(tin)
    outs = {shape(p["output"]) for p in tr}
    if len(outs) == 1:
        return outs.pop()
    rh = {(shape(p["output"])[0] / shape(p["input"])[0]) for p in tr}
    rw = {(shape(p["output"])[1] / shape(p["input"])[1]) for p in tr}
    if len(rh) == 1 and len(rw) == 1:
        h, w = shape(tin)[0] * rh.pop(), shape(tin)[1] * rw.pop()
        if h == int(h) and w == int(w) and 0 < h <= 30 and 0 < w <= 30:
            return (int(h), int(w))
    return None


def rows_in(text, W, prow):
    n = 0
    for ln in text.split("\n"):
        pr = parse_row_line(ln)
        if pr is None:
            continue
        row = tuple(pr[2])
        if len(row) < 2 or row in prow:
            continue
        if W is not None and len(row) != W:
            continue
        n += 1
    return n


tr = []
for s, (tp, rp) in SETS.items():
    rep = collections.defaultdict(dict)
    for l in open(rp):
        r = json.loads(l)
        rep[r["key"]][r["cap"]] = (r["kind"], bool(r["correct"]))
    for l in open(tp, encoding="utf-8"):
        r = json.loads(l)
        k = r["key"]
        tid, ti = k.rsplit("_", 1)
        task = CH[tid]
        exp = expected_shape(task, int(ti))
        prow = {row for p in task["train"] for g in (p["input"], p["output"]) for row in T(g)}
        prow |= {row for p in task["test"] for row in T(p["input"])}
        text = r["stage1_text"]
        enc = tok.encode(text, add_special_tokens=False)
        offs = [o[1] for o in enc.offsets]
        te = text.find("</think>")
        close = None
        if r["mode"] == "natural":
            close = next((i for i, e in enumerate(offs) if e > te), len(offs)) if te >= 0 else r["stage1_tokens"]
        rp_ = {c: v[1] for c, v in rep[k].items() if v[0] == "replay"}
        if r["mode"] != "natural":
            rp_[61440] = bool(r["correct"])
        tr.append(dict(set=s, key=k, mode=r["mode"], ok=bool(r["correct"]), stage1=r["stage1_tokens"], offs=offs, text=text,
                       close=close, W=exp[1] if exp else None, prow=prow, rep=rp_, prompt=r["prompt_tokens"]))


def flag(t, c, Wtok=4096, thr=3):
    offs = t["offs"]
    c = min(c, len(offs))
    a = offs[c - Wtok - 1] if c - Wtok > 0 else 0
    return rows_in(t["text"][a:offs[c - 1]], t["W"], t["prow"]) >= thr


EXT = 8192
# (1) decomposition of the conservative late-cap units
P("== (1) cq_grace CONSERVATIVE late caps 40-49K, rows>=3: units by class and base-commit status at c")
agg = collections.Counter()
lst = []
for t in tr:
    for c in (40960, 45056, 49152):
        if t["close"] is not None and t["close"] <= c:
            continue
        if t["mode"] != "natural" and t["stage1"] < c:
            continue
        if c >= len(t["offs"]) or not flag(t, c):
            continue
        nat = t["close"] is not None and t["close"] <= c + EXT
        base = t["rep"].get(c)
        cls = ("NAT_OK" if t["ok"] else "NAT_BAD") if nat else "RUN"
        agg[(cls, "base=None" if base is None else f"base={int(base)}")] += 1
        if cls == "NAT_OK":
            lst.append(f"{t['set']} {t['key']} c={c} close={t['close']} gap={t['close'] - c} base={base}")
for k in sorted(agg):
    P(f"   {k}: {agg[k]}")
for x in lst:
    P("   ", x)
P("\n== (1b) all replayed commits taken <=8K before a natural close (any cap), by natural outcome")
c2 = collections.Counter()
for t in tr:
    if t["mode"] != "natural":
        continue
    for c, ok in t["rep"].items():
        g = t["close"] - c
        if 0 < g <= EXT:
            c2[(t["ok"], ok)] += 1
P(f"   natural-right: commit right {c2[(True, True)]}/{c2[(True, True)] + c2[(True, False)]};  natural-wrong: commit right "
  f"{c2[(False, True)]}/{c2[(False, True)] + c2[(False, False)]}")
# (2) exact evaluation where both the base commit at c and the commit at c+8K exist
P("\n== (2) EXACT: cap pairs with replayed commits at both c and c+8K (G2c 24->32K, 32->40K, 40->48K); extend by +8K")
for name, fl in (("rows>=3", lambda t, c: flag(t, c)), ("extend ALL", lambda t, c: True), ("unflagged", lambda t, c: not flag(t, c))):
    tot = collections.Counter()
    per = []
    for c in (24576, 32768, 40960):
        g = lost = n = 0
        for t in tr:
            if t["set"] != "G2c":
                continue
            if t["close"] is not None and t["close"] <= c:
                continue
            if c not in t["rep"] or not fl(t, c):
                continue
            n += 1
            base = t["rep"][c]
            if t["close"] is not None and t["close"] <= c + EXT:
                ext = t["ok"]
            else:
                ext = t["rep"].get(c + EXT)
                if ext is None:
                    ext = base
            g += int(ext) - int(base)
            lost += int(base and not ext)
            tot["n"] += 1
            tot["gain"] += int(ext and not base)
            tot["lost"] += int(base and not ext)
            tot["base"] += int(base)
            tot["ext"] += int(ext)
        per.append(f"c={c // 1024}K n={n} net {g:+d} lost {lost}")
    P(f"   {name:10s}: units {tot['n']}, base right {tot['base']}, extended right {tot['ext']}, gained {tot['gain']}, "
      f"lost {tot['lost']}, net {tot['ext'] - tot['base']:+d} | " + "; ".join(per))
# (3) natural-close hazard by depth
P("\n== (3) natural-close hazard: P(close in (c, c+8K] | still thinking at c), base traces, flagged vs unflagged (W=4096, rows>=3)")
for c in (24576, 32768, 40960, 45056, 49152, 53248):
    for lab, f in (("flag", True), ("noflag", False)):
        R = [t for t in tr if (t["close"] is None or t["close"] > c) and c < len(t["offs"]) and flag(t, c) == f]
        hi = min(c + EXT, 61440)
        hz = sum(1 for t in R if t["close"] is not None and t["close"] <= hi)
        right = sum(1 for t in R if t["close"] is not None and t["close"] <= hi and t["ok"])
        P(f"   c={c // 1024:2d}K {lab:6s}: thinking {len(R):3d}, close within +{(hi - c) // 1024}K {hz} ({hz / max(1, len(R)):.2f}), "
          f"natural-right {right} ({right / max(1, len(R)):.2f})")
# (4) the real cap
P("\n== (4) real cap 61,440: forced base traces, flagged rows>=3 (W=4096)")
F = [t for t in tr if t["mode"] != "natural"]
fl = [t for t in F if flag(t, 61440)]
P(f"   forced {len(F)}, flagged {len(fl)}, flagged forced-commit right {sum(t['ok'] for t in fl)}, unflagged right "
  f"{sum(t['ok'] for t in F if t not in fl)}")
for ac in (6144, 3584):
    room = [max(0, 81920 - (t['prompt'] + 52) - ac - 20 - 128 - 61440) for t in fl]
    P(f"   answer-cap {ac}: flagged with full +8K room {sum(r >= 8192 for r in room)}/{len(fl)}, mean grace room "
      f"{sum(min(r, 8192) for r in room) / len(fl):.0f} tokens, zero room {sum(r == 0 for r in room)}")
for t in fl:
    P(f"   {t['set']} {t['key']} prompt {t['prompt']} commit_ok={int(t['ok'])} commits {dict(sorted((c // 1024, int(v)) for c, v in t['rep'].items()))}")
# (5) persistence
P("\n== (5) persistence: commits that were RIGHT at a replayed cap -> commit at the next replayed cap (trace still thinking)")
pc = collections.Counter()
for t in tr:
    caps = sorted(t["rep"])
    for a, b in zip(caps, caps[1:]):
        if t["rep"][a]:
            pc[t["rep"][b]] += 1
P(f"   next-cap commit right {pc[True]}/{pc[True] + pc[False]}")
with open(os.path.join(HERE, "sg_audit_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")
