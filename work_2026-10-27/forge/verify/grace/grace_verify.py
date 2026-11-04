#!/usr/bin/env python3
"""Skeptic check of the 'grace-extension-at-cap' lever (forge/commit-quality/cq_grace.py).

Reuses cq_grace's unit construction (W=4096, rows>=3 of expected width, not prompt rows) but
 (1) separates units whose baseline commit at the virtual cap c is KNOWN (a replay exists at c) from units where
     cq_grace silently counts the baseline as WRONG (no replay at c: G2c has no 45,056 replay, HOLD has no 40,960/49,152);
 (2) recomputes conservative and full accounting on known-baseline units only, and per distinct trace;
 (3) measures the natural-close hazard per +8K window by cap (to extrapolate to the real 61,440 -> 69,632 window);
 (4) the closest real analog of grace at a late cap: G2c traces flagged at 55,296 (replay exists) vs their commit at
     61,440 (+6K later), and flagged at 49,152 vs 55,296 / 61,440.
Run: python grace_verify.py  (writes grace_verify_output.txt next to it)
"""
import collections, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
sys.path.insert(0, ROOT + "work_2026-10-23/research2/trace_mining")
from grid_extract import parse_row_line  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

tok = Tokenizer.from_file(ROOT + "work_2026-10-23/qwen38_tokenizer/tokenizer.json")
CH = json.load(open(ROOT + "work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json"))
VOTES = {r["key"]: r.get("top_votes", 0) for r in json.load(open(ROOT + "work_2026-10-07/qwen38/route_feats_eval2.json"))}
SETS = {
    "G2c": (ROOT + "work_2026-10-27/gold_rental/kit/g2c_traces.jsonl", ROOT + "work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl"),
    "HOLD": (ROOT + "work_2026-10-27/meas1/holdout_traces.jsonl", ROOT + "work_2026-10-27/meas1/holdout_replay.jsonl"),
}
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s)


T = lambda g: tuple(map(tuple, g))
shape = lambda g: (len(g), len(g[0]))


def expected_shape(task, ti):  # identical to cq_grace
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


def nrows(text, W_exp, prow):
    n = 0
    for ln in text.split("\n"):
        pr = parse_row_line(ln)
        if pr is None:
            continue
        row = tuple(pr[2])
        if len(row) < 2 or row in prow:
            continue
        if W_exp is not None and len(row) != W_exp:
            continue
        n += 1
    return n


traces = []
for s, (tp, rp) in SETS.items():
    rep = collections.defaultdict(dict)
    for l in open(rp):
        r = json.loads(l)
        if r.get("kind") == "natural":
            continue  # finished before this cap: not a commit observation
        rep[r["key"]][r["cap"]] = bool(r["correct"])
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
            close = r["stage1_tokens"]
            if te >= 0:
                close = next((i for i, e in enumerate(offs) if e > te), len(offs))
        rp_ = dict(rep[k])
        if r["mode"] != "natural":
            rp_[61440] = bool(r["correct"])
        traces.append(dict(set=s, key=k, mode=r["mode"], correct=bool(r["correct"]), stage1=r["stage1_tokens"], offs=offs,
                           text=text, close=close, exp=exp, prow=prow, rep=rp_, votes=VOTES.get(k, 0),
                           prompt=r["prompt_tokens"]))


def rows_at(t, c, W=4096):
    offs = t["offs"]
    c = min(c, len(offs))
    a = offs[c - W - 1] if c - W > 0 else 0
    return nrows(t["text"][a:offs[c - 1]], t["exp"][1] if t["exp"] else None, t["prow"])


def thinking_at(t, c):
    if t["close"] is not None and t["close"] <= c:
        return False
    if t["mode"] != "natural" and t["stage1"] < c:
        return False
    return c < len(t["offs"])


EXT = 8192
P("== replay caps actually present per set (forced-commit observations only)")
for s in SETS:
    P(f"   {s}: {sorted(collections.Counter(c for t in traces if t['set'] == s for c in t['rep']).items())}")

# ---------------------------------------------------------------- (1)+(2) conservative accounting, known vs unknown baseline
P("\n== (1) CONSERVATIVE accounting at virtual caps 40,960/45,056/49,152, flag rows>=3 in last 4,096 tokens")
units = []
for t in traces:
    for c in (40960, 45056, 49152):
        if not thinking_at(t, c):
            continue
        r = rows_at(t, c)
        if r < 3:
            continue
        cls = "RUN"
        if t["close"] is not None and t["close"] <= c + EXT:
            cls = "NAT_OK" if t["correct"] else "NAT_BAD"
        units.append(dict(set=t["set"], key=t["key"], c=c, cls=cls, base=t["rep"].get(c), t=t))
P(f"   flagged units {len(units)} (cq_grace reports 59)")
for known in (True, False):
    U = [u for u in units if (u["base"] is not None) == known]
    g = sum((1 if u["cls"] == "NAT_OK" else 0) - int(bool(u["base"])) for u in U if u["cls"] != "RUN")
    c = collections.Counter(u["cls"] for u in U)
    P(f"   baseline {'KNOWN  ' if known else 'MISSING'}: units {len(U):2d}  {dict(c)}  net {g:+d}"
      + ("" if known else "   <- cq_grace counts the missing baseline as wrong, so every NAT_OK here is a free +1"))
P("   NAT_OK / NAT_BAD units in detail (set key cap, baseline commit at c, natural close token):")
for u in units:
    if u["cls"] != "RUN":
        P(f"      {u['set']:4s} {u['key']:12s} c={u['c']:5d} {u['cls']:7s} base={u['base']} close={u['t']['close']}")
nat_ok_traces = {(u['set'], u['key']) for u in units if u['cls'] == 'NAT_OK'}
P(f"   distinct traces behind the NAT_OK units: {len(nat_ok_traces)}")
gain_known = {}
for u in units:
    if u["cls"] == "NAT_OK" and u["base"] is not None:
        gain_known[(u['set'], u['key'])] = gain_known.get((u['set'], u['key']), 0) + (1 - int(u['base']))
P(f"   per-trace net on KNOWN-baseline NAT_OK units: {gain_known}")

# ---------------------------------------------------------------- full accounting, known baseline AND known later commit only
P("\n== (2) FULL accounting (RUN units: commit at first saved cap >= c+8K), only units where BOTH commits are observed")
for lo in (24576, 40960):
    g = n = lost = 0
    for t in traces:
        for c in (24576, 32768, 40960, 45056, 49152):
            if c < lo or not thinking_at(t, c) or rows_at(t, c) < 3:
                continue
            base = t["rep"].get(c)
            if base is None:
                continue
            if t["close"] is not None and t["close"] <= c + EXT:
                ext = t["correct"]
            else:
                later = [cc for cc in sorted(t["rep"]) if cc >= c + EXT]
                if not later:
                    continue
                ext = t["rep"][later[0]]
            n += 1
            g += int(ext) - int(base)
            lost += int(base and not ext)
    P(f"   caps >= {lo}: paired units {n}, net {g:+d}, lost {lost}")

# ---------------------------------------------------------------- (3) hazard of a natural close within +8K, by cap
P("\n== (3) natural-close hazard: of traces still thinking at c, share closing within +8K (right / wrong)")
for c in (24576, 32768, 40960, 45056, 49152, 53248):
    alive = [t for t in traces if thinking_at(t, c)]
    ok = sum(1 for t in alive if t["close"] is not None and t["close"] <= c + EXT and t["correct"])
    bad = sum(1 for t in alive if t["close"] is not None and t["close"] <= c + EXT and not t["correct"])
    fl = [t for t in alive if rows_at(t, c) >= 3]
    okf = sum(1 for t in fl if t["close"] is not None and t["close"] <= c + EXT and t["correct"])
    P(f"   c={c:5d}: alive {len(alive):3d}, close-right {ok:2d} ({ok / len(alive):.3f}), close-wrong {bad:2d} | "
      f"flagged {len(fl):2d}, flagged close-right {okf}")
# window 53,248 -> 61,440 (both sets end at 61,440)
alive = [t for t in traces if thinking_at(t, 53248)]
fl = [t for t in alive if rows_at(t, 53248) >= 3]
P(f"   last observable window 53,248->61,440: flagged {len(fl)}, of which closed right "
  f"{sum(1 for t in fl if t['close'] is not None and t['correct'])}: "
  + ", ".join(f"{t['key']}(close {t['close']})" for t in fl if t['close'] is not None))

# ---------------------------------------------------------------- (4) late real analog: G2c replays at 49,152 / 55,296 / 61,440
P("\n== (4) closest real analog: forced G2c traces flagged at a late cap; commit at that cap vs commit 6K / 12K later")
for c, later in ((49152, (55296, 61440)), (55296, (61440,))):
    rows = []
    for t in traces:
        if t["set"] != "G2c" or not thinking_at(t, c) or t["rep"].get(c) is None:
            continue
        f = rows_at(t, c) >= 3
        outs = []
        for cc in later:
            if t["close"] is not None and t["close"] <= cc:
                outs.append(("nat", t["correct"]))
            else:
                outs.append(("cmt", t["rep"].get(cc)))
        rows.append((f, t["key"], t["rep"][c], outs))
    for flag in (True, False):
        R = [r for r in rows if r[0] == flag]
        base = sum(int(r[2]) for r in R)
        lat = [sum(int(bool(r[3][i][1])) for r in R) for i in range(len(later))]
        P(f"   cap {c} {'FLAGGED  ' if flag else 'unflagged'}: n={len(R):2d}  commit right at {c}: {base}  "
          + "  ".join(f"at {cc}: {lat[i]}" for i, cc in enumerate(later)))
        for r in R:
            if r[2] or any(o[1] for o in r[3]):
                P(f"      {r[1]:12s} base={int(r[2])} later={[(o[0], int(bool(o[1]))) for o in r[3]]}")

# ---------------------------------------------------------------- HOLD analog: flagged at 45,056 vs final at 61,440 (+16K)
P("\n== (4b) HOLD: flagged at 45,056 (replay exists) vs outcome at 61,440 (+16K: natural close or 61K commit)")
for flag in (True, False):
    R = [t for t in traces if t["set"] == "HOLD" and thinking_at(t, 45056) and t["rep"].get(45056) is not None
         and (rows_at(t, 45056) >= 3) == flag]
    P(f"   {'FLAGGED  ' if flag else 'unflagged'} n={len(R)}: right at 45,056 {sum(int(t['rep'][45056]) for t in R)}, "
      f"right at 61,440 or natural {sum(int(t['correct']) for t in R)} (natural-right {sum(1 for t in R if t['close'] is not None and t['correct'])})")

# ---------------------------------------------------------------- at the real cap: who is flagged, prompt room
P("\n== (5) at the real cap 61,440: forced base-model traces flagged rows>=3")
F = [t for t in traces if t["mode"] != "natural"]
fl = [t for t in F if rows_at(t, 61440) >= 3]
P(f"   flagged {len(fl)}/{len(F)}, commit right {sum(t['correct'] for t in fl)}; unflagged right {sum(t['correct'] for t in F if t not in fl)}")
churn = [t for t in fl if all(rows_at(t, c) >= 3 for c in (45056, 49152, 53248, 57344))]
P(f"   flagged traces that were ALSO flagged at 45/49/53/57K without closing (grid-churners): {len(churn)} "
  f"({', '.join(t['key'] for t in churn)})")
room = [min(8192, 81920 - t['prompt'] - 61440 - 3584 - 64) for t in fl]
P(f"   grace room within max-model-len 81,920 at answer-cap 3,584 for the flagged: {sorted(room)}")
with open(os.path.join(HERE, "grace_verify_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")
