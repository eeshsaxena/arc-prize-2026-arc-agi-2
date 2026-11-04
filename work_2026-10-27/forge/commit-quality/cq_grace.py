#!/usr/bin/env python3
"""commit-quality lens: GRACE EXTENSION at the think cap.

Natural-right traces are almost always right when force-committed <= 8K tokens before their close (cq_replay: 12/13)
and almost never 8-16K before (1/9): the answer crystallises in the last ~8K. A forced commit at the cap catches
traces that are mid-crystallisation only by luck. Rule under test: at the cap c, look at the last W thinking tokens;
if the trace is in 'answer mode' (writing rows of the expected output width / final-answer phrasing), let it run
up to +EXT more tokens (it ends naturally or is force-committed at c+EXT); otherwise commit at c as today.

We cannot run past 61,440 offline, so the rule is evaluated at VIRTUAL caps c < 61,440 on the saved traces
(base model G2c + MEAS-1 holdout; EXP-T reported separately as an out-of-sample check): for a trace still thinking
at c, the outcome of extending is known exactly (natural finish within c+EXT -> its natural answer; otherwise
the commit at c+EXT, taken from the replay at that cap when it exists, else the commit at the next saved cap,
conservatively counted as wrong if none). The baseline is the forced commit at c (replay rows).
Run: python cq_grace.py  (needs the 'tokenizers' package; writes cq_grace_output.txt)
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
    "EXPT": (ROOT + "work_2026-10-27/exp_t_kaggle/out/expt/g2c_traces_T.jsonl", None),
}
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


PHRASE = re.compile(r"final (answer|output|grid)|produce (the )?(final )?output|write (the |out the )?(final )?output|"
                    r"output grid(:| is| should be| will be)|(now|let's|let us) (construct|compute|produce|write|fill|build) "
                    r"(the )?(full |final |test )?output|construct (the )?output", re.I)


def window_signals(text, W_exp, prow):
    rows = 0
    distinct = set()
    for ln in text.split("\n"):
        pr = parse_row_line(ln)
        if pr is None:
            continue
        row = tuple(pr[2])
        if len(row) < 2 or row in prow:
            continue
        if W_exp is not None and len(row) != W_exp:
            continue
        rows += 1
        distinct.add(row)
    return rows, len(distinct), len(PHRASE.findall(text))


traces = []
for s, (tp, rp) in SETS.items():
    rep = collections.defaultdict(dict)
    if rp:
        for l in open(rp):
            r = json.loads(l)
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
        offs = [o[1] for o in enc.offsets]   # char end of each token
        te = text.find("</think>")
        close_tok = r["stage1_tokens"] if r["mode"] == "natural" else None
        if r["mode"] == "natural" and te >= 0:
            # token index of </think>
            close_tok = next((i for i, e in enumerate(offs) if e > te), len(offs))
        rp_ = dict(rep[k])
        rp_[61440] = bool(r["correct"]) if r["mode"] != "natural" else None
        traces.append(dict(set=s, key=k, mode=r["mode"], correct=bool(r["correct"]), stage1=r["stage1_tokens"], offs=offs,
                           text=text, close=close_tok, exp=exp, prow=prow, rep=rp_, votes=VOTES.get(k, 0)))


def sig_at(t, c, Wtok):
    offs = t["offs"]
    if c > len(offs):
        return None
    a = offs[max(0, c - Wtok) - 1] if c - Wtok > 0 else 0
    b = offs[c - 1]
    return window_signals(t["text"][a:b], t["exp"][1] if t["exp"] else None, t["prow"])


VCAPS = [24576, 32768, 40960, 45056, 49152]
EXT = 8192
P(f"== virtual caps {VCAPS}, extension +{EXT}; unit = (trace, cap) where the trace is still thinking at the cap")
P("   outcome classes: NAT_OK = closes naturally within +EXT with the right answer; NAT_BAD = closes within +EXT, wrong; "
  "RUN = still thinking at cap+EXT")
for Wtok in (2048, 4096):
    rows_all = []
    for t in traces:
        for c in VCAPS:
            if t["close"] is not None and t["close"] <= c:
                continue  # finished before this cap
            if t["mode"] != "natural" and t["stage1"] < c:
                continue
            if c >= len(t["offs"]):
                continue
            s = sig_at(t, c, Wtok)
            if s is None:
                continue
            if t["close"] is not None and t["close"] <= c + EXT:
                cls = "NAT_OK" if t["correct"] else "NAT_BAD"
            else:
                cls = "RUN"
            base = t["rep"].get(c)  # forced commit at c (replay), None if not replayed at this cap
            rows_all.append(dict(set=t["set"], key=t["key"], c=c, cls=cls, rows=s[0], drows=s[1], phr=s[2], base=base))
    P(f"\n-- window W={Wtok} tokens; units {len(rows_all)}; classes {dict(collections.Counter(r['cls'] for r in rows_all))}")
    for name, f in [("rows>=3", lambda r: r["rows"] >= 3), ("rows>=6", lambda r: r["rows"] >= 6),
                    ("distinct rows>=3", lambda r: r["drows"] >= 3), ("phrase>=1", lambda r: r["phr"] >= 1),
                    ("phrase>=2", lambda r: r["phr"] >= 2), ("rows>=3 & phrase>=1", lambda r: r["rows"] >= 3 and r["phr"] >= 1),
                    ("rows>=3 | phrase>=2", lambda r: r["rows"] >= 3 or r["phr"] >= 2)]:
        for sub in (("G2c", "HOLD"), ("EXPT",)):
            R = [r for r in rows_all if r["set"] in sub]
            fl = [r for r in R if f(r)]
            c = collections.Counter(r["cls"] for r in fl)
            tot = collections.Counter(r["cls"] for r in R)
            P(f"   {name:22s} {'+'.join(sub):8s}: flagged {len(fl):3d}/{len(R)}  NAT_OK {c['NAT_OK']}/{tot['NAT_OK']}  "
              f"NAT_BAD {c['NAT_BAD']}/{tot['NAT_BAD']}  RUN {c['RUN']}/{tot['RUN']}  precision(NAT_OK|flag) "
              f"{(c['NAT_OK'] / len(fl)) if fl else 0:.2f}  base-commit-right among flagged {sum(1 for r in fl if r['base'])}")
    if Wtok == 4096:
        KEEP = rows_all

# ---------------------------------------------------------------- policy value at virtual caps (base model only)
P("\n== policy value at each virtual cap (G2c+HOLD), W=4096: extend flagged traces by +8K, else commit at c")
for name, f in [("rows>=3", lambda r: r["rows"] >= 3), ("phrase>=1", lambda r: r["phr"] >= 1),
                ("rows>=3 | phrase>=2", lambda r: r["rows"] >= 3 or r["phr"] >= 2), ("extend ALL", lambda r: True)]:
    tot_gain, tot_cost, tot_fl, tot_lost = 0, 0, 0, 0
    detail = []
    for c in VCAPS:
        R = [r for r in KEEP if r["set"] in ("G2c", "HOLD") and r["c"] == c]
        tr = {(t["set"], t["key"]): t for t in traces}
        g = cost = fl = lost = 0
        for r in R:
            if not f(r):
                continue
            fl += 1
            t = tr[(r["set"], r["key"])]
            # outcome when extended: natural finish within +EXT, else commit at the first saved cap >= c+EXT
            if r["cls"] in ("NAT_OK", "NAT_BAD"):
                ext_ok = r["cls"] == "NAT_OK"
                cost += t["close"] - c
            else:
                later = [cc for cc in sorted(t["rep"]) if cc >= c + EXT and t["rep"][cc] is not None]
                ext_ok = bool(t["rep"][later[0]]) if later else False
                cost += EXT
            base = bool(r["base"]) if r["base"] is not None else False
            g += int(ext_ok) - int(base)
            lost += int(base and not ext_ok)
        detail.append(f"c={c // 1024}K: flagged {fl} net {g:+d} (lost {lost}) cost {cost / 1e3:.0f}K")
        tot_gain += g
        tot_cost += cost
        tot_fl += fl
        tot_lost += lost
    rate = tot_gain / (tot_cost / 1e6) if tot_cost else 0
    P(f"   {name:20s}: flagged {tot_fl}, net solves {tot_gain:+d} (lost {tot_lost}), extra tokens {tot_cost / 1e6:.2f}M -> {rate:.1f} solves/1M "
      f"(vs ~5.9/1M average Qwen yield)  | " + "; ".join(detail))

# ---------------------------------------------------------------- what is flagged at the REAL cap 61,440 (forced traces)
P("\n== at the real cap 61,440 (W=4096): forced traces flagged (cannot see their future; count only)")
for name, f in [("rows>=3", lambda s: s[0] >= 3), ("phrase>=1", lambda s: s[2] >= 1), ("rows>=3 | phrase>=2", lambda s: s[0] >= 3 or s[2] >= 2)]:
    for sub in (("G2c", "HOLD"), ("EXPT",)):
        F = [t for t in traces if t["set"] in sub and t["mode"] != "natural"]
        fl = [t for t in F if f(sig_at(t, min(61440, len(t["offs"])), 4096))]
        P(f"   {name:20s} {'+'.join(sub):8s}: {len(fl)}/{len(F)} forced traces flagged; their forced commit right {sum(t['correct'] for t in fl)}; "
          f"unflagged commit right {sum(t['correct'] for t in F if t not in fl)}")
with open(os.path.join(HERE, "cq_grace_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")

# ---------------------------------------------------------------- conservative variant + late caps only + per-trace dedup
P("\n== CONSERVATIVE (still-running traces keep the commit-at-c outcome; cost = EXT), late virtual caps 40K-49K only, W=4096")
tr = {(t["set"], t["key"]): t for t in traces}
for name, f in [("rows>=3", lambda r: r["rows"] >= 3), ("rows>=6", lambda r: r["rows"] >= 6), ("phrase>=1", lambda r: r["phr"] >= 1),
                ("rows>=3 | phrase>=2", lambda r: r["rows"] >= 3 or r["phr"] >= 2), ("extend ALL", lambda r: True)]:
    for sub in (("G2c", "HOLD"), ("EXPT",)):
        g = cost = fl = lost = natok = 0
        keys = set()
        for r in KEEP:
            if r["set"] not in sub or r["c"] < 40960 or not f(r):
                continue
            t = tr[(r["set"], r["key"])]
            fl += 1
            keys.add(r["key"])
            base = bool(r["base"]) if r["base"] is not None else False
            if r["cls"] == "RUN":
                ext_ok, c_ = base, EXT
            else:
                ext_ok, c_ = r["cls"] == "NAT_OK", t["close"] - r["c"]
            natok += r["cls"] == "NAT_OK"
            g += int(ext_ok) - int(base)
            lost += int(base and not ext_ok)
            cost += c_
        P(f"   {name:20s} {'+'.join(sub):8s}: flagged units {fl} ({len(keys)} traces), NAT_OK {natok}, net {g:+d} (lost {lost}), "
          f"extra {cost / 1e3:.0f}K tokens -> {g / (cost / 1e6) if cost else 0:.1f} solves/1M"
          + ("  [EXPT has no replays: base commit unknown -> counted wrong]" if sub == ("EXPT",) else ""))
with open(os.path.join(HERE, "cq_grace_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")

# ---------------------------------------------------------------- forced traces: signal trajectory vs commit outcomes
P("\n== forced traces (61K cap): rows-of-expected-width in the last 4K tokens at 41K/45K/49K/53K/57K/61K, with the saved commit outcomes")
for t in traces:
    if t["mode"] == "natural" or t["set"] == "EXPT":
        continue
    traj = []
    for c in (40960, 45056, 49152, 53248, 57344, 61440):
        s = sig_at(t, min(c, len(t["offs"])), 4096)
        traj.append(s[0])
    if t["correct"] or any(t["rep"].get(c) for c in t["rep"]) or traj[-1] >= 3:
        P(f"   {t['set']:4s} {t['key']:12s} v{t['votes']} rows@41..61K {traj}  commits {{" + ", ".join(f'{c // 1024}K:{int(bool(v))}' for c, v in sorted(t['rep'].items()) if v is not None) + "}" + f" final_ok={int(t['correct'])}")
with open(os.path.join(HERE, "cq_grace_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")

# ---------------------------------------------------------------- flag variants: exclude 'grid-churning' traces
P("\n== flag variants, CONSERVATIVE accounting, late virtual caps 40K-49K (prev = rows in the 4K window before the last 4K)")
for r in KEEP:
    t = tr[(r["set"], r["key"])]
    r["prev"] = sig_at(t, r["c"] - 4096, 4096)[0] if r["c"] - 4096 > 0 else 0
VAR = [("rows>=3", lambda r: r["rows"] >= 3), ("rows>=3 & prev<3 (entering answer mode)", lambda r: r["rows"] >= 3 and r["prev"] < 3),
       ("3<=rows<=40", lambda r: 3 <= r["rows"] <= 40), ("rows>=3 & prev<=rows", lambda r: r["rows"] >= 3 and r["prev"] <= r["rows"])]
for name, f in VAR:
    for sub in (("G2c", "HOLD"), ("EXPT",)):
        g = cost = fl = natok = natbad = 0
        for r in KEEP:
            if r["set"] not in sub or r["c"] < 40960 or not f(r):
                continue
            t = tr[(r["set"], r["key"])]
            fl += 1
            base = bool(r["base"]) if r["base"] is not None else False
            if r["cls"] == "RUN":
                ext_ok, c_ = base, EXT
            else:
                ext_ok, c_ = r["cls"] == "NAT_OK", t["close"] - r["c"]
            natok += r["cls"] == "NAT_OK"
            natbad += r["cls"] == "NAT_BAD"
            g += int(ext_ok) - int(base)
            cost += c_
        P(f"   {name:40s} {'+'.join(sub):8s}: flagged {fl:3d}  NAT_OK {natok}  NAT_BAD {natbad}  net {g:+d}  extra {cost / 1e3:.0f}K -> "
          f"{g / (cost / 1e6) if cost else 0:.1f} solves/1M")
# at the real cap
P("   at the real 61,440 cap, forced traces flagged by each variant (G2c+HOLD): " + ", ".join(
    f"{name.split(' (')[0]}: {sum(1 for t in traces if t['set'] != 'EXPT' and t['mode'] != 'natural' and f(dict(rows=sig_at(t, min(61440, len(t['offs'])), 4096)[0], prev=sig_at(t, min(61440, len(t['offs'])) - 4096, 4096)[0])))}"
    for name, f in VAR))
with open(os.path.join(HERE, "cq_grace_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")
