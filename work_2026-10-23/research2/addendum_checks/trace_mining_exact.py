#!/usr/bin/env python3
"""Trace mining on the 48 G2c Qwen3.8-27B reasoning traces (eval2, NVARC-failed outputs, 60K cap).

(1) every grid written in each trace (grid_extract.extract), token position = char_offset * stage1_tokens / len(text)
(2) answer policies at caps 24K..60K: a current (natural / forced-commit replay), b last grid, c most frequent grid,
    d two attempts (a + b/c), e early stop after K identical full-size writes
(3) failure taxonomy
Run:  python -I trace_mining.py  (writes trace_mining_output.txt, per_trace.jsonl, policies.json next to itself)
"""
import bisect, collections, json, os, sys
from tokenizers import Tokenizer
_TOK = Tokenizer.from_file('C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/qwen38_tokenizer/tokenizer.json')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "trace_mining"))
from grid_extract import extract, parse_grid, parse_row_line, json_grids  # noqa: E402

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
G2C = ROOT + "work_2026-10-07/qwen38/g2c_results/"
CH = json.load(open(ROOT + "kaggle/combined/arc-agi_evaluation2_challenges.json"))
SO = json.load(open(ROOT + "kaggle/combined/arc-agi_evaluation2_solutions.json"))
VOTES = {r["key"]: r.get("top_votes", 0) for r in json.load(open(ROOT + "work_2026-10-07/qwen38/route_feats_eval2.json"))}
TR = [json.loads(l) for l in open(G2C + "g2c_traces.jsonl", encoding="utf-8")]
RP = collections.defaultdict(dict)
for l in open(G2C + "g2c_replay.jsonl"):
    r = json.loads(l)
    RP[r["cap"]][r["key"]] = r
CAPS = [24576, 32768, 40960, 49152, 55296, 61440]
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s)


T = lambda g: tuple(map(tuple, g))
shape = lambda g: (len(g), len(g[0]))


def expected_shape(task, ti):
    """Deployable output-shape guess from the train pairs only (no gold)."""
    tr = task["train"]
    tin = task["test"][ti]["input"]
    if all(shape(p["input"]) == shape(p["output"]) for p in tr):
        return shape(tin), "same-as-input"
    outs = {shape(p["output"]) for p in tr}
    if len(outs) == 1:
        return outs.pop(), "constant"
    rh = {(shape(p["output"])[0] / shape(p["input"])[0]) for p in tr}
    rw = {(shape(p["output"])[1] / shape(p["input"])[1]) for p in tr}
    if len(rh) == 1 and len(rw) == 1:
        h, w = shape(tin)[0] * rh.pop(), shape(tin)[1] * rw.pop()
        if h == int(h) and w == int(w) and 0 < h <= 30 and 0 < w <= 30:
            return (int(h), int(w)), "ratio"
    return None, "unknown"


def diff_cells(a, b):
    if shape(a) != shape(b):
        return None
    return sum(x != y for ra, rb in zip(a, b) for x, y in zip(ra, rb))


# ------------------------------------------------------------------ per-trace extraction
rows = []
for r in TR:
    key = r["key"]
    tid, ti = key.rsplit("_", 1)
    ti = int(ti)
    task = CH[tid]
    gold = T(SO[tid][ti])
    text = r["stage1_text"]
    L = len(text)
    ntok = r["stage1_tokens"]
    _enc = _TOK.encode(text, add_special_tokens=False)
    _starts = [o[0] for o in _enc.offsets]
    tk = lambda ch, _s=_starts: bisect.bisect_left(_s, ch)  # EXACT: tokens starting before char ch
    te = text.find("</think>")
    think_end = te if te >= 0 else L
    prompt_grids = set()
    for p in task["train"]:
        prompt_grids.add(T(p["input"]))
        prompt_grids.add(T(p["output"]))
    for p in task["test"]:
        prompt_grids.add(T(p["input"]))
    ev = extract(text)
    reason = [(g, tk(e), src) for g, e, src in ev if e <= think_end]
    answer_ev = [(g, tk(e), src) for g, e, src in ev if e > think_end]
    final = None
    if te >= 0:
        fg = parse_grid(text[te:])
        final = T(fg) if fg else None
    exp, exp_rule = expected_shape(task, ti)
    nonprompt = [x for x in reason if x[0] not in prompt_grids]
    full_or = [x for x in nonprompt if shape(x[0]) == shape(gold)]
    gold_w = [x for x in reason if x[0] == gold]
    best_d = min((diff_cells(x[0], gold) for x in full_or), default=None)
    rec = dict(key=key, votes=VOTES.get(key, 0), mode=r["mode"], correct=bool(r["correct"]), cap=r["cap"],
               prompt_tokens=r["prompt_tokens"], stage1=ntok, stage2=int(r.get("stage2_tokens", 0) or 0),
               think_end_tok=round(tk(think_end)), gold_shape=shape(gold), exp_shape=exp, exp_rule=exp_rule,
               n_events=len(ev), n_reason_events=len(reason), n_distinct_reason=len({x[0] for x in reason}),
               n_prompt_copies=sum(1 for x in reason if x[0] in prompt_grids),
               n_full_writes=len(full_or), n_full_distinct=len({x[0] for x in full_or}),
               gold_writes_reason=len(gold_w), gold_first_tok=round(gold_w[0][1]) if gold_w else None,
               gold_in_answer=any(x[0] == gold for x in answer_ev),
               final_known=final is not None, final_correct=(final == gold) if final else None,
               final_shape_ok=(shape(final) == shape(gold)) if final else None,
               final_diff=diff_cells(final, gold) if final else None,
               best_full_diff=best_d, gold_cells=len(gold) * len(gold[0]))
    # partial progress: how many of the gold rows that differ from the test input were ever written as a row
    rowset = set()
    for ln in text[:think_end].split("\n"):
        pr = parse_row_line(ln)
        if pr:
            rowset.add(tuple(pr[2]))
    for g, _, _ in json_grids(text[:think_end]):
        rowset.update(g)
    tin = T(task["test"][ti]["input"])
    same = shape(tin) == shape(gold)
    chg = [k for k in range(len(gold)) if not same or gold[k] != tin[k]]
    # gold-free progress signal: rows (any format) of the expected output width that are not rows of any prompt grid
    prow = {row for g in prompt_grids for row in g}
    W = exp[1] if exp else None
    rp, off = [], 0
    for ln in text[:think_end].split("\n"):
        pr = parse_row_line(ln)
        off += len(ln) + 1
        if pr and tuple(pr[2]) not in prow and len(pr[2]) >= 2 and (W is None or len(pr[2]) == W):
            rp.append((tuple(pr[2]), tk(off)))
    rec["_newrows"] = rp
    rec["changed_rows"] = len(chg)
    rec["changed_rows_written"] = sum(1 for k in chg if gold[k] in rowset)
    rec["_reason"] = reason
    rec["_prompt"] = prompt_grids
    rec["_gold"] = gold
    rec["_final"] = final
    rows.append(rec)

# sanity: the extractor must recover the harness answer for natural finishes
P("=" * 100)
P("SANITY: natural finishes, extractor vs harness flag")
nat = [x for x in rows if x["mode"] == "natural"]
agree = sum(1 for x in nat if (x["final_correct"] is True) == x["correct"])
P(f"  natural traces {len(nat)}; harness-parse of the answer section agrees with the recorded correct flag on {agree}/{len(nat)}")
P(f"  gold grid found by the extractor in the answer section of {sum(x['gold_in_answer'] for x in nat if x['correct'])}"
  f"/{sum(x['correct'] for x in nat)} natural-correct traces")

# ------------------------------------------------------------------ (1) per-trace table
P("=" * 100)
P("(1) GRIDS WRITTEN INSIDE THE REASONING (before </think>); tok = approx token position")
P(f"{'key':<12}{'v':>2} {'mode':<7}{'ok':>3} {'stage1':>6} {'gold':>7} {'exp(rule)':>16} {'ev':>4} {'dist':>4} {'prmt':>4}"
  f" {'full':>4} {'fdis':>4} {'goldW':>5} {'gold1st':>7} {'frac':>5} {'bestD':>5} {'final':>10}")
for x in rows:
    frac = (x["gold_first_tok"] / x["stage1"]) if x["gold_first_tok"] is not None else None
    fin = "-" if not x["final_known"] else ("OK" if x["final_correct"] else (f"d{x['final_diff']}" if x["final_shape_ok"] else "shape"))
    P(f"{x['key']:<12}{x['votes']:>2} {x['mode']:<7}{'Y' if x['correct'] else '.':>3} {x['stage1']:>6} "
      f"{'%dx%d' % x['gold_shape']:>7} {('%dx%d' % x['exp_shape'] if x['exp_shape'] else '?') + '(' + x['exp_rule'][:4] + ')':>16}"
      f" {x['n_reason_events']:>4} {x['n_distinct_reason']:>4} {x['n_prompt_copies']:>4} {x['n_full_writes']:>4} {x['n_full_distinct']:>4}"
      f" {x['gold_writes_reason']:>5} {str(x['gold_first_tok']):>7} {('%.2f' % frac) if frac is not None else '-':>5}"
      f" {str(x['best_full_diff']):>5} {fin:>10}")
P("columns: v=NVARC top votes; ev=grid writes in reasoning; dist=distinct grids; prmt=copies of prompt grids;"
  " full=writes of non-prompt grids with the GOLD shape; fdis=distinct of those; goldW=times gold written in reasoning;"
  " gold1st=token position of first gold write; frac=gold1st/stage1; bestD=min differing cells among full-size writes;"
  " final=natural answer (OK / dN cells wrong / wrong shape)")

# summary of (1)
solved = [x for x in rows if x["correct"]]
P("")
P(f"Exp-shape rule (train pairs only) vs gold shape: "
  f"{sum(1 for x in rows if x['exp_shape'] == x['gold_shape'])}/{len(rows)} right, "
  f"{sum(1 for x in rows if x['exp_shape'] is None)} unknown, "
  f"{sum(1 for x in rows if x['exp_shape'] is not None and x['exp_shape'] != x['gold_shape'])} wrong; "
  f"rules {dict(collections.Counter(x['exp_rule'] for x in rows))}")
P(f"Traces with >=1 full-size (gold-shape) non-prompt grid in the reasoning: {sum(1 for x in rows if x['n_full_writes'])}/48; "
  f"natural {sum(1 for x in rows if x['n_full_writes'] and x['mode'] == 'natural')}/{len(nat)}, "
  f"cap-hit {sum(1 for x in rows if x['n_full_writes'] and x['mode'] != 'natural')}/{48 - len(nat)}")
P(f"Gold written somewhere in the reasoning: {sum(1 for x in rows if x['gold_writes_reason'])}/48 "
  f"(solved {sum(1 for x in solved if x['gold_writes_reason'])}/{len(solved)}, "
  f"unsolved {sum(1 for x in rows if x['gold_writes_reason'] and not x['correct'])}/{48 - len(solved)})")
fr = [x["gold_first_tok"] / x["stage1"] for x in rows if x["gold_first_tok"] is not None and x["mode"] == "natural"]
if fr:
    fr.sort()
    P(f"Natural-correct traces that wrote gold before </think>: {len(fr)}; first gold write at fraction of trace: "
      f"min {fr[0]:.2f} median {fr[len(fr) // 2]:.2f} max {fr[-1]:.2f}")
    tail = [x["think_end_tok"] - x["gold_first_tok"] for x in rows if x["gold_first_tok"] is not None and x["mode"] == "natural"]
    P(f"  thinking tokens AFTER the first gold write (verification tail): sum {sum(tail):,}, mean {sum(tail) / len(tail):,.0f}, "
      f"of {sum(x['stage1'] for x in rows):,} total stage-1 tokens over all 48 = {100 * sum(tail) / sum(x['stage1'] for x in rows):.1f}%")

# ------------------------------------------------------------------ (2) policies
def a_result(x, c):
    """Current harness: natural if finished within c, else forced-commit replay at c (60K = the real run)."""
    ce = min(c, x["cap"])
    if x["mode"] == "natural" and x["stage1"] <= ce:
        return x["correct"], x["stage1"], "nat"
    if c >= 61440 or (c not in RP or x["key"] not in RP[c]):
        return x["correct"], x["stage1"] + x["stage2"], "forced60"  # real run (981571dc capped at 52986)
    rp = RP[c][x["key"]]
    return bool(rp["correct"]), rp["tokens"], rp["kind"]


def cands(x, c, oracle):
    ce = min(c, x["cap"])
    out = []
    for g, p, src in x["_reason"]:
        if p > ce:
            break
        if g in x["_prompt"]:
            continue
        out.append((g, p))
    if oracle:
        want = x["gold_shape"]
    else:
        want = x["exp_shape"]
        if want is None:  # unknown rule: most-written shape among non-trivial non-prompt grids (ties -> latest)
            cnt, last = collections.Counter(), {}
            for g, p in out:
                if len(g) * len(g[0]) >= 4:
                    cnt[shape(g)] += 1
                    last[shape(g)] = p
            want = max(cnt, key=lambda s: (cnt[s], last[s])) if cnt else None
    return [(g, p) for g, p in out if shape(g) == want]


def pick_last(cs, exclude=None):
    for g, p in reversed(cs):
        if g != exclude:
            return g
    return None


def pick_freq(cs, exclude=None):
    cnt, last = collections.Counter(), {}
    for g, p in cs:
        if g == exclude:
            continue
        cnt[g] += 1
        last[g] = p
    return max(cnt, key=lambda g: (cnt[g], last[g])) if cnt else None


def policy(x, c, name, oracle=False, K=None):
    """-> (solved, tokens, answered)"""
    ok_a, tok_a, kind = a_result(x, c)
    natural_done = kind == "nat"
    ce = min(c, x["cap"])
    gold = x["_gold"]
    if name == "a":
        return ok_a, tok_a, True
    cs = cands(x, c, oracle)
    if name in ("b", "c", "b_pure", "c_pure"):
        if natural_done:
            return ok_a, tok_a, True
        g = pick_last(cs) if name[0] == "b" else pick_freq(cs)
        if g is not None:
            return g == gold, ce, True
        if name.endswith("pure"):
            return False, ce, False
        return ok_a, tok_a, True  # fallback: forced commit
    if name in ("d_b", "d_c"):
        excl = x["_final"] if natural_done else None
        g = pick_last(cs, excl) if name == "d_b" else pick_freq(cs, excl)
        return ok_a or (g == gold), tok_a, True
    if name == "e":
        cnt = collections.Counter()
        for g, p in cs:
            cnt[g] += 1
            if cnt[g] >= K:
                return g == gold, p, True
        return ok_a, tok_a, True
    raise ValueError(name)


subsets = {"all48": rows, "routable(v<4)": [x for x in rows if x["votes"] < 4], "votes0": [x for x in rows if x["votes"] == 0]}
POL = [("a", "a  current (natural | forced-commit)", {}),
       ("b", "b  last grid, fallback forced commit", {}),
       ("b_pure", "b' last grid, no commit at all", {}),
       ("c", "c  most frequent grid, fallback commit", {}),
       ("c_pure", "c' most frequent, no commit", {}),
       ("b", "bO last grid ORACLE shape, fallback", {"oracle": True}),
       ("c", "cO most freq ORACLE shape, fallback", {"oracle": True}),
       ("d_b", "d  2 attempts: a + last grid", {}),
       ("d_c", "d  2 attempts: a + most frequent", {}),
       ("d_b", "dO 2 attempts: a + last (ORACLE shape)", {"oracle": True}),
       ("e", "e  early stop K=2 (else a)", {"K": 2}),
       ("e", "e  early stop K=3 (else a)", {"K": 3}),
       ("e", "eO early stop K=2 ORACLE shape", {"K": 2, "oracle": True}),
       ("e", "eO early stop K=3 ORACLE shape", {"K": 3, "oracle": True})]
summary = {}
for sname, S in subsets.items():
    P("=" * 100)
    P(f"(2) POLICIES on {sname} (n={len(S)}): solves / mean tokens per output / solves per 1M generated tokens")
    P(f"{'policy':<40}" + "".join(f"{'cap ' + str(c // 1024) + 'K':>22}" for c in CAPS))
    for pname, label, kw in POL:
        cells = []
        for c in CAPS:
            res = [policy(x, c, pname, **kw) for x in S]
            s = sum(r[0] for r in res)
            tok = sum(r[1] for r in res)
            summary[(sname, label, c)] = (s, tok)
            cells.append(f"{s:>3} {tok / len(S) / 1000:>5.1f}K {1e6 * s / tok:>5.2f}/M")
        P(f"{label:<40}" + "".join(f"{c:>22}" for c in cells))

# early-stop detail: how many traces stop, tokens saved, solves lost/gained
P("=" * 100)
P("(2e) EARLY-STOP DETAIL at the 60K cap (deployable shape unless marked), vs policy a")
for K, oracle in ((1, False), (2, False), (3, False), (2, True), (3, True)):
    stopped = gained = lost = saved = 0
    for x in rows:
        ok_a, tok_a, _ = a_result(x, 61440)
        ok_e, tok_e, _ = policy(x, 61440, "e", oracle=oracle, K=K)
        if tok_e != tok_a or ok_e != ok_a:
            stopped += 1
            saved += tok_a - tok_e
            gained += ok_e and not ok_a
            lost += ok_a and not ok_e
    lostk = [x["key"] for x in rows if a_result(x, 61440)[0] and not policy(x, 61440, "e", oracle=oracle, K=K)[0]]
    P(f"  K={K} {'ORACLE' if oracle else 'deploy'}: traces stopped early {stopped}, solves +{gained} / -{lost}, "
      f"tokens saved {saved:,.0f} ({100 * saved / sum(a_result(x, 61440)[1] for x in rows):.1f}% of policy-a tokens); lost {lostk}")

# where do b / c lose against a?
P("")
P("(2b) KEYS WHERE last-grid (b, deployable shape) DIFFERS FROM a")
for c in (40960, 49152, 61440):
    d = [(x["key"], x["exp_rule"], a_result(x, c)[0], policy(x, c, "b")[0]) for x in rows
         if a_result(x, c)[0] != policy(x, c, "b")[0]]
    P(f"  cap {c}: " + ", ".join(f"{k}[{rule}] a={int(oa)} b={int(ob)}" for k, rule, oa, ob in d))

# ------------------------------------------------------------------ (2f) checkpoint commits from the replays
P("=" * 100)
P("(2f) CHECKPOINT COMMITS (two Qwen attempts from ONE trace: forced commit at c1 + final answer at c2)."
  " Uses the real replay records; extra cost = one extra stage-2 (generated) + one re-prefill of prompt+c1")


def commit_at(x, c):
    """(correct, stage2_tokens_extra, is_natural) of the answer the harness would have at cap c."""
    ok, tok, kind = a_result(x, c)
    if kind == "nat":
        return ok, 0, True
    return ok, tok - min(c, x["cap"]), False


for sname in ("all48", "votes0"):
    S = subsets[sname]
    P(f"  subset {sname} (n={len(S)})")
    for c1, c2 in ((24576, 49152), (32768, 49152), (24576, 61440), (32768, 61440), (40960, 61440), (49152, 61440), (55296, 61440)):
        s_a = s_f = tok_a = tok_f = pre = 0
        gain = []
        for x in S:
            ok2, t2, _ = a_result(x, c2)
            ok1, e1, nat1 = commit_at(x, c1)
            s_a += ok2
            tok_a += t2
            extra = 0 if nat1 else e1  # natural before c1 -> same answer, no extra request
            both = ok2 or (ok1 and not nat1)
            s_f += both
            tok_f += t2 + extra
            pre += 0 if nat1 else (x["prompt_tokens"] + min(c1, x["cap"]))
            if both and not ok2:
                gain.append(x["key"])
        P(f"    c1={c1 // 1024}K + c2={c2 // 1024}K: a(c2) {s_a} solves {1e6 * s_a / tok_a:.2f}/M  ->  two attempts {s_f} solves "
          f"{1e6 * s_f / tok_f:.2f}/M  (+{tok_f - tok_a:,} generated tokens, +{pre / 1e6:.2f}M prefill tokens); gained {gain}")
    union = sum(1 for x in S if any(a_result(x, c)[0] for c in CAPS))
    P(f"    hindsight union over all 6 caps (any commit point right): {union} solves vs a(60K) {sum(a_result(x, 61440)[0] for x in S)}")

# stage-2 non-monotonicity: right at an earlier cap, wrong later
nm = []
for x in rows:
    seq = [int(a_result(x, c)[0]) for c in CAPS]
    if any(seq[i] and not seq[j] for i in range(6) for j in range(i + 1, 6)):
        nm.append((x["key"], "".join(map(str, seq))))
P(f"  traces right at an earlier cap but wrong at a later one (stage-2 sampling noise or later drift): {len(nm)}: {nm}")

# ------------------------------------------------------------------ (2g) abort traces that show no output progress
P("=" * 100)
P("(2g) ABORT-IF-NO-PROGRESS (deployable): at checkpoint c0, a trace still thinking that has written fewer than M distinct"
  " new rows (not rows of any prompt grid) of the expected output width is force-committed at c0 (real replay result);"
  " others run to 60K. Saved tokens could serve more outputs at the same solves/1M.")
feat_tab = []
for c0 in (24576, 32768, 40960):
    for M in (1, 3):
        s = tok = stopped = lost = 0
        lostk = []
        for x in rows:
            ok60, t60, k60 = a_result(x, 61440)
            okc, tc, kc = a_result(x, c0)
            if kc == "nat":
                s += ok60
                tok += t60
                continue
            n_new = len({r for r, p in x["_newrows"] if p <= c0})
            if n_new < M:
                stopped += 1
                s += okc
                tok += tc
                if ok60 and not okc:
                    lost += 1
                    lostk.append(x["key"])
            else:
                s += ok60
                tok += t60
        base_s = sum(a_result(x, 61440)[0] for x in rows)
        base_t = sum(a_result(x, 61440)[1] for x in rows)
        P(f"  c0={c0 // 1024}K M={M}: stopped {stopped:>2} traces, solves {s} (a60K {base_s}), tokens {tok / 1e6:.3f}M "
          f"(a60K {base_t / 1e6:.3f}M, -{100 * (1 - tok / base_t):.0f}%), solves/1M {1e6 * s / tok:.2f} vs {1e6 * base_s / base_t:.2f}; lost {lostk}")
# bootstrap of the solves/1M ratio for the simplest rule (c0=32K, M=1), and the confusion table behind it
import random
def abort_res(x, c0=32768, M=1):
    ok60, t60, _ = a_result(x, 61440)
    okc, tc, kc = a_result(x, c0)
    if kc == "nat" or len({r for r, p in x["_newrows"] if p <= c0}) >= M:
        return ok60, t60, False
    return okc, tc, True
for c0, M in ((32768, 1), (40960, 1), (32768, 3)):
    R = [(a_result(x, 61440)[0], a_result(x, 61440)[1]) + abort_res(x, c0, M) for x in rows]
    st = [r for r in R if r[4]]
    P(f"  rule c0={c0 // 1024}K M={M}: aborted {len(st)}: solved-at-60K-anyway {sum(r[0] for r in st)}, commit-at-c0 right {sum(r[2] for r in st)}; "
      f"continued {len(R) - len(st)}: solved {sum(r[2] for r in R if not r[4])}")
    rng = random.Random(0)
    ratios = []
    for _ in range(4000):
        smp = [R[rng.randrange(len(R))] for _ in R]
        sa, ta = sum(r[0] for r in smp), sum(r[1] for r in smp)
        sp, tp = sum(r[2] for r in smp), sum(r[3] for r in smp)
        if sa:
            ratios.append((sp / tp) / (sa / ta))
    ratios.sort()
    q = lambda f: ratios[int(f * len(ratios))]
    P(f"    bootstrap (4000) of solves/1M ratio policy/a60K: median {q(0.5):.2f}, 90% [{q(0.05):.2f}, {q(0.95):.2f}], "
      f"P(ratio<1) {sum(1 for r in ratios if r < 1) / len(ratios):.2f}; outputs servable on the a60K budget: "
      f"{len(R) * sum(r[1] for r in R) / sum(r[3] for r in R):.1f} vs {len(R)}")
for sname in ("routable(v<4)", "votes0"):
    S = subsets[sname]
    for c0, M in ((32768, 1), (40960, 1)):
        R = [(a_result(x, 61440)[0], a_result(x, 61440)[1]) + abort_res(x, c0, M) for x in S]
        sa, ta, sp, tp = sum(r[0] for r in R), sum(r[1] for r in R), sum(r[2] for r in R), sum(r[3] for r in R)
        P(f"  subset {sname} n={len(S)} rule c0={c0 // 1024}K M={M}: aborted {sum(r[4] for r in R)}, solves {sp} vs {sa}, "
          f"tokens {tp / 1e6:.3f}M vs {ta / 1e6:.3f}M, solves/1M {1e6 * sp / tp:.2f} vs {1e6 * sa / ta:.2f}")
# separation table
P("  per-trace new-row counts at 24K/32K/40K for traces still thinking at 24K (outcome = a at 60K):")
for x in rows:
    if a_result(x, 24576)[2] == "nat":
        continue
    cnts = [len({r for r, p in x["_newrows"] if p <= c}) for c in (24576, 32768, 40960, 49152)]
    P(f"    {x['key']:<12} ok60={int(a_result(x, 61440)[0])} mode={x['mode']:<7} exp={x['exp_rule']:<13} newrows@24/32/40/48K={cnts}")
sat = collections.Counter()
for c in CAPS[:-1]:
    for k, r in RP[c].items():
        if r["kind"] == "replay":
            sat[(r["tokens"] - c >= 2730, bool(r["correct"]))] += 1
P(f"  replay stage-2 length >= 2730 (the observed G2c stage-2 ceiling): {sat[(True, True)]}/{sat[(True, True)] + sat[(True, False)]} correct;"
  f" shorter: {sat[(False, True)]}/{sat[(False, True)] + sat[(False, False)]} correct")

# two-attempt detail
P("")
P("(2d) SECOND-ATTEMPT DETAIL (attempt_2 from the reasoning when NVARC has no candidate), cap 60K and 45K-ish (40K/48K)")
for c in (40960, 49152, 61440):
    for pname in ("d_b", "d_c"):
        add = [x["key"] for x in rows if policy(x, c, pname)[0] and not a_result(x, c)[0]]
        add0 = [k for k in add if VOTES.get(k, 0) == 0]
        P(f"  cap {c}: {pname} adds {len(add)} solves over a ({len(add0)} of them on votes-0 outputs): {add}")

# ------------------------------------------------------------------ (3) failures
P("=" * 100)
P("(3) FAILURE TAXONOMY at the 60K cap (policy a; the forced-commit grid itself was not saved, so cap-hit failures"
  " are classed by what the reasoning wrote)")
tax = collections.Counter()
lines = []
for x in rows:
    if x["correct"]:
        continue
    if x["mode"] == "natural":
        if not x["final_known"]:
            cls = "natural: answer unparseable (malformed grid)"
        elif not x["final_shape_ok"]:
            cls = "natural: wrong output shape"
        elif x["final_diff"] <= max(3, 0.02 * x["gold_cells"]):
            cls = "natural: near-miss (<=max(3,2%) cells)"
        else:
            cls = "natural: same shape, many cells wrong"
    else:
        if x["gold_writes_reason"]:
            cls = "cap-hit: gold written in reasoning, commit wrong"
        elif x["n_full_writes"] == 0:
            cls = "cap-hit: never wrote a full-size candidate"
        elif x["best_full_diff"] is not None and x["best_full_diff"] <= max(3, 0.02 * x["gold_cells"]):
            cls = "cap-hit: near-miss full-size candidate written"
        else:
            cls = "cap-hit: full-size candidates, all far"
    tax[cls] += 1
    lines.append(f"  {x['key']:<12} {cls:<52} gold {x['gold_shape'][0]}x{x['gold_shape'][1]} final_diff={x['final_diff']} "
                 f"best_full_diff={x['best_full_diff']} full_writes={x['n_full_writes']} "
                 f"changed-gold-rows written {x['changed_rows_written']}/{x['changed_rows']}")
for k, v in tax.most_common():
    P(f"  {v:>3}  {k}")
P(f"  never produced the gold grid anywhere (reasoning or answer) among failures: "
  f"{sum(1 for x in rows if not x['correct'] and not x['gold_writes_reason'] and not x['gold_in_answer'])}/{48 - len(solved)}")
for l in lines:
    P(l)
P("")
P("Partial progress = share of the gold rows that differ from the test input which the reasoning ever wrote as a row:")
for lab, S in (("solved natural", [x for x in rows if x["correct"] and x["mode"] == "natural"]),
               ("solved by forced commit", [x for x in rows if x["correct"] and x["mode"] != "natural"]),
               ("failed natural", [x for x in rows if not x["correct"] and x["mode"] == "natural"]),
               ("failed cap-hit", [x for x in rows if not x["correct"] and x["mode"] != "natural"])):
    fr = sorted(x["changed_rows_written"] / max(1, x["changed_rows"]) for x in S)
    if fr:
        P(f"  {lab:<24} n={len(S):>2}  zero {sum(1 for f in fr if f == 0):>2}  >=50% {sum(1 for f in fr if f >= 0.5):>2}"
          f"  median {fr[len(fr) // 2]:.2f}   values {[round(f, 2) for f in fr]}")
# output size vs outcome
P("")
P("Outcome by gold size (cells):")
for lo, hi in ((0, 100), (100, 300), (300, 600), (600, 901)):
    S = [x for x in rows if lo <= x["gold_cells"] < hi]
    if S:
        P(f"  {lo:>3}-{hi - 1:<3} cells: n={len(S):>2} solved {sum(x['correct'] for x in S):>2} natural {sum(x['mode'] == 'natural' for x in S):>2}"
          f" any-full-size-write {sum(1 for x in S if x['n_full_writes']):>2}")

with open(os.path.join(HERE, "per_trace.jsonl"), "w") as f:
    for x in rows:
        f.write(json.dumps({k: v for k, v in x.items() if not k.startswith("_")}) + "\n")
with open(os.path.join(HERE, "policies.json"), "w") as f:
    json.dump([{"subset": s, "policy": l, "cap": c, "solves": v[0], "tokens": v[1]} for (s, l, c), v in summary.items()], f, indent=0)
with open(os.path.join(HERE, "trace_mining_output.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")

# ---- addendum: dump per-trace abort inputs for cross-validation (exact token positions)
_dump = []
for x in rows:
    d = {"key": x["key"], "votes": x["votes"], "exp_rule": x["exp_rule"], "gold_cells": x["gold_cells"],
         "ok60": bool(a_result(x, 61440)[0]), "t60": a_result(x, 61440)[1]}
    for c0 in (24576, 32768, 40960):
        okc, tc, kc = a_result(x, c0)
        d[f"c{c0}"] = {"ok": bool(okc), "t": tc, "kind": kc,
                       "newrows": len({r for r, p in x["_newrows"] if p <= c0})}
    _dump.append(d)
with open(os.path.join(HERE, "abort_inputs_exact.json"), "w") as f:
    json.dump(_dump, f, indent=0)
