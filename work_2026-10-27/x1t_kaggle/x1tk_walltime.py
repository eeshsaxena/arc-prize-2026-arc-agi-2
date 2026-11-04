"""X1-T-K wall-time model (X1TK_PREREG.md, 'Wall time and quota'). Laptop only, CPU, ~3 min.

A step-level simulation of vLLM 0.27.1's V1 scheduler on Kaggle 4x L4 with v7's server (TP4, FP8 KV, MTP k=2,
--max-num-seqs 24, max-model-len 81,920), driven by real token counts and checked against EXP-T's real run.
- Decode: seconds per token per sequence = c0 + c1 x decoding + c2 x KV tokens (M), least squares on EXP-T's
  decode-only stat lines (exp_t_kaggle/out/expt/vllm_server.log: no prompt tokens in that line or the one before,
  nobody waiting); acceptance length 2.53 (the log's mean). Median error about 3 %.
- Prefill: P tok/s, MEASURED on Kaggle 4x L4, not fitted: 1,335 (v7 commit log) / 1,423-1,558 (EXP-F); 1,450 central.
  Each step schedules 2,048 tokens (the log's max_num_scheduled_tokens): 3 per decoding sequence, the rest prefill
  chunks; step time = decode time + chunk / P.
- Admission and preemption as V1 does them (and as EXP-T's log shows; NOT "a request is admitted only when its whole
  sequence fits"): running requests are scheduled first; one that cannot get KV preempts the most recently admitted
  running request, which goes to the front of the waiting queue and later RECOMPUTES its whole context; waiting
  requests are admitted (one prefill chunk of KV needed) only in a step without a preemption. Pool 1,219,399 tokens.
  EXP-T shows the thrash at 50-85 min: KV 97-99 %, 3-6 waiting, gen ~30 tok/s.
- Client: g2c's (N jobs at once, each = stage 1, then its forced commit = prompt + stage 1 + 21 tokens re-prefill).
Validation: EXP-T's own 48 requests in its own order at concurrency 24 replay in ~181 min against the real 154.9 (the
model over-charges the thrash); runs with NO preemption carry no thrash error.
T 1.0's token counts are unknown, so the T arm runs as the 10-07 baseline's lengths, EXP-T's lengths, and the
baseline +15 % stage 1 (more forced commits); the control is the baseline's lengths.
  python x1tk_walltime.py   (output kept in x1tk_walltime_output.txt)
"""
import json, os, re
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.join(HERE, "..")
LOG = os.path.join(W27, "exp_t_kaggle", "out", "expt", "vllm_server.log")
EXPT = os.path.join(W27, "exp_t_kaggle", "out", "expt", "g2c_traces_T.jsonl")
EXPT_TARGETS = os.path.join(W27, "exp_t_kaggle", "out", "kit", "g2c_targets.json")
BASE = os.path.join(W27, "gold_rental", "kit", "g2c_traces.jsonl")
TARGETS = os.path.join(W27, "gold_rental", "kit_x1t", "g2c_targets.json")
KV_CAP, SEQS, BUDGET, SPEC, ACC, FC = 1219399, 24, 2048, 3, 2.53, 21
EXPT_MIN = 154.85  # EXP-T: first stat line after server-up (05:50:13) to G2C_RUN_DONE (08:25:04)
SETUP_MIN, SCORE_MIN = 9.8, 3.0  # EXP-T: kit + venv install 2.5 min + cold server 7.3 min; score + copy


def fit_decode():
    rows = []
    pat = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
                     r"Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
    for line in open(LOG, encoding="utf-8", errors="ignore"):
        m = pat.search(line)
        if m:
            rows.append([float(x) for x in m.groups()])
    X, Y = [], []
    for i, (p, g, n, w, kv) in enumerate(rows):
        if i and rows[i - 1][0] == 0 and p == 0 and w == 0 and n >= 3 and g > 100:
            X.append([1, n, kv / 100 * KV_CAP / 1e6])
            Y.append(n / g)
    X, Y = np.array(X), np.array(Y)
    c = np.linalg.lstsq(X, Y, rcond=None)[0]
    return c, len(Y), float(np.median(np.abs(X @ c - Y) / Y)), len(rows)


def jobs_from(traces, order, arm, scale=1.0):
    by = {t["key"]: t for t in traces}
    out = []
    for k in order:
        t = by[k]
        g1 = int(t["stage1_tokens"] * scale)
        forced = t["mode"] != "natural" or g1 >= t["cap"]
        out.append({"arm": arm, "key": k, "p": t["prompt_tokens"], "g1": min(g1, t["cap"]), "forced": forced,
                    "s2": (t.get("stage2_tokens") or 1800) if forced else 0})
    return out


def interleave(a, b):
    """X1-T-K's default order: per key, both arms adjacent, which one first alternating"""
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        out += [x, y] if i % 2 == 0 else [y, x]
    return out


def simulate(jobs, c, P, conc=24, overhead=0):
    """-> (minutes to the last answer, preemptions, {arm: minutes its last answer lands})"""
    t, queue, slots = 0.0, deque(jobs), 0
    waiting, running = deque(), []
    npre, end = 0, {}

    def submit(j, stage):
        waiting.append({"j": j, "stage": stage, "need": j["p"] if stage == 1 else j["p"] + j["g1"] + FC,
                        "ctx": float(overhead), "gen": j["g1"] if stage == 1 else j["s2"], "out": 0.0})

    while queue or waiting or running:
        while queue and slots < conc:
            submit(queue.popleft(), 1)
            slots += 1
        kv = sum(r["ctx"] for r in running)
        budget, pre, chunk, dec, i = BUDGET, False, 0.0, [], 0
        while i < len(running) and budget > 0:
            r = running[i]
            x = SPEC if r["need"] <= 0 else min(r["need"], budget)
            gone = False
            while kv + x > KV_CAP:  # V1: preempt the most recently admitted running request (full recompute later)
                v = running.pop()
                kv -= v["ctx"]
                v["need"], v["ctx"] = v["ctx"] - overhead + max(v["need"], 0), float(overhead)
                waiting.appendleft(v)
                pre, npre = True, npre + 1
                if v is r:
                    gone = True
                    break
            if gone:
                break
            if r["need"] <= 0:
                dec.append(r)
                budget -= SPEC
            else:
                r["need"] -= x
                r["ctx"] += x
                kv, budget, chunk = kv + x, budget - x, chunk + x
            i += 1
        while not pre and waiting and len(running) < SEQS and budget > 0:  # V1: no admission in a preempting step
            r = waiting[0]
            x = min(r["need"], budget)
            if kv + x + overhead > KV_CAP:
                break
            running.append(waiting.popleft())
            r["need"] -= x
            r["ctx"] += x
            kv, budget, chunk = kv + x + overhead, budget - x, chunk + x
        t += (ACC * (c[0] + c[1] * len(dec) + c[2] * kv / 1e6) if dec else 0.02) + chunk / P
        for r in dec:
            g = min(ACC, r["gen"] - r["out"])
            r["out"] += g
            r["ctx"] += g
        for r in [r for r in running if r["need"] <= 0 and r["out"] >= r["gen"]]:
            running.remove(r)
            j = r["j"]
            if r["stage"] == 1 and j["forced"]:
                submit(j, 2)
            else:
                slots -= 1
                end[j["arm"]] = t / 60
    return t / 60, npre, end


def main():
    c, n, err, nrows = fit_decode()
    print("decode fit on %d of %d EXP-T stat lines: s/token/seq = %.4f + %.5f x decoding + %.4f x KV (M tokens); "
          "median error %.1f %%" % (n, nrows, c[0], c[1], c[2], 100 * err))
    expt = [json.loads(x) for x in open(EXPT)]
    base = [json.loads(x) for x in open(BASE)]
    eorder, order = json.load(open(EXPT_TARGETS)), json.load(open(TARGETS))
    for P in (1335, 1450, 1550):
        m, npre, _ = simulate(jobs_from(expt, eorder, "E"), c, P)
        print("validation: EXP-T replay (its 48 requests, its order, concurrency 24), P %d: %.1f min (real %.1f), "
              "%d preemptions" % (P, m, EXPT_MIN, npre))
    cj = jobs_from(base, order, "C")
    arms = {"baseline lengths": jobs_from(base, order, "T"),
            "EXP-T lengths": sorted(jobs_from(expt, eorder, "T"), key=lambda j: order.index(j["key"])),
            "baseline +15 % stage 1": jobs_from(base, order, "T", 1.15)}
    print("\nrun minutes (first request to last answer), P 1450, no per-request KV overhead:")
    print("%-24s %5s  %-26s  %-20s  %s" % ("T arm as", "conc", "AB interleaved (preempt)", "AB T-first: T / all",
                                           "T only"))
    for conc in (24, 22, 20, 18, 16):
        for name, tj in arms.items():
            ab, abp, _ = simulate(interleave(tj, cj), c, 1450, conc)
            pr, _, pe = simulate(tj + cj, c, 1450, conc)
            a1 = simulate(tj, c, 1450, conc)[0]
            print("%-24s %5d  %6.0f (%5d)               %4.0f / %4.0f          %4.0f" % (name, conc, ab, abp, pe["T"],
                                                                                            pr, a1))
    print("\nsensitivity, AB interleaved, T arm = baseline lengths:")
    for conc in (20, 18, 16):
        for P, ov in ((1335, 0), (1550, 0), (1450, 5000), (1450, 7500), (1450, 10000)):
            ab, abp, _ = simulate(interleave(arms["baseline lengths"], cj), c, P, conc, ov)
            print("  conc %d, P %d, per-request KV overhead %5d tokens: %.0f min, %d preemptions" % (conc, P, ov, ab, abp))
    print("\nkernel wall = setup %.1f + run + score/copy %.1f min; quota = 2 x wall (4x L4 bills double)" % (
        SETUP_MIN, SCORE_MIN))
    for conc in (24, 18):
        for name, tj in arms.items():
            ab = simulate(interleave(tj, cj), c, 1450, conc)[0]
            w = (SETUP_MIN + ab + SCORE_MIN) / 60
            print("  conc %d, T arm as %-24s wall %.2f h, quota %.1f h" % (conc, name, w, 2 * w))


if __name__ == "__main__":
    main()
