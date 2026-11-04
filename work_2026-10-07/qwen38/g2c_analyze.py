"""Solves and tokens per thinking cap from G2c (60K-cap run + truncation replays at lower caps)."""
import json, sys, collections
D = sys.argv[1] if len(sys.argv) > 1 else "g2c_results"
T = {json.loads(l)["key"]: json.loads(l) for l in open(f"{D}/g2c_traces.jsonl")}
RP = [json.loads(l) for l in open(f"{D}/g2c_replay.jsonl")]
by = collections.defaultdict(dict)
for r in RP:
    by[r["cap"]][r["key"]] = r
caps = sorted(by) + [61440]
print(f"{'cap':>6} {'solved':>7} {'p':>6} {'tokens':>10} {'tok/out':>8} {'solves/1M':>9}  missing")
for c in caps:
    s = tok = n = miss = 0
    for k, t in T.items():
        if c == 61440:
            s += t.get("correct", False); tok += t.get("stage1_tokens", 0) + t.get("stage2_tokens", 0); n += 1
            continue
        r = by[c].get(k)
        if r is None:
            if t.get("mode") == "natural" and t["stage1_tokens"] <= c:
                r = {"correct": t["correct"], "tokens": t["stage1_tokens"]}
            else:
                miss += 1
                continue
        s += r["correct"]; tok += r.get("tokens", c); n += 1
    print(f"{c:>6} {s:>4}/{n:<3} {s / max(1, n):>6.3f} {tok:>10,} {tok / max(1, n):>8,.0f} {1e6 * s / max(1, tok):>9.2f}  {miss}")
