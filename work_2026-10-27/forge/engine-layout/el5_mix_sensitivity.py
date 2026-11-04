"""engine-layout EL5: sensitivity of the EL2 sim results to the trace mix: holdout-only (MEAS-1, mean prompt 6.3K) vs
G2c-only (mean prompt 8.2K, max 24.8K) vs both. Same variants as EL2 (subset). Read-only inputs."""
import json, statistics as st, el2_kv_pressure_sim as m
def load(p):
    out = []
    for l in open(m.BASE + p):
        r = json.loads(l); f = r["mode"] == "forced"
        out.append((r["prompt_tokens"], r["stage1_tokens"], f, (r.get("stage2_tokens") or 0) if f else 0))
    return out
H, G2 = load("meas1/holdout_traces.jsonl"), load("gold_rental/kit/g2c_traces.jsonl")
VAR = [("attention fix", dict(b=m.B_FIX)), ("warm cache", dict(T_min=284.7)), ("prefix align hit.9", dict(prefix=True, G=12)),
       ("prefix align hit.6", dict(prefix=True, G=12, hit=0.6)), ("align G12, reuse fails (hit 0)", dict(prefix=True, G=12, hit=0.0)),
       ("C=22", dict(C=22)), ("stagger 60s", dict(stagger_s=60)), ("attn fix + cache + prefix align", dict(b=m.B_FIX, T_min=284.7, prefix=True, G=12))]
seeds = range(30)
for name, tr in (("holdout-only", H), ("g2c-only", G2), ("both", H + G2)):
    m.TR[:] = tr
    base = [m.run(s, kappa=0.782) for s in seeds]
    print(f"== mix {name}: v7 baseline {st.mean(r['tps'] for r in base):5.1f} tok/s, preempt {st.mean(r['pre'] for r in base):5.1f}, "
          f"recompute {st.mean(r['recompute'] for r in base) / 1e6:4.2f}M, outputs {st.mean(r['outputs'] for r in base):5.1f}")
    for vn, kw in VAR:
        res = [m.run(s, kappa=0.782, **kw) for s in seeds]
        rel = [x["gen"] / y["gen"] - 1 for x, y in zip(res, base)]
        print(f"   {vn:34s} {st.mean(rel):+6.1%} (sd {st.pstdev(rel):4.1%})  preempt {st.mean(r['pre'] for r in res):5.1f}  "
              f"outputs {st.mean(r['outputs'] for r in res):5.1f}")
