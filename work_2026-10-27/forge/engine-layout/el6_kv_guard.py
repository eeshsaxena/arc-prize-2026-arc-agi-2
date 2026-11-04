"""engine-layout EL6: client-side KV-aware admission ("KV guard") in the EL2 sim: a new output is admitted only while
the block pool is below u_th used (stage-2 forced commits are never held). In qwen_phase this would read
vllm:kv_cache_usage_perc from /metrics each loop. Compared across the three trace mixes. Read-only inputs."""
import json, statistics as st, el2_kv_pressure_sim as m
def load(p):
    out = []
    for l in open(m.BASE + p):
        r = json.loads(l); f = r["mode"] == "forced"
        out.append((r["prompt_tokens"], r["stage1_tokens"], f, (r.get("stage2_tokens") or 0) if f else 0))
    return out
H, G2 = load("meas1/holdout_traces.jsonl"), load("gold_rental/kit/g2c_traces.jsonl")
src = open("el2_kv_pressure_sim.py").read()
src = src.replace("def run(seed, T_min=280.0,", "def run(seed, u_th=9.0, T_min=280.0,")
src = src.replace("            if not slot_busy[s] and t >= slot_next_time[s]:",
                  "            if not slot_busy[s] and t >= slot_next_time[s] and (N_BLOCKS - free) / N_BLOCKS < u_th:")
ns = {}
exec(compile(src, "el2_guard", "exec"), ns)
seeds = range(30)
for name, tr in (("holdout-only", H), ("g2c-only", G2), ("both", H + G2)):
    ns["TR"][:] = tr
    base = [ns["run"](s, kappa=0.782) for s in seeds]
    print(f"== mix {name}: v7 {st.mean(r['tps'] for r in base):5.1f} tok/s preempt {st.mean(r['pre'] for r in base):5.1f}")
    for kw in (dict(u_th=0.80), dict(u_th=0.85), dict(u_th=0.90), dict(u_th=0.85, b=m.B_FIX), dict(u_th=0.85, prefix=True, G=12)):
        res = [ns["run"](s, kappa=0.782, **kw) for s in seeds]
        rel = [x["gen"] / y["gen"] - 1 for x, y in zip(res, base)]
        print(f"   {str(kw):45s} {st.mean(rel):+6.1%} (sd {st.pstdev(rel):4.1%}) preempt {st.mean(r['pre'] for r in res):5.1f} outputs {st.mean(r['outputs'] for r in res):5.1f}")
