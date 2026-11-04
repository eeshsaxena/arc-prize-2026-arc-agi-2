"""skeptic (inline-commit-thinking-budget): real-cap value of the in-stream commit (TB) vs v7 and vs v7.2 (prefix
caching, mamba align), on the engine-layout lens's own KV/preemption sim (forge/engine-layout/el2_kv_pressure_sim.py,
read-only, imported as a module), then the repo's tokens -> points conversion (forge/engine-layout/el7_points.py:
+10% Qwen tokens = +0.20..+0.38 public pts, central 0.28).

TB is modelled as 'prefix=True, G=9, hit=1.0' (the trace KV never leaves; no extra GDN blocks; only the 30-token
commit text is new) plus a host-side step penalty for turning on output-token tracking (per-step event sync on the
previous step's sampled ids + draft-token D2H copy, vllm_v1_worker_gpu_input_batch.py update_async_output_token_ids,
gpu_model_runner _copy_draft_token_ids_to_cpu; v7 has no penalties, so today it skips both).
v7.2 = 'prefix=True, G=12, hit=0.97, step_penalty=0.04' (el2 / skeptic-expp-real-cap convention).
Bench caps 12,288/2,048 are also run to show what the lens's EXP-TB bench can and cannot separate.
"""
import importlib.util, statistics as st, sys

EL = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/engine-layout/el2_kv_pressure_sim.py"
spec = importlib.util.spec_from_file_location("el2", EL)
el2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(el2)
K = 0.782
FULL = list(el2.TR)


def capped(tr, cap, ans):
    out = []
    for P, s1, f, s2 in tr:
        if s1 > cap or f:
            out.append((P, min(s1, cap), True, min(max(s2, 300), ans)))
        else:
            out.append((P, s1, False, 0))
    return out


ARMS = [
    ("v7 (two-stage)", dict()),
    ("v7.2 prefix align G12 hit .97 +4%", dict(prefix=True, G=12, hit=0.97, step_penalty=0.04)),
    ("TB, overhead 0%", dict(prefix=True, G=9, hit=1.0)),
    ("TB, overhead 2%", dict(prefix=True, G=9, hit=1.0, step_penalty=0.02)),
    ("TB, overhead 5%", dict(prefix=True, G=9, hit=1.0, step_penalty=0.05)),
]
LO, HI, MID = 0.020, 0.038, 0.028      # pts per +1% Qwen tokens (el7)

for label, T_min, tr, seeds in (("REAL caps 61,440/6,144, 280 engine-min", 280.0, FULL, range(16)),
                                ("BENCH caps 12,288/2,048, 35 min (window 600-2100 s not separated)", 35.0,
                                 capped(FULL, 12288, 2048), range(12))):
    el2.TR[:] = tr
    print("==", label)
    base = [el2.run(s, kappa=K, T_min=T_min) for s in seeds]
    res = {}
    for name, kw in ARMS:
        rs = [el2.run(s, kappa=K, T_min=T_min, **kw) for s in seeds]
        rel = [a["gen"] / b["gen"] - 1 for a, b in zip(rs, base)]
        res[name] = st.mean(rel)
        print(f"   {name:36s} gen {st.mean(r['gen'] for r in rs) / 1e6:5.2f}M  vs v7 {st.mean(rel):+6.1%} (sd {st.pstdev(rel):.1%})"
              f"  preempt {st.mean(r['pre'] for r in rs):6.1f}  outputs {st.mean(r['outputs'] for r in rs):5.1f}", flush=True)
    if label.startswith("REAL"):
        pc = res["v7.2 prefix align G12 hit .97 +4%"]
        for name in ("TB, overhead 0%", "TB, overhead 2%", "TB, overhead 5%"):
            g = res[name] * 100
            inc = ((1 + res[name]) / (1 + pc) - 1) * 100
            print(f"   {name:36s} pts vs v7 {g * LO:+.2f}..{g * HI:+.2f} (central {g * MID:+.2f}); "
                  f"vs v7.2 {inc:+.1f}% tokens -> {inc * LO:+.2f}..{inc * HI:+.2f} (central {inc * MID:+.2f})")
el2.TR[:] = FULL
