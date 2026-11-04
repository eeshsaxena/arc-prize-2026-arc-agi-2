"""engine-layout EL9: what EXP-P's short-cap bench (stage-1 cap 12,288, answer 2,048) predicts for the real caps
(61,440 / 6,144). Same EL2 engine sim, prefix caching (align, G12, hit 0.97 per EL8: re-tokenization is stable) vs v7,
at both caps; also the G9 counterfactual to isolate align's KV cost. Read-only inputs."""
import statistics as st, el2_kv_pressure_sim as m
FULL = list(m.TR)
def capped(tr, cap, ans):
    out = []
    for P, s1, f, s2 in tr:
        if s1 > cap or f:
            out.append((P, min(s1, cap), True, min(max(s2, 300), ans)))
        else:
            out.append((P, s1, False, 0))
    return out
seeds = range(30)
for name, tr, T in (("bench caps 12,288/2,048 (EXP-P)", capped(FULL, 12288, 2048), 280.0), ("real caps 61,440/6,144 (v7)", FULL, 280.0)):
    m.TR[:] = tr
    base = [m.run(s, kappa=0.782, T_min=T) for s in seeds]
    print(f"== {name}: v7 {st.mean(r['tps'] for r in base):5.1f} tok/s, preempt {st.mean(r['pre'] for r in base):5.1f}")
    for vn, kw in (("prefix align G12 hit .97", dict(prefix=True, G=12, hit=0.97)),
                   ("prefix align G12 hit .97 + 4% no-async", dict(prefix=True, G=12, hit=0.97, step_penalty=0.04)),
                   ("prefix G9 counterfactual hit .97", dict(prefix=True, G=9, hit=0.97))):
        res = [m.run(s, kappa=0.782, T_min=T, **kw) for s in seeds]
        rel = [x["gen"] / y["gen"] - 1 for x, y in zip(res, base)]
        orel = [x["outputs"] / max(1, y["outputs"]) - 1 for x, y in zip(res, base)]
        print(f"   {vn:40s} gen tok {st.mean(rel):+6.1%} (sd {st.pstdev(rel):4.1%})  outputs {st.mean(orel):+6.1%}  preempt {st.mean(r['pre'] for r in res):5.1f}")
m.TR[:] = FULL
