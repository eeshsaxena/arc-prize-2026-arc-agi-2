"""skeptic (expp-real-cap-readout): three checks on the lever's readout rule and its 'decisive' real-cap A/B, using
the engine-layout lens's OWN engine sim (forge/engine-layout/el2_kv_pressure_sim.py, read-only; a modified copy is
exec'd in memory with two extra counters: a (t, gen, stage-2 done) time series).

 A. The proposed decisive arm pair: real caps 61,440/6,144, C24, cold start, --warmup 0 --window 3000.
    How many forced commits (the only requests prefix caching speeds up) even complete inside the window?
 B. A real-cap A/B that does see steady state: warm-up 70 min, window 120 min; unpaired seeds (sampling at T=0.6
    changes every trace between arms) -> sd of the ON/OFF ratio and P(ship at >= +8%) for the sim's true effect.
 C. bench -> real mapping when the bench under-delivers because of a larger step penalty (no-async etc.) or a
    lower hit fraction: is the '0.3-0.35x multiplicative' rule right in the band where it would change the decision?
"""
import os, statistics as st, sys
EL = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/engine-layout/"
sys.path.insert(0, EL)
src = open(EL + "el2_kv_pressure_sim.py").read()
src = src.replace('if __name__ == "__main__":', 'if False:')
src = src.replace("    adm_counter = 0\n", "    adm_counter = 0\n    ts = []\n    s2_done = 0\n", 1)
src = src.replace("        gen_total += dec_tokens\n", "        gen_total += dec_tokens\n        ts.append((t, gen_total, s2_done))\n", 1)
src = src.replace("                    outputs += 1\n", "                    outputs += 1\n                    if r.stage == 2:\n                        s2_done += 1\n", 1)
src = src.replace("return dict(gen=gen_total, tps=gen_total / T, pre=n_pre, recompute=recompute, outputs=outputs)",
                  "return dict(gen=gen_total, tps=gen_total / T, pre=n_pre, recompute=recompute, outputs=outputs, ts=ts)")
assert src.count("ts.append") == 1 and src.count("s2_done += 1") == 1
ns = {"__name__": "el2_copy", "__file__": EL + "el2_kv_pressure_sim.py"}
exec(compile(src, "el2_copy", "exec"), ns)
run, TR = ns["run"], ns["TR"]
FULL = list(TR)
K = 0.782   # el9's Kaggle-speed kappa


def capped(tr, cap, ans):
    out = []
    for P, s1, f, s2 in tr:
        if s1 > cap or f:
            out.append((P, min(s1, cap), True, min(max(s2, 300), ans)))
        else:
            out.append((P, s1, False, 0))
    return out


def window(res, w0, w1):
    ts = res["ts"]
    a = next((x for x in ts if x[0] >= w0), ts[-1])
    b = next((x for x in reversed(ts) if x[0] <= w1), ts[-1])
    return (b[1] - a[1]) / max(1.0, b[0] - a[0]), b[2] - a[2]


OFF = dict()
ON = dict(prefix=True, G=12, hit=0.97, step_penalty=0.04)
ON0 = dict(prefix=True, G=12, hit=0.97)
seeds = range(30)

print("A. proposed decisive arms: real caps 61,440/6,144, cold, warmup 0, window 3000 s (C24)")
TR[:] = FULL
for name, kw in (("OFF (v7)", OFF), ("ON align+4% no-async", ON), ("ON align, no penalty", ON0)):
    rs = [run(s, kappa=K, T_min=52.0, **kw) for s in seeds]
    w = [window(r, 0, 3000) for r in rs]
    print(f"   {name:24s} gen {st.mean(x[0] for x in w):6.1f} tok/s  forced commits done in window {st.mean(x[1] for x in w):4.1f}"
          f"  (max {max(x[1] for x in w)})  preempt {st.mean(r['pre'] for r in rs):5.1f}")
offA = [window(run(s, kappa=K, T_min=52.0), 0, 3000)[0] for s in seeds]
onA = [window(run(s, kappa=K, T_min=52.0, **ON), 0, 3000)[0] for s in seeds]
rel = [a / b - 1 for a, b in zip(onA, offA)]
print(f"   paired ON/OFF gen tok/s {st.mean(rel):+.1%} (sd {st.pstdev(rel):.1%}); P(ON >= +8%) = {sum(x >= .08 for x in rel) / len(rel):.2f}")
first_fc = []
for s in seeds:
    r = run(s, kappa=K, T_min=90.0)
    first_fc.append(next((x[0] for x in r["ts"] if x[2] >= 1), None))
print(f"   time of the first completed forced commit, OFF arm: median {st.median(first_fc) / 60:.1f} min,"
      f" min {min(first_fc) / 60:.1f} min")

print("\nB. a real-cap A/B that reaches steady state: warmup 70 min, window 120 min, unpaired seeds")
TR[:] = FULL
offB = [window(run(s, kappa=K, T_min=191.0), 4200, 11400) for s in range(100, 130)]
onB = [window(run(s, kappa=K, T_min=191.0, **ON), 4200, 11400) for s in range(200, 230)]
offm = st.mean(x[0] for x in offB)
relB = [x[0] / offm - 1 for x in onB]
print(f"   OFF {offm:6.1f} tok/s (sd {st.pstdev(x[0] for x in offB) / offm:.1%}), forced commits in window {st.mean(x[1] for x in offB):4.1f}")
print(f"   ON  {st.mean(x[0] for x in onB):6.1f} tok/s (sd {st.pstdev(x[0] for x in onB) / offm:.1%}), forced commits in window {st.mean(x[1] for x in onB):4.1f}")
pairs = [onB[i][0] / offB[i][0] - 1 for i in range(30)]
print(f"   single ON/OFF pair ratio: mean {st.mean(pairs):+.1%}, sd {st.pstdev(pairs):.1%}; P(read >= +8%) {sum(p >= .08 for p in pairs) / 30:.2f};"
      f" P(read < 0) {sum(p < 0 for p in pairs) / 30:.2f}")
print(f"   Kaggle cost: 2 arms x (7 min load + 70 + 120 min) = {2 * (7 + 70 + 120) / 60:.1f} h (+ an OFF_2 drift arm = {3 * 197 / 60:.1f} h)")

print("\nC. bench (12,288/2,048, warmup 600 s, window 1,500 s) vs real-cap full run (280 min), same knobs")
rows = []
for pen in (0.04, 0.10, 0.20, 0.30):
    for hit in (0.97, 0.6, 0.3):
        kw = dict(prefix=True, G=12, hit=hit, step_penalty=pen)
        TR[:] = capped(FULL, 12288, 2048)
        bo = [window(run(s, kappa=K, T_min=35.0), 600, 2100)[0] for s in range(12)]
        bn = [window(run(s, kappa=K, T_min=35.0, **kw), 600, 2100)[0] for s in range(12)]
        bench = st.mean(a / b - 1 for a, b in zip(bn, bo))
        TR[:] = FULL
        ro = [run(s, kappa=K, T_min=280.0)["gen"] for s in range(12)]
        rn = [run(s, kappa=K, T_min=280.0, **kw)["gen"] for s in range(12)]
        real = st.mean(a / b - 1 for a, b in zip(rn, ro))
        rows.append((pen, hit, bench, real))
        print(f"   penalty {pen:4.2f} hit {hit:4.2f}: bench {bench:+6.1%}  real {real:+6.1%}  real/bench {real / bench if bench else float('nan'):+5.2f}"
              f"  lens rule (0.3-0.35x) says {0.3 * bench:+5.1%}..{0.35 * bench:+5.1%}")
TR[:] = FULL
