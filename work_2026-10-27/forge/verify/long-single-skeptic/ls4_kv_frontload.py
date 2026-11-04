#!/usr/bin/env python3
"""Skeptic of lever 'long-single-test-first', step 4: does front-loading the ~10 long-prompt outputs (5 per half) into
the FIRST WAVE cost engine throughput (KV pool / synchronized growth / prefill)? Re-uses engine-layout EL2's
vLLM-V1-like KV-pool simulator (forge/engine-layout/el2_kv_pressure_sim.py, read-only; its run() source is loaded and
given a 'front' hook) and compares, on paired seeds:
  A  10 long traces admitted first (r2),
  B  the same 10 long traces placed at admissions 60-69 (late, about where r1 puts them),
  C  interleaved: every 3rd admission from the start (the lever's own mitigation).
Long traces = the eval2 long group's realized/representative samples (prompt, stage1, forced, stage2):
  0934a4d8 14,153 forced 61.4K; 7c66cb00 15,522 natural 31.5K; b99e7126 18,056 natural 22.1K;
  9aaea919 19,302 natural 21.4K; 981571dc 24,774 forced 53.0K (stage2 = G2c forced mean).
Output: generated tokens over the 280-min phase relative to B. Writes ls4_kv_frontload_output.txt."""
import os, sys, json, statistics as st, types
HERE = os.path.dirname(os.path.abspath(__file__))
EL = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/engine-layout/el2_kv_pressure_sim.py'
src = open(EL).read().split('if __name__ == "__main__":')[0]
src = src.replace('order = [rng.randrange(len(TR)) for _ in range(400)]',
                  'order = [rng.randrange(N_BASE) for _ in range(400)]\n    order = FRONT_FN(order)')
M = types.ModuleType('el2x')
exec(compile(src, 'el2x', 'exec'), M.__dict__)
G2C_B = json.load(open('C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold_rental/kit/g2c_baseline_per_output.json'))['outputs']
s2f = st.mean(v['stage2'] for v in G2C_B.values() if v['mode'] == 'forced')
LONG = [(14153, 61440, True, int(s2f)), (15522, 31520, False, 0), (18056, 22072, False, 0),
        (19302, 21354, False, 0), (24774, 52986, True, int(s2f))]
M.N_BASE = len(M.TR)
base_idx = len(M.TR)
M.TR.extend(LONG)
L10 = [base_idx + i for i in range(5)] * 2
out = []
pr = lambda s='': (print(s), out.append(s))


def place(mode):
    def f(order):
        o = list(order)
        if mode == 'A':
            return L10 + o
        if mode == 'B':
            return o[:60] + L10 + o[60:]
        if mode == 'C':
            res, li = [], 0
            for i, x in enumerate(o):
                if i % 3 == 0 and li < len(L10):
                    res.append(L10[li]); li += 1
                res.append(x)
            return res
        return o
    return f


# kappa calibration as in EL2 main (v7 baseline ~355 tok/s)
M.FRONT_FN = place('none')
k = 1.0
for _ in range(3):
    tps = st.mean(M.run(s, kappa=k)['tps'] for s in range(6))
    k *= tps / 355.0
seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
res = {}
for mode in ('B', 'A', 'C'):
    M.FRONT_FN = place(mode)
    res[mode] = [M.run(s, kappa=k) for s in seeds]
for mode in ('A', 'C'):
    rel = [a['gen'] / b['gen'] - 1 for a, b in zip(res[mode], res['B'])]
    pr(f'{mode} vs B (late): generated tokens {st.mean(rel):+.2%} (paired sd {st.pstdev(rel):.2%}); preempt '
       f'{st.mean(r["pre"] for r in res[mode]):.1f} vs {st.mean(r["pre"] for r in res["B"]):.1f}; recompute '
       f'{st.mean(r["recompute"] for r in res[mode]) / 1e3:.0f}K vs {st.mean(r["recompute"] for r in res["B"]) / 1e3:.0f}K')
pr(f'(kappa {k:.3f}; B mean {st.mean(r["tps"] for r in res["B"]):.1f} tok/s; points: 1% of Qwen tokens ~ '
   f'0.01 x 2.74M x ~4-5 w-solves/1M x 0.607 ~ 0.07-0.08 pts per half-pair, from ro7 marginal values)')
open(os.path.join(HERE, 'ls4_kv_frontload_output.txt'), 'w').write('\n'.join(out))
