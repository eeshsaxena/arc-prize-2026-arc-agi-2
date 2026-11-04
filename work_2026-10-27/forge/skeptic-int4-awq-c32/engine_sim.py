"""Skeptic sim for lever int4-awq-c32: v7's Qwen phase on 4xL4 as a step-level engine simulation.

What it adds over forge/outside-in/kv_demand_sim.py:
  * a decode step-time model FITTED ON OUR KAGGLE LOGS (step_fit_output.txt: step = 73.9 + 0.56*R + 69.4*KV[M tok] ms,
    pooled FP8 TP4 MTP2 windows; EXP-T alone gives 76.7 + 0.81*R + 62.6*KV) instead of QUANT_PLAN 3.3's 2-point fit;
  * the SYNCHRONISED first wave (all C streams start together, as in v7 and in the EXP-T log, which hit 100% KV);
  * vLLM-like admission + preemption (last-admitted running stream is preempted; on resume it recomputes prompt+generated);
  * v7's forced commit as a new request: re-prefill prompt+trace, then an answer; prefill cost from the v7 commit log
    (gen 515 -> 121 tok/s while prefilling 1,335 tok/s => ~1,742 prefill tok/s of engine time);
  * deadline: ~248 decode minutes (270-min phase - ~10 min server start - 12 min sweep margin); in-flight work at the end
    is counted separately (it gets force-committed by the sweep at a low solve rate).
Traces: the 104 real 61,440-cap traces (MEAS-1 holdout 56 + G2c 48): prompt_tokens, stage1_tokens, mode, correct.
INT4 knobs: pool, GEMM saving g_ms per step (bandwidth arithmetic: 6.09 -> ~3.5 GB/GPU for g32 asym => <= ~9.6 ms at C24,
less at C32 where Marlin W4A16 goes compute-bound), prefill-rate factor, MTP acceptance factor.
Prints outputs completed, expected eval2 solves at the traces' own correctness, generated tokens, preemptions."""
import json, random, statistics, sys

P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
TR = [(r['prompt_tokens'], r['stage1_tokens'], r['mode'] == 'forced', bool(r['correct'])) for r in rows]
ANS = 1400          # forced-commit answer tokens (G2c forced stage2 mean 1,807; holdout 1,036)

def run(C, pool, a=73.9, c=0.56, k=69.4, g_ms=0.0, L=2.5, pre_rate=1742.0, minutes=248.0, seed=0,
        prefix_cache=False, chunk=2048):
    rnd = random.Random(seed)
    order = [rnd.choice(TR) for _ in range(2000)]          # the routed queue (iid draws from the real traces)
    qi = 0
    def new():
        nonlocal qi
        p, s, f, ok = order[qi]; qi += 1
        return {'p': p, 's': s, 'f': f, 'ok': ok, 'g': 0, 'ph': 'pre', 'need': p, 'ctx': 0, 'ans': 0, 'pre_done': 0}
    waiting = [new() for _ in range(C)]                     # client keeps C requests in flight
    running = []
    t = 0.0; T = minutes * 60.0
    done = []; preempt = 0; gen_tokens = 0; pre_tokens = 0
    while t < T:
        # admission (FCFS, preempted streams sit at the front of `waiting`)
        used = sum(st['ctx'] for st in running)
        while waiting and len(running) < C:
            st = waiting[0]
            need = st['need']
            if used + min(need, chunk) + 0.01 * pool > pool:
                break
            waiting.pop(0); running.append(st); used += 0
        # one engine step: decode all decoding streams; spend up to `chunk - 3R` tokens on prefill (FCFS)
        dec = [st for st in running if st['ph'] in ('dec', 'ans')]
        R = len(dec)
        budget = max(0, chunk - 3 * R)
        pre_work = 0
        for st in running:
            if st['ph'] in ('pre', 'cpre') and budget > 0:
                x = min(budget, st['need'] - st['pre_done'])
                st['pre_done'] += x; st['ctx'] += x; budget -= x; pre_work += x
                if st['pre_done'] >= st['need']:
                    st['ph'] = 'dec' if st['ph'] == 'pre' else 'ans'
        kv = sum(st['ctx'] for st in running) / 1e6
        step = (a - g_ms + c * R + k * kv) / 1000.0 if R else 0.0
        step += pre_work / pre_rate
        if step <= 0:
            step = 0.01
        t += step; pre_tokens += pre_work
        for st in dec:
            st['ctx'] += L; gen_tokens += L
            if st['ph'] == 'dec':
                st['g'] += L
                if st['g'] >= st['s']:
                    if st['f']:   # forced commit = a new request re-sending prompt + trace (prefix cache would reuse it)
                        st['ph'] = 'cpre'; st['pre_done'] = 0
                        st['need'] = (st['p'] + st['s']) if not prefix_cache else 600
                        st['ctx'] = 0 if not prefix_cache else st['p'] + st['s']
                    else:
                        done.append(st); running.remove(st); waiting.append(new())
            else:
                st['ans'] += L
                if st['ans'] >= ANS:
                    done.append(st); running.remove(st); waiting.append(new())
        # preemption: if resident KV exceeds the pool, preempt the last-admitted running stream (recompute later)
        while sum(st['ctx'] for st in running) > pool and len(running) > 1:
            v = running.pop()
            preempt += 1
            if v['ph'] in ('dec', 'pre'):
                v['ph'] = 'pre'; v['need'] = v['p'] + int(v['g']); v['pre_done'] = 0
            else:
                v['ph'] = 'cpre'; v['need'] = v['p'] + v['s'] + int(v['ans']); v['pre_done'] = 0; v['ans'] = 0
            v['ctx'] = 0
            waiting.insert(0, v)
    inflight = len(running) + sum(1 for w in waiting if w['g'] > 0 or w['ph'] != 'pre')
    solves = sum(st['ok'] for st in done)
    return {'C': C, 'pool': pool, 'done': len(done), 'solves': solves, 'gen_M': gen_tokens / 1e6,
            'pre_M': pre_tokens / 1e6, 'preempt': preempt, 'inflight_end': inflight,
            'nat': sum(1 for d in done if not d['f'])}

def avg(cfg, seeds=range(12)):
    rs = [run(seed=s, **cfg) for s in seeds]
    out = {k: statistics.mean(r[k] for r in rs) for k in ('done', 'solves', 'gen_M', 'pre_M', 'preempt', 'inflight_end', 'nat')}
    return out

if __name__ == '__main__':
    FP8 = 1231485
    cfgs = [
        ('v7 FP8 C24 (baseline)', dict(C=24, pool=FP8)),
        ('FP8 C26', dict(C=26, pool=FP8)),
        ('FP8 C28', dict(C=28, pool=FP8)),
        ('FP8 C32', dict(C=32, pool=FP8)),
        ('INT4 C24 pool1.48M g6', dict(C=24, pool=1.48e6, g_ms=6.0)),
        ('INT4 C28 pool1.48M g5', dict(C=28, pool=1.48e6, g_ms=5.0)),
        ('INT4 C32 pool1.48M g0 (pool only)', dict(C=32, pool=1.48e6, g_ms=0.0)),
        ('INT4 C32 pool1.48M g4', dict(C=32, pool=1.48e6, g_ms=4.0)),
        ('INT4 C32 pool1.48M g8 (optimistic)', dict(C=32, pool=1.48e6, g_ms=8.0)),
        ('INT4 C32 pool1.52M g8 (lever best case)', dict(C=32, pool=1.52e6, g_ms=8.0)),
        ('INT4 C32 pool1.40M g4 (gate floor)', dict(C=32, pool=1.40e6, g_ms=4.0)),
        ('INT4 C32 1.48M g4 prefill x0.85', dict(C=32, pool=1.48e6, g_ms=4.0, pre_rate=1742 * 0.85)),
        ('INT4 C32 1.48M g4 MTP accept -4%', dict(C=32, pool=1.48e6, g_ms=4.0, L=2.4)),
        ('INT4 C32 1.48M g4, EXP-T fit (c=0.81,k=62.6,a=76.7)', dict(C=32, pool=1.48e6, g_ms=4.0, a=76.7, c=0.81, k=62.6)),
        ('FP8 C24, EXP-T fit', dict(C=24, pool=FP8, a=76.7, c=0.81, k=62.6)),
    ]
    base = None
    for name, cfg in cfgs:
        r = avg(cfg)
        if base is None: base = r
        print(f"{name:52s} done {r['done']:6.1f} ({r['done']/base['done']-1:+6.1%})  natural {r['nat']:5.1f}  "
              f"solves@eval2 {r['solves']:5.1f} ({r['solves']/base['solves']-1:+6.1%})  gen {r['gen_M']:.2f}M ({r['gen_M']/base['gen_M']-1:+6.1%})  "
              f"prefill {r['pre_M']:.2f}M  preempt {r['preempt']:5.1f}  in-flight@end {r['inflight_end']:4.1f}")
