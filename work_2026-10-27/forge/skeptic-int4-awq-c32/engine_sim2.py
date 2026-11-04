"""engine_sim v2 (skeptic, lever int4-awq-c32). Same engine as engine_sim.py plus:
  * admission policy: 'chunk' (admit when the first chunk fits; thrash-prone, as vLLM v1 chunked prefill) or
    'full' (admit only when the whole prompt/recompute fits + 1% watermark; graceful, closest to the 10-07 C32 bench);
  * prefill engine rate default 1,400 tok/s (validate_expt.py: reproduces EXP-T's 154.9-min wall to -1.6%; the v7
    commit-log figure 1,742 tok/s was measured at shorter contexts);
  * bench mode to reproduce the 10-07 rental point: FP8 C32 at 32K pad = 342.7 tok/s vs C24 400.1 (-14%, running 27.6).
Outputs: completed outputs, generated tokens, preemptions over v7's ~248 decode minutes, 12 seeds of the routed queue."""
import json, random, statistics

P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
TR = [(r['prompt_tokens'], r['stage1_tokens'], r['mode'] == 'forced', bool(r['correct'])) for r in rows]

def engine(C, pool, src, a=73.9, c=0.56, k=69.4, g_ms=0.0, L=2.5, pre_rate=1400.0, minutes=248.0, chunk=2048,
           ans=1400, admit='full', ovh=0, bench=False):
    def new():
        p, s, f, ok = src()
        return {'p': p, 's': s, 'f': f, 'ok': ok, 'g': 0, 'ph': 'pre', 'need': p, 'ctx': 0, 'ans': 0, 'pre_done': 0}
    waiting = [new() for _ in range(C)]
    running = []; t = 0.0; T = minutes * 60
    done = []; preempt = 0; gen = 0.0; pre = 0; run_time = 0.0; kv_time = 0.0
    while t < T:
        used = sum(st['ctx'] + ovh for st in running)
        while waiting and len(running) < C:
            st = waiting[0]
            want = (st['need'] - st['pre_done']) if admit == 'full' else min(st['need'], chunk)
            if used + ovh + want + 0.01 * pool > pool:
                break
            waiting.pop(0); running.append(st); used += ovh + (want if admit == 'full' else 0)
        dec = [st for st in running if st['ph'] in ('dec', 'ans')]; R = len(dec)
        budget = max(0, chunk - 3 * R); pw = 0
        for st in running:
            if st['ph'] in ('pre', 'cpre') and budget > 0:
                x = min(budget, st['need'] - st['pre_done']); st['pre_done'] += x; st['ctx'] += x; budget -= x; pw += x
                if st['pre_done'] >= st['need']:
                    st['ph'] = 'dec' if st['ph'] == 'pre' else 'ans'
        kv = sum(st['ctx'] for st in running)
        step = ((a - g_ms + c * R + k * kv / 1e6) / 1000.0 if R else 0.0) + pw / pre_rate
        step = max(step, 0.005); t += step; pre += pw
        if bench and t > 240:
            run_time += step * len(running); kv_time += step * kv
        for st in dec:
            st['ctx'] += L
            if bench and t > 240: gen += L
            elif not bench: gen += L
            if st['ph'] == 'dec':
                st['g'] += L
                if st['g'] >= st['s']:
                    if st['f']:
                        st['ph'] = 'cpre'; st['pre_done'] = 0; st['need'] = st['p'] + st['s']; st['ctx'] = 0
                    else:
                        done.append(st); running.remove(st); waiting.append(new())
            else:
                st['ans'] += L
                if st['ans'] >= ans:
                    done.append(st); running.remove(st); waiting.append(new())
        while sum(st['ctx'] + ovh for st in running) > pool and len(running) > 1:
            v = running.pop(); preempt += 1
            if v['ph'] in ('dec', 'pre'):
                v['ph'] = 'pre'; v['need'] = v['p'] + int(v['g'])
            else:
                v['ph'] = 'cpre'; v['need'] = v['p'] + v['s'] + int(v['ans']); v['ans'] = 0
            v['pre_done'] = 0; v['ctx'] = 0; waiting.insert(0, v)
    out = {'done': len(done), 'solves': sum(d['ok'] for d in done), 'gen_M': gen / 1e6, 'pre_M': pre / 1e6,
           'preempt': preempt}
    if bench:
        w = t - 240
        out.update(tok_s=gen / w, running=run_time / w, kv=kv_time / w / pool)
    return out

def v7(cfg, seeds=range(12)):
    rs = []
    for s in seeds:
        rnd = random.Random(s)
        rs.append(engine(src=lambda: rnd.choice(TR), **cfg))
    return {k: statistics.mean(r[k] for r in rs) for k in rs[0]}

def bench(C, pool, **kw):
    """10-07 rental P-point: prompt = 32K pad + task prompt (~1-10K), max_tokens 8192 (all natural, refill)."""
    rnd = random.Random(1)
    src = lambda: (32000 + rnd.choice(TR)[0], 8192, False, False)
    return engine(C, pool, src, minutes=12.0, bench=True, **kw)

if __name__ == '__main__':
    FP8 = 1231485
    print('== bench check vs 10-07 rental (FP8 C24 400.1 tok/s KV .83 run 23.8; C32 342.7 KV .93 run 27.6 => C32/C24 0.857)')
    for adm in ('full', 'chunk'):
        b24 = bench(24, FP8, admit=adm); b32 = bench(32, FP8, admit=adm)
        print(f"  admit={adm:5s} C24 {b24['tok_s']:.0f} tok/s KV {b24['kv']:.2f} run {b24['running']:.1f} | C32 {b32['tok_s']:.0f} KV {b32['kv']:.2f} run {b32['running']:.1f}"
              f"  preempt {b32['preempt']}  ratio {b32['tok_s']/b24['tok_s']:.3f}")
        i32 = bench(32, 1.48e6, admit=adm, g_ms=6.0)
        print(f"     INT4 1.48M g6 C32 bench {i32['tok_s']:.0f} tok/s KV {i32['kv']:.2f} run {i32['running']:.1f} -> vs FP8 C24 {i32['tok_s']/b24['tok_s']:.3f}")
    print()
    for adm in ('full', 'chunk'):
        print(f'== v7 Qwen phase, 248 decode min, admit={adm}, prefill 1,400 tok/s, 12 seeds')
        base = None
        for name, cfg in (
            ('v7 FP8 C24 (baseline)', dict(C=24, pool=FP8)),
            ('FP8 C26', dict(C=26, pool=FP8)),
            ('FP8 C28', dict(C=28, pool=FP8)),
            ('INT4 C24 1.48M g6', dict(C=24, pool=1.48e6, g_ms=6.0)),
            ('INT4 C28 1.48M g5', dict(C=28, pool=1.48e6, g_ms=5.0)),
            ('INT4 C32 1.48M g0', dict(C=32, pool=1.48e6)),
            ('INT4 C32 1.48M g4', dict(C=32, pool=1.48e6, g_ms=4.0)),
            ('INT4 C32 1.48M g8', dict(C=32, pool=1.48e6, g_ms=8.0)),
            ('INT4 C32 1.52M g8 (lever best)', dict(C=32, pool=1.52e6, g_ms=8.0)),
            ('INT4 C32 1.40M g4 (gate floor)', dict(C=32, pool=1.40e6, g_ms=4.0)),
            ('INT4 C32 1.48M g4 prefill x0.85', dict(C=32, pool=1.48e6, g_ms=4.0, pre_rate=1400 * 0.85)),
            ('INT4 C32 1.48M g4 accept -4%', dict(C=32, pool=1.48e6, g_ms=4.0, L=2.4)),
            ('INT4 C24 1.48M g6 accept -4% prefill x0.85', dict(C=24, pool=1.48e6, g_ms=6.0, L=2.4, pre_rate=1400 * 0.85)),
        ):
            cfg = dict(cfg, admit=adm)
            r = v7(cfg)
            if base is None: base = r
            print(f"  {name:44s} done {r['done']:5.1f} ({r['done']/base['done']-1:+6.1%})  solves@eval2 {r['solves']:5.1f} "
                  f"({r['solves']/base['solves']-1:+6.1%})  gen {r['gen_M']:.2f}M ({r['gen_M']/base['gen_M']-1:+6.1%})  "
                  f"prefill {r['pre_M']:.2f}M  preempt {r['preempt']:6.1f}")
