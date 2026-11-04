"""Validate engine_sim's preemption/admission model against the one real long-context Kaggle run we have logs for:
EXP-T (ThinkingCap FP8, v7 server flags, C=24, pool 1,219,399, the 48 G2c outputs at cap 61,440, two waves).
Observed (exp_t_kaggle/out/expt/vllm_server.log): first engine window 05:50:13, last 08:25:04 = 154.9 min;
KV max 100%; 229 of 930 10-s windows had Waiting>0 with Running<24 (KV-blocked, incl. ~13 start-up ramp windows).
We replay the exact 48 ThinkingCap traces (prompt, stage-1 tokens, forced/natural) in g2c_targets.json order."""
import json, sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/skeptic-int4-awq-c32')
import engine_sim as E

P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
T = {json.loads(l)['key']: json.loads(l) for l in open(P + 'exp_t_kaggle/out/expt/g2c_traces_T.jsonl', encoding='utf-8')}
keys = json.load(open(P + 'quant/kit/g2c_targets.json'))
q = [(T[k]['prompt_tokens'], T[k]['stage1_tokens'], T[k]['mode'] == 'forced', bool(T[k]['correct'])) for k in keys if k in T]
print('queue', len(q))

def replay(pool, C=24, a=73.9, c=0.56, k=69.4, g_ms=0.0, L=2.5, pre_rate=1742.0, chunk=2048, ans=1400, blocked_rule='vllm', ovh=0):
    queue = list(q)
    def new():
        p, s, f, ok = queue.pop(0)
        return {'p': p, 's': s, 'f': f, 'ok': ok, 'g': 0, 'ph': 'pre', 'need': p, 'ctx': 0, 'ans': 0, 'pre_done': 0}
    waiting = [new() for _ in range(min(C, len(queue)))]
    running = []; t = 0.0; ndone = 0; pre = 0; blocked_t = 0.0; win = 0.0; preempt = 0
    while ndone < len(q):
        used = sum(st['ctx'] + ovh for st in running)
        while waiting and len(running) < C:
            st = waiting[0]
            if used + ovh + min(st['need'], chunk) + 0.01 * pool > pool: break
            waiting.pop(0); running.append(st)
        dec = [st for st in running if st['ph'] in ('dec', 'ans')]; R = len(dec)
        budget = max(0, chunk - 3 * R); pw = 0
        for st in running:
            if st['ph'] in ('pre', 'cpre') and budget > 0:
                x = min(budget, st['need'] - st['pre_done']); st['pre_done'] += x; st['ctx'] += x; budget -= x; pw += x
                if st['pre_done'] >= st['need']: st['ph'] = 'dec' if st['ph'] == 'pre' else 'ans'
        kv = sum(st['ctx'] for st in running) / 1e6
        step = ((a - g_ms + c * R + k * kv) / 1000.0 if R else 0.0) + pw / pre_rate
        step = max(step, 0.01); t += step; pre += pw
        if waiting and len(running) < C: blocked_t += step
        for st in dec:
            st['ctx'] += L
            if st['ph'] == 'dec':
                st['g'] += L
                if st['g'] >= st['s']:
                    if st['f']: st['ph'] = 'cpre'; st['pre_done'] = 0; st['need'] = st['p'] + st['s']; st['ctx'] = 0
                    else:
                        running.remove(st); ndone += 1
                        if queue: waiting.append(new())
            else:
                st['ans'] += L
                if st['ans'] >= ans:
                    running.remove(st); ndone += 1
                    if queue: waiting.append(new())
        while sum(st['ctx'] + ovh for st in running) > pool and len(running) > 1:
            v = running.pop(); preempt += 1
            if v['ph'] in ('dec', 'pre'): v['ph'] = 'pre'; v['need'] = v['p'] + int(v['g'])
            else: v['ph'] = 'cpre'; v['need'] = v['p'] + v['s'] + int(v['ans']); v['ans'] = 0
            v['pre_done'] = 0; v['ctx'] = 0; waiting.insert(0, v)
    return t / 60, blocked_t / 10, preempt, pre / 1e6

for lab, kw in (('pooled fit', {}),
                ('pooled fit, prefill 1400/s', dict(pre_rate=1400)),
                ('pooled fit, per-seq pool overhead 4.8K (GDN state blocks)', dict(ovh=4800)),
                ('pooled fit, ovh 4.8K + prefill 1400/s', dict(ovh=4800, pre_rate=1400)),
                ('pooled fit, ovh 9.6K + prefill 1400/s', dict(ovh=9600, pre_rate=1400)),
                ('EXP-T fit, ovh 4.8K + prefill 1400/s', dict(a=76.7, c=0.81, k=62.6, ovh=4800, pre_rate=1400))):
    for pool in (1219399, 1.48e6):
        m, bw, pe, pm = replay(pool, **kw)
        print(f'{lab:58s} pool {pool/1e6:.2f}M: wall {m:6.1f} min (obs 154.9 @1.22M)  KV-blocked 10-s windows {bw:4.0f} (obs ~216)  preempt {pe:4d}  prefill {pm:.2f}M (obs logged 2.55M)')
