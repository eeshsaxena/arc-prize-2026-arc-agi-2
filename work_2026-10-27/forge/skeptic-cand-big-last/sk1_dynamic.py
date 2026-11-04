#!/usr/bin/env python3
"""Skeptic check for lever cand-big-last (bm8 rule B inside the 1-2-vote tier).

The ro12 walk is a static token walk with a 0.5-value sweep of the next 12 outputs. Here the same eval2 half-queue
(ro4_sim.build_queue: real 61K outcomes where traced, IMP-45K otherwise) is run through tb3's DYNAMIC engine model of
v7's Qwen phase (C 24, cap_time, admit margin, sweep margin, prefill stalls), two halves per run, with REAL cut
outcomes from the replays (24.5K..55K / 32K / 45K) instead of a flat 0.5 factor.

Orders compared with common random numbers: v7, B (big >= 600 last inside the cand tier), V0WL, B+V0WL (= r1).
Engine speeds: 0.88 / 1.0 (tb3 calibration) / 1.12 (~v7.2 prefix caching) / with pc=True.
Output: w-solves per half and public points (x 0.607, ro4 PTS) vs v7, and vs V0WL for the B increment inside r1."""
import os, sys, json, random, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__))
RO = os.path.join(HERE, '..', 'routing-order')
TB = os.path.join(HERE, '..', 'time-budget')
sys.path.insert(0, RO); sys.path.insert(0, TB)
os.environ['BM4_QUIET'] = '1'
import ro4_sim as S
import tb3_qwen_phase_sim as E   # engine constants only (CAP, ANS, SWA, pf)

T = {r['key']: r for r in json.load(open(os.path.join(RO, 'ro1_table.json')))}
CAP, ANS, SWA = E.CAP, E.ANS, E.SWA


def cut_ok(r, cut):
    """correct if the 61K trace is cut at `cut` thinking tokens and force-committed (real replays)."""
    q = r['q61']
    if q['mode'] == 'natural' and q['s1'] <= cut:
        return bool(q['correct'])
    if cut >= CAP:
        return bool(q['correct'])
    reps = sorted((int(b), v['correct']) for b, v in q.get('rep', {}).items())
    lower = [c for b, c in reps if b <= cut]
    if lower:
        return bool(lower[-1])
    return False   # below the smallest replay (24.5K / 32K): tb3 pf would give 0.04-0.07; count 0 (conservative both ways)


def make_profile(it, rng):
    r = T[it['k']]
    pr = dict(k=it['k'], P=int(it['ptok']) + 60, w=it['w'], v=it['v'], val_sign=1.0, A=900)
    neg = it['v'] > 0 and it['v'] < 3 and r['nv'] == 'solved'
    if neg:   # NVARC a2-only solve: Qwen wrong loses it (ro4 rule); right keeps it -> value -w * (1 - ok)
        pr['neg'] = bool(it['a2_only'])
    if it['src'] == 'real61':
        q = r['q61']
        pr['real'] = True
        pr['L'] = q['s1'] if q['mode'] == 'natural' else 10 ** 9
        pr['A'] = max(300, int(q.get('s2') or 900))
    else:   # imputed: draw natural / correct / length
        pr['real'] = False
        nat = rng.random() < it['pn']
        pr['L'] = int(min(CAP - 1, it['tok'] * 0.8)) if nat else 10 ** 9
        pr['okfull'] = rng.random() < it['p']
    return pr


def outcome(pr, cut, natural):
    if pr['real']:
        ok = cut_ok(T[pr['k']], cut)
    else:
        ok = pr['okfull'] if (natural or cut >= CAP) else (pr['okfull'] and random.random() < 0.3)
    if 'neg' in pr:
        return -pr['w'] * (0.0 if ok else 1.0) if pr['neg'] else 0.0
    return pr['w'] * ok


def run(queue_items, key, seed, handoff=8.5, end=700.0, sweep_m=12.0, admit_m=20.0, factor=0.85, pc=False,
        pc_tail=1500, conc=24, speed=1.0, dt=5.0, decode_share=0.10, prate=1500.0, speed0=0.93, tsw=420):
    rng = random.Random(seed)
    random.seed(seed + 99991)
    halves = []
    for h in range(2):
        for it in queue_items:
            p = make_profile(it, rng); p['key'] = key(it); p['h'] = h
            halves.append(p)
    queue = sorted(halves, key=lambda x: (x['key'], x['h']))
    nq = len(queue)
    t = (tsw + handoff) * 60.0; Eend = end * 60.0; SW = Eend - sweep_m * 60; AD = SW - admit_m * 60; SDL = Eend - 90
    speed *= speed0
    qi = 0; seqs = []; pre = []; rate = 15.0; gain = 0.0; swept = False; adm = 0; cutn = 0
    while True:
        while qi < nq and len(seqs) < conc and t < AD:
            capt = int(max(0, SW - t - 60) * rate * factor)
            pr = queue[qi]; qi += 1; adm += 1
            cap = max(512, min(CAP, 81920 - pr['P'] - ANS - 200, capt))
            s = dict(pr, cap=cap, tok=0, ph='pre1', t0=t, need=0)
            seqs.append(s); pre.append([s, pr['P']])
        if t >= SW and not swept:
            swept = True
            for s in seqs:
                if s['ph'] in ('dec', 'pre1', 'pre2', 'ans'):
                    s['ph'] = 'swpre'; s['cut'] = s['tok']
                    pre[:] = [x for x in pre if x[0] is not s]
                    if s['tok'] < 60:
                        s['ph'] = 'gone'; continue
                    pre.append([s, (pc_tail if pc else s['P'] + s['tok'])])
                    s['need'] = min(SWA, s['A'])
            seqs[:] = [s for s in seqs if s['ph'] != 'gone']
        if swept and (not seqs or t >= SDL):
            break
        if not seqs and qi >= nq:
            break
        budget = prate * dt
        pend = sum(x[1] for x in pre)
        busy = min(1.0, pend / budget) if budget else 0
        used = budget
        while pre and used > 0:
            x = pre[0]; d = min(x[1], used); x[1] -= d; used -= d
            if x[1] <= 0:
                pre.pop(0); s = x[0]
                s['ph'] = {'pre1': 'dec', 'pre2': 'ans', 'swpre': 'swans'}[s['ph']]
        dec = [s for s in seqs if s['ph'] in ('dec', 'ans', 'swans')]
        C = len(dec)
        if C:
            ctx = sum(s['P'] + s['tok'] for s in dec) / C / 1000
            R = max(60.0, 556 - 4.3 * ctx) * (C / 24) ** 0.8 * speed
            R *= (1 - (1 - decode_share) * busy)
            per = R * dt / C
            for s in dec:
                if s['ph'] == 'dec':
                    lim = min(s['L'], s['cap'])
                    s['tok'] = min(lim, s['tok'] + per)
                    if s['tok'] >= lim:
                        el = t + dt - s['t0']
                        if s['tok'] > 2000 and el > 60:
                            rate = 0.8 * rate + 0.2 * (s['tok'] / el)
                        if s['L'] <= s['cap']:
                            s['ph'] = 'done'; gain += outcome(s, s['L'], True)
                        else:
                            s['ph'] = 'pre2'
                            pre.append([s, (pc_tail if pc else s['P'] + s['tok'])])
                            s['need'] = min(ANS, s['A'])
                elif s['ph'] in ('ans', 'swans'):
                    s['need'] -= per
                    if s['need'] <= 0:
                        cut = s.get('cut', s['tok'])
                        if s['ph'] == 'swans':
                            cutn += 1
                        gain += outcome(s, cut, False); s['ph'] = 'done'
            seqs[:] = [s for s in seqs if s['ph'] != 'done']
        t += dt
    return gain / 2.0, adm / 2.0, cutn / 2.0   # per half


long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
ORD = {
    'v7': lambda x: (x['v'] == 0, x['v'], x['ptok']),
    'B': lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'], x['ptok']),
    'V0WL': lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
    'B+V0WL': lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
}

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    q = S.build_queue()
    out = []
    pr = lambda s: (print(s, flush=True), out.append(s))
    cand = sorted([it for it in q if it['v'] > 0], key=ORD['v7'])
    pr(f'cand tier per half {len(cand)}; big (>= 600 expected cells) {sum(it["cells"] >= 600 for it in cand)}')
    for i, it in enumerate(cand):
        r = T[it['k']]
        pos_b = sorted([x for x in q if x['v'] > 0], key=ORD['B']).index(it)
        tag = 'BIG' if it['cells'] >= 600 else '   '
        pr(f'  v7 {i:2d} B {pos_b:2d} {tag} {it["k"]:11s} v{it["v"]} w {it["w"]:.2f} cells {it["cells"]:6.0f} '
           f'{r["shape_kind"]:13s} ptok {it["ptok"]:6d} src {it["src"]:12s} p {it["p"]:.2f} tok {it["tok"] / 1e3:5.1f}K '
           f'nv {it["nv"]:8s} val {it["val"]:+.2f}')
    for label, kw in (('speed x0.88', dict(speed=0.88)), ('speed x1.00 (tb3 calib)', dict(speed=1.0)),
                      ('speed x1.12', dict(speed=1.12)), ('pc=True (v7.2)', dict(pc=True)),
                      ('speed x0.88 sweep 6 admit 10', dict(speed=0.88, sweep_m=6, admit_m=10))):
        res = {name: [run(q, key, s, **kw) for s in range(N)] for name, key in ORD.items()}
        g = {n: [r[0] for r in v] for n, v in res.items()}
        base = g['v7']
        line = f'{label:30s} v7 {st.mean(base):5.2f} w (adm {st.mean(r[1] for r in res["v7"]):4.1f}/half, cut {st.mean(r[2] for r in res["v7"]):3.1f})'
        for n in ('B', 'V0WL', 'B+V0WL'):
            d = [a - b for a, b in zip(g[n], base)]
            line += f' | {n} {S.PTS * st.mean(d):+.2f} pts (+-{S.PTS * st.pstdev(d) / len(d) ** .5:.2f})'
        d = [a - b for a, b in zip(g['B+V0WL'], g['V0WL'])]
        line += f' | B inside r1 {S.PTS * st.mean(d):+.2f} (+-{S.PTS * st.pstdev(d) / len(d) ** .5:.2f})'
        pr(line)
    open(os.path.join(HERE, 'sk1_dynamic_output.txt'), 'w').write('\n'.join(out))
