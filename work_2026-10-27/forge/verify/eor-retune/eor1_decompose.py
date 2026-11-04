"""verify lens, lever 'eor-retune-under-prefix-cache' (sweep 12->6, admit 20->10, cap factor 0.85->1.0 under v7.2 PC).
Re-runs the time-budget lens's tb3 sim (forge/time-budget/tb3_qwen_phase_sim.py, imported unchanged for its data /
queue builder) with a COPY of its run() that adds:
  * solve decomposition: natural / forced-before-sweep / swept
  * k_miss: swept traces that were preempted / evicted at the sweep and need a FULL re-prefill (P + tok); the
    skeptic-sweep-margin sk3 cites EXP-T's log: Waiting 2-6 of 24 at 97-99 % KV near the end of a long run
  * pc_tail_sweep: uncached tail at the sweep (block size 1,600 per sk3 -> U(0,1600) mean 800 + FORCE_COMMIT)
  * pf_scale: multiply the forced/swept solve rate (24/343 = 7 % measured; swept commits have answer cap 3,072)
Paired (common random numbers) deltas EOR vs PC-only, N runs.  Run: python -I eor1_decompose.py [N]"""
import random, statistics as st, sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/time-budget')
import tb3_qwen_phase_sim as T

CAP, ANS, SWA = T.CAP, T.ANS, T.SWA


def run(seed, handoff=8.5, end=700.0, sweep_m=12.0, admit_m=20.0, factor=0.85, pc=True, pc_tail=1500,
        conc=24, speed=1.0, dt=5.0, decode_share=0.10, prate=1500.0, speed0=0.93, k_miss=0, pf_scale=1.0,
        pf_sweep_scale=1.0, sweep_tail=1500, tsw=420):
    rng = random.Random(seed)
    t = (tsw + handoff) * 60.0; E = end * 60.0; SW = E - sweep_m * 60; AD = SW - admit_m * 60; SDL = E - 90
    # identical queue draw to tb3 (consume the same rng stream as tb3.run with realq=True)
    for i in range(252):
        pr = dict(rng.choice(T.PROF))
        if pr['ok'] and rng.random() > (1.0 if i < 112 else 0.57):
            pass
    queue = T.real_queue(rng); nq = len(queue)
    speed *= speed0
    qi = 0; seqs = []; pre = []
    rate = 15.0
    src = dict(nat=0.0, forced=0.0, swept=0.0)
    n_swept = 0; lost = 0; adm_late = 0; late_val = 0.0
    swept = False
    while True:
        while qi < nq and len(seqs) < conc and t < AD:
            capt = int(max(0, SW - t - 60) * rate * factor)
            pr = queue[qi]; qi += 1
            cap = max(512, min(CAP, 81920 - pr['P'] - ANS - 200, capt))
            s = dict(pr, cap=cap, tok=0, ph='pre1', t0=t, need=0)
            seqs.append(s); pre.append([s, pr['P']])
        if t >= SW and not swept:
            swept = True
            cand = [s for s in seqs if s['ph'] in ('dec', 'pre1', 'pre2', 'ans') and s['tok'] >= 60]
            miss = set(id(s) for s in rng.sample(cand, min(k_miss, len(cand)))) if cand else set()
            for s in seqs:
                if s['ph'] in ('dec', 'pre1', 'pre2', 'ans'):
                    s['ph'] = 'swpre'; n_swept += 1; s['cut'] = s['tok']
                    pre[:] = [x for x in pre if x[0] is not s]
                    if s['tok'] < 60:
                        s['ph'] = 'gone'; continue
                    tok_pre = (s['P'] + s['tok']) if id(s) in miss else sweep_tail
                    pre.append([s, tok_pre]); s['need'] = min(SWA, s['A'])
            seqs[:] = [s for s in seqs if s['ph'] != 'gone']
        if swept and (not seqs or t >= SDL):
            lost += len(seqs); break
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
                            s['ph'] = 'done'; src['nat'] += s['ok']
                        else:
                            s['ph'] = 'pre2'
                            pre.append([s, (pc_tail if pc else s['P'] + s['tok'])]); s['need'] = min(ANS, s['A'])
                elif s['ph'] in ('ans', 'swans'):
                    s['need'] -= per
                    if s['need'] <= 0:
                        cut = s.get('cut', s['tok'])
                        v = T.pf(cut) * s['mult'] * pf_scale
                        if s['ph'] == 'swans':
                            src['swept'] += v * pf_sweep_scale
                        else:
                            src['forced'] += v
                        s['ph'] = 'done'
            seqs[:] = [s for s in seqs if s['ph'] != 'done']
        t += dt
    tot = src['nat'] + src['forced'] + src['swept']
    return dict(solves=tot, admitted=qi, nswept=n_swept, lost=lost, **src)


def compare(name, base_kw, kw, N, speed=1.0):
    b = [run(s, speed=speed, **base_kw) for s in range(N)]
    a = [run(s, speed=speed, **kw) for s in range(N)]
    d = [x['solves'] - y['solves'] for x, y in zip(a, b)]
    sem = st.pstdev(d) / len(d) ** 0.5
    dd = {k: st.mean(x[k] - y[k] for x, y in zip(a, b)) for k in ('nat', 'forced', 'swept', 'admitted', 'lost')}
    print(f'{name:58s} base {st.mean(y["solves"] for y in b):6.2f} -> {st.mean(x["solves"] for x in a):6.2f}  '
          f'd {st.mean(d):+.3f} +- {sem:.3f} | d nat {dd["nat"]:+.2f} forced {dd["forced"]:+.2f} swept {dd["swept"]:+.2f} '
          f'| admitted {dd["admitted"]:+.1f} swept-n {st.mean(x["nswept"] for x in a):4.1f} lost {st.mean(x["lost"] for x in a):4.1f}')
    return st.mean(d), sem


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    PC = dict(pc=True)
    EOR = dict(pc=True, sweep_m=6, admit_m=10, factor=1.0)
    # sanity: reproduce tb3 'REALQ + PC' (35.71) and 'REALQ + PC + sweep 6 + admit 10 + f1.0' (36.35) at N=80
    r80 = [T.run(s, realq=True, pc=True) for s in range(80)]; e80 = [T.run(s, realq=True, pc=True, sweep_m=6, admit_m=10, factor=1.0) for s in range(80)]
    m80 = [run(s, **PC) for s in range(80)]; me80 = [run(s, **EOR) for s in range(80)]
    print(f'sanity N=80: tb3 PC {st.mean(r["solves"] for r in r80):.2f} / copy {st.mean(r["solves"] for r in m80):.2f};'
          f' tb3 EOR {st.mean(r["solves"] for r in e80):.2f} / copy {st.mean(r["solves"] for r in me80):.2f}')
    print(f'\nN={N} paired runs; solves on the tb3 scale (eval2 traces, both halves); 0.31 pts per solve (bm10/tb5)')
    for speed in (1.0, 1.25, 0.85):
        print(f'\n== engine speed x{speed}')
        compare('EOR (sw6/ad10/f1.0) vs PC  [lever as claimed]', PC, EOR, N, speed)
        compare('  sweep 6 only', PC, dict(pc=True, sweep_m=6), N, speed)
        compare('  admit 10 + f1.0 only (sweep 12)', PC, dict(pc=True, admit_m=10, factor=1.0), N, speed)
        compare('  sw6/ad10, factor 0.85', PC, dict(pc=True, sweep_m=6, admit_m=10), N, speed)
        for k in (2, 4, 6):
            compare(f'EOR, {k} swept traces need FULL re-prefill (preempted)', PC, dict(EOR, k_miss=k), N, speed)
        compare('EOR, sweep tail 1600-block + FC (2,400 tok)', PC, dict(EOR, sweep_tail=2400), N, speed)
        compare('EOR, swept commits worth 0.7x forced (3,072 cap, cut mid-thought)', PC, dict(EOR, pf_sweep_scale=0.7), N, speed)
        compare('EOR, forced+swept rate 18/280=6.4% (replays only)', dict(PC, pf_scale=0.92), dict(EOR, pf_scale=0.92), N, speed)
        compare('EOR, 4 full misses + 0.7x swept value', PC, dict(EOR, k_miss=4, pf_sweep_scale=0.7), N, speed)
