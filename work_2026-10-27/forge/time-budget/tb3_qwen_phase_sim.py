"""time-budget lens, part 3: discrete-time simulation of v7's Qwen phase (qwen_phase.py main_async/solve/commit/
sweep) to price the dead time at its edges and the end-of-run policy knobs.

Engine (all numbers measured in this repo):
  decode capacity  R(C, ctx) = (556 - 4.3 * ctx_K) * (C / 24) ** 0.8  tok/s
      - EXP-T server log (out/expt/vllm_server.log, C24): 467 tok/s at KV 41 % (ctx ~21K), ~350 at KV 95 % (~48K);
        v7 commit log (C24, ctx ~12K) 480-550; tail C 18/16/13/11 -> 335-400 / 282-306 / 234-237 / 200.
  prefill          1,500 tok/s while it runs, decode falls to ~10 % (EXP-T 06:58-07:14: gen 30-40 tok/s while
                   ~1.4M commit tokens re-prefill; v7 commit: 515 -> 121 tok/s at ~1,335 prompt tok/s).
  prefix caching   (v7.2 / EXP-P) commit + sweep re-prefill = only an uncached tail (default 1,500 tokens).
Requests: profiles = the 104 measured 61,440-cap traces on NVARC-failed eval2 outputs (G2c 48 + MEAS-1 56):
  prompt tokens, natural length (or > cap), correctness. Forced-commit solve rate = 0.07 for cuts >= 24K tokens
  (343 forced replays in g2c_replay + holdout_replay: 24/343), 0.04 below 24K, 0.0 below 4K.
Policy = v7's code: C 24, cap = min(61,440, length cap, cap_time = (sweep_at - now - 60) * rate * 0.85), rate = EMA
  of finished requests (prior 15), admit until sweep_at - admit_margin, sweep at end - sweep_margin cuts all in
  flight (re-prefill + <= 3,072 answer), sweep deadline end - 90 s. Queue: v7 order = 112 low-vote outputs (bm9 T420: 55 per half), then 140 tier-0 outputs (25 blank + 46
  unreached per half) at 0.57x the solve rate (model p1/p0 = 0.17/0.30); engine calibrated (speed0 0.93) so v7 admits
  ~98 (bm9: 5.49M tokens = 50 samples per half; task brief: ~47 of ~56 per half).
Clock (minutes after cell 1): T_switch 420; Qwen server up at 420 + handoff (v7 ~8.5: 1.3 grace (tb2) + 0.5 flush/
  cell 8/routing + 6.7 server (v7 commit log 20:55:13 -> 21:01:53)); qwen end = 12 h - 20 min = 700.
Output: expected solves per run (eval2-trace scale, both halves) and deltas vs the FIRST variant run.
Usage: python tb3_qwen_phase_sim.py N [name-filter]. Reference outputs: tb3_qwen_phase_sim_realq_output.txt (filter
REALQ: realistic v7 queue, deltas vs 'REALQ v7 baseline') and tb3_qwen_phase_sim_nopc_output.txt (filter NOPC).
In tb3_qwen_phase_sim_output.txt (all variants) every delta is vs the uniform-queue baseline (first line), so compare
REALQ/NOPC rows there only with each other."""
import json, random, statistics as st, sys

B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
PROF = []
for p in (B + 'gold_rental/kit/g2c_traces.jsonl', B + 'meas1/holdout_traces.jsonl'):
    for l in open(p):
        r = json.loads(l)
        nat = r['mode'] == 'natural'
        PROF.append(dict(P=r['prompt_tokens'] + 60, L=r['stage1_tokens'] if nat else 10 ** 9,
                         ok=bool(r['correct']) if nat else False, A=max(300, int(r.get('stage2_tokens') or 900))))
CAP, ANS, SWA = 61440, 6144, 3072

# realistic v7 queue: eval2 outputs routed at T420 (Kaggle per-task time map, route_votes 3; model_v4h OUT labels),
# prompt tokens ~ 1.15 x the model's plen (G2c: median ratio 1.147); v7 order (tier, votes, prompt length)
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/adv_tswitch')
import model_v4h as _M, model_kaggle_labels as _K
_tm = _K.kaggle_tm(_M.order); _f = (420 - 5) / 640
def routed_at(T=420, out=None, rv=3):
    f = (T - 5) / 640; res = []
    for o in (out if out is not None else _M.OUT):
        r = _tm[o['t']] <= f + 1e-9; v = o['v'] if r else 0
        if v < rv:
            res.append(dict(P=1.15 * o['pl'], v=v, tier=(0 if v > 0 else 1), mult=(1.0 if v > 0 else 0.57),
                            solved_nv=(r and o['st'] == 'solved')))
    return res


ROUTED = routed_at(420)
PROF_BY_P = sorted(PROF, key=lambda x: x['P'])


def real_queue(rng, k=8, routed=None):
    q = []
    for half in range(2):
        for o in (routed if routed is not None else ROUTED):
            i = min(range(len(PROF_BY_P)), key=lambda j: abs(PROF_BY_P[j]['P'] - o['P']))
            lo = max(0, min(len(PROF_BY_P) - k, i - k // 2))
            pr = dict(rng.choice(PROF_BY_P[lo:lo + k]))
            pr.update(P=int(o['P']) + 60, mult=o['mult'], tier=o['tier'], v=o['v'])
            if o['solved_nv']:      # NVARC already right (a1): a Qwen grid only matters if it is right too; count 0
                pr['ok'] = False; pr['mult'] = 0.0
            if pr['ok'] and rng.random() > pr['mult']:
                pr['ok'] = False
            q.append(pr)
    q.sort(key=lambda x: (x['tier'], x['v'], x['P']))
    return q


def pf(t):
    return 0.07 if t >= 24000 else (0.04 if t >= 4000 else 0.0)


def run(seed, handoff=8.5, end=700.0, sweep_m=12.0, admit_m=20.0, factor=0.85, pc=False, pc_tail=1500,
        captime=True, conc=24, speed=1.0, dt=5.0, nq=252, decode_share=0.10, prate=1500.0, n_low=112, tier0_mult=0.57,
        speed0=0.93, pc_sweep=True, sort_p=False, dl_pick=False, realq=False, tsw=420, routed=None):
    rng = random.Random(seed)
    t = (tsw + handoff) * 60.0; E = end * 60.0; SW = E - sweep_m * 60; AD = SW - admit_m * 60; SDL = E - 90
    queue = []
    for i in range(nq):  # v7 order: 112 low-vote (votes 1-2) outputs first, then tier 0 (no candidate / unreached)
        pr = dict(rng.choice(PROF)); pr['mult'] = 1.0 if i < n_low else tier0_mult
        if pr['ok'] and rng.random() > pr['mult']:
            pr['ok'] = False
        queue.append(pr)
    if realq:
        queue = real_queue(rng, routed=routed); nq = len(queue)
    elif sort_p:  # v7 route(): within a tier, shorter prompts first
        queue = sorted(queue[:n_low], key=lambda x: x['P']) + sorted(queue[n_low:], key=lambda x: x['P'])
    speed *= speed0
    qi = 0; seqs = []; pre = []  # prefill FIFO entries: [seq, tokens_left]
    rate = 15.0; solves = 0.0; nat_ok = 0; n_done = 0; n_forced = 0; n_swept = 0; sweep_lost = 0
    dec_tok = 0.0; idle_slot_s = 0.0
    swept = False
    while True:
        # admissions
        while qi < nq and len(seqs) < conc and t < AD:
            capt = int(max(0, SW - t - 60) * rate * factor) if captime else CAP
            if dl_pick and capt < CAP:  # deadline-aware: the remaining item most likely to finish naturally in time
                j = min(range(qi, nq), key=lambda i: queue[i]['P'] / max(1e-3, queue[i]['mult']))
                queue[qi], queue[j] = queue[j], queue[qi]
            pr = queue[qi]; qi += 1
            cap = max(512, min(CAP, 81920 - pr['P'] - ANS - 200, capt))
            s = dict(pr, cap=cap, tok=0, ph='pre1', t0=t, need=0)
            seqs.append(s); pre.append([s, pr['P']])
        if t >= SW and not swept:
            swept = True
            for s in seqs:
                if s['ph'] in ('dec', 'pre1', 'pre2', 'ans'):
                    s['ph'] = 'swpre'; n_swept += 1
                    s['cut'] = s['tok']
                    pre[:] = [x for x in pre if x[0] is not s]
                    if s['tok'] < 60:      # < 200 chars: not swept
                        s['ph'] = 'gone'; continue
                    pre.append([s, (pc_tail if (pc and pc_sweep) else s['P'] + s['tok'])])
                    s['need'] = min(SWA, s['A'])
            seqs[:] = [s for s in seqs if s['ph'] != 'gone']
        if swept and (not seqs or t >= SDL):
            sweep_lost += len(seqs)
            break
        if not seqs and qi >= nq:
            break
        # engine step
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
        idle_slot_s += (conc - len(seqs)) * dt
        if C:
            ctx = sum(s['P'] + s['tok'] for s in dec) / C / 1000
            R = max(60.0, 556 - 4.3 * ctx) * (C / 24) ** 0.8 * speed
            R *= (1 - (1 - decode_share) * busy)
            per = R * dt / C
            dec_tok += R * dt
            for s in dec:
                if s['ph'] == 'dec':
                    lim = min(s['L'], s['cap'])
                    s['tok'] = min(lim, s['tok'] + per)
                    if s['tok'] >= lim:
                        el = t + dt - s['t0']
                        if s['tok'] > 2000 and el > 60:
                            rate = 0.8 * rate + 0.2 * (s['tok'] / el)
                        if s['L'] <= s['cap']:
                            s['ph'] = 'done'; solves += s['ok']; nat_ok += s['ok']; n_done += 1
                        else:
                            s['ph'] = 'pre2'; n_forced += 1
                            pre.append([s, (pc_tail if pc else s['P'] + s['tok'])])
                            s['need'] = min(ANS, s['A'])
                elif s['ph'] in ('ans', 'swans'):
                    s['need'] -= per
                    if s['need'] <= 0:
                        cut = s.get('cut', s['tok'])
                        solves += pf(cut) * s['mult']; n_done += 1; s['ph'] = 'done'
            seqs[:] = [s for s in seqs if s['ph'] != 'done']
        t += dt
    return dict(solves=solves, nat=nat_ok, done=n_done, admitted=qi, forced=n_forced, swept=n_swept,
                lost=sweep_lost, dec_M=dec_tok / 1e6, idle_slot_min=idle_slot_s / 60, t_end=t / 60)


VARIANTS = [
    ('v7 baseline', {}),
    ('handoff -3.8 (compile cache)', dict(handoff=8.5 - 3.8)),
    ('handoff -1.0 (NVARC duration-aware stop)', dict(handoff=7.5)),
    ('admit margin 10', dict(admit_m=10)),
    ('admit margin 5', dict(admit_m=5)),
    ('cap factor 1.0', dict(factor=1.0)),
    ('qwen end +5 (global_end-300)', dict(end=705)),
    ('PC (v7.2 prefix caching) [EXP-P context]', dict(pc=True)),
    ('PC + sweep margin 6', dict(pc=True, sweep_m=6)),
    ('PC + sweep 6 + admit 10', dict(pc=True, sweep_m=6, admit_m=10)),
    ('PC + sweep 6 + admit 10 + factor 1.0', dict(pc=True, sweep_m=6, admit_m=10, factor=1.0)),
    ('PC + sweep 4 + admit 8 + factor 1.0', dict(pc=True, sweep_m=4, admit_m=8, factor=1.0)),
    ('PC + sweep 6 + admit 10 + cache -3.8', dict(pc=True, sweep_m=6, admit_m=10, handoff=4.7)),
    ('no-PC sweep margin 8 (v4 era)', dict(sweep_m=8)),
    ('PC + sweep 8 + admit 10 + factor 1.0', dict(pc=True, sweep_m=8, admit_m=10, factor=1.0)),
    ('PC + sweep 6 + admit 5 + no cap_time', dict(pc=True, sweep_m=6, admit_m=5, captime=False)),
    ('RISK: PC commits, sweep NOT cached, sweep 6/admit 10/f1.0', dict(pc=True, pc_sweep=False, sweep_m=6, admit_m=10, factor=1.0)),
    ('RISK: same but sweep 8', dict(pc=True, pc_sweep=False, sweep_m=8, admit_m=10, factor=1.0)),
    ('PC + sweep 12 + admit 10 + factor 1.0', dict(pc=True, sweep_m=12, admit_m=10, factor=1.0)),
    ('no-PC admit 10 + factor 1.0 (sweep 12)', dict(admit_m=10, factor=1.0)),
    ('SORTED queue (v7 route order) baseline', dict(sort_p=True)),
    ('SORTED + deadline-aware pick', dict(sort_p=True, dl_pick=True)),
    ('SORTED + PC + sweep 6 + admit 10 + f1.0', dict(sort_p=True, pc=True, sweep_m=6, admit_m=10, factor=1.0)),
    ('SORTED + PC + sweep 6 + admit 10 + f1.0 + dl pick', dict(sort_p=True, pc=True, sweep_m=6, admit_m=10, factor=1.0, dl_pick=True)),
    ('SORTED + PC only', dict(sort_p=True, pc=True)),
    ('REALQ v7 baseline', dict(realq=True)),
    ('REALQ + deadline-aware pick', dict(realq=True, dl_pick=True)),
    ('REALQ + admit 10 + f1.0', dict(realq=True, admit_m=10, factor=1.0)),
    ('REALQ + compile cache -3.8', dict(realq=True, handoff=4.7)),
    ('REALQ + PC', dict(realq=True, pc=True)),
    ('REALQ + PC + sweep 6 + admit 10 + f1.0', dict(realq=True, pc=True, sweep_m=6, admit_m=10, factor=1.0)),
    ('REALQ + PC + sweep 8 + admit 10 + f1.0', dict(realq=True, pc=True, sweep_m=8, admit_m=10, factor=1.0)),
    ('REALQ + PC + sweep 6 + admit 5 + no cap_time', dict(realq=True, pc=True, sweep_m=6, admit_m=5, captime=False)),
    ('REALQ + PC + sw6/ad10/f1.0 + dl pick', dict(realq=True, pc=True, sweep_m=6, admit_m=10, factor=1.0, dl_pick=True)),
    ('REALQ + PC + sw6/ad10/f1.0 + cache', dict(realq=True, pc=True, sweep_m=6, admit_m=10, factor=1.0, handoff=4.7)),
    ('REALQ RISK sweep uncached sw6/ad10/f1.0', dict(realq=True, pc=True, pc_sweep=False, sweep_m=6, admit_m=10, factor=1.0)),
    ('REALQ + qwen end +5', dict(realq=True, end=705)),
    ('REALQ + PC + sweep 12 + admit 10 + f1.0', dict(realq=True, pc=True, sweep_m=12, admit_m=10, factor=1.0)),
    ('REALQ + PC + sweep 12 + admit 20 + f1.0', dict(realq=True, pc=True, sweep_m=12, admit_m=20, factor=1.0)),
    ('REALQ + PC + sweep 6 + admit 20 + f0.85', dict(realq=True, pc=True, sweep_m=6)),
    ('REALQ RISK sweep uncached sweep 12/ad10/f1.0', dict(realq=True, pc=True, pc_sweep=False, sweep_m=12, admit_m=10, factor=1.0)),
    ('REALQ RISK sweep uncached sweep 8/ad10/f1.0', dict(realq=True, pc=True, pc_sweep=False, sweep_m=8, admit_m=10, factor=1.0)),
    ('NOPC v7 (realq)', dict(realq=True)),
    ('NOPC admit 15', dict(realq=True, admit_m=15)),
    ('NOPC sweep 14', dict(realq=True, sweep_m=14)),
    ('NOPC f0.95', dict(realq=True, factor=0.95)),
    ('NOPC admit 15 + f0.95 + sweep 14', dict(realq=True, admit_m=15, factor=0.95, sweep_m=14)),
    ('NOPC f0.75', dict(realq=True, factor=0.75)),
]

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    FILT = sys.argv[2] if len(sys.argv) > 2 else ''
    VARIANTS = [v for v in VARIANTS if FILT in v[0]]
    base = None
    print(f'{len(PROF)} profiles; natural-correct share {sum(p["ok"] for p in PROF) / len(PROF):.3f}; '
          f'runs per variant {N} (common random numbers)')
    for speed in (1.0, 1.25):
        print(f'\n===== engine speed x{speed}')
        base = None
        for name, kw in VARIANTS:
            rs = [run(s, speed=speed, **kw) for s in range(N)]
            m = {k: st.mean(r[k] for r in rs) for k in rs[0]}
            if base is None:
                base = rs
            d = [a['solves'] - b['solves'] for a, b in zip(rs, base)]
            sem = (st.pstdev(d) / len(d) ** 0.5) if len(d) > 1 else 0
            print(f'{name:42s} solves {m["solves"]:6.2f} (d {st.mean(d):+.2f} +- {sem:.2f}) admitted {m["admitted"]:5.1f} '
                  f'done {m["done"]:5.1f} forced {m["forced"]:5.1f} swept {m["swept"]:4.1f} sweep-lost {m["lost"]:4.1f} '
                  f'decode {m["dec_M"]:.2f}M idle-slot-min {m["idle_slot_min"]:6.0f} end {m["t_end"]:.1f}')
