"""Skeptic check 3: price V0W / V0WL vs v7 at TIME-FAITHFUL operating points.
ro4/ro7/ro8 use bm4's walk: the whole token budget buys full outputs, then 12 MORE outputs per half are 'swept' for
free at 0.5 x value. In a real run the 12 in-flight sequences per half (24 per run) are paid out of the same budget
(~half-way through their trace on average), so the walk reaches ~6 outputs per half deeper into the queue than v7
does. Two corrections:
  (a) FAITHFUL walk: the 12 in-flight outputs consume 0.5 x their tokens out of the budget;
  (b) ADMITTED map: pick the budget so that (full + in-flight) per half equals the admitted count of the
      time-budget lens's discrete-time sim of v7 (forge/time-budget/tb3_qwen_phase_sim_realq_output.txt):
      v7 baseline 109.5 / run, + prefix caching (PC) 117.7, PC + sweep6/admit10/f1.0 123.8,
      engine x1.25 125.0, PC x1.25 140.7, PC+knobs x1.25 148.1   (cand tier there = 112 / run).
Sweep value: bm4's 0.5, and 0.38 x P(natural-correct) + 0.02 (replays: cuts of natural-correct traces 13/34,
others 5/246), applied through SWEEP_F 0.35 as a sensitivity.
Points = 0.607 per w-solve (ro4 PTS = 100/120 x bm4 ALPHA)."""
import os, sys, io, contextlib, random, collections
RO = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order/'
sys.path.insert(0, RO)
with contextlib.redirect_stdout(io.StringIO()):
    import ro4_sim as S
    import ro7_throughput as R7

long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
ORD = {
    'v7': lambda x: (x['v'] == 0, x['v'], x['ptok']),
    'V0W': lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok']),
    'V0WL': lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
}
NSW = 12


def walk(items, key, budget, faithful=True, sf=0.5):
    """returns (w-solves, n_full, admitted). faithful: the NSW in-flight outputs each cost 0.5 x tok from the budget."""
    seq = sorted(items, key=key)
    # find n_full such that sum_{<n} tok + 0.5 * sum_{n..n+NSW} tok <= budget (fractional n allowed via the last item)
    cum = [0.0]
    for it in seq:
        cum.append(cum[-1] + it['tok'])
    def cost(n):
        tail = cum[min(len(seq), n + NSW)] - cum[n]
        return cum[n] + (0.5 * tail if faithful else 0.0)
    n = 0
    while n < len(seq) and cost(n + 1) <= budget:
        n += 1
    g = sum(it['val'] for it in seq[:n]) + sf * sum(it['val'] for it in seq[n:n + NSW])
    return g, n, min(len(seq), n + NSW)


def budget_for_admitted(items, key, adm):
    lo, hi = 0.0, 20e6
    for _ in range(60):
        mid = (lo + hi) / 2
        if walk(items, key, mid)[2] < adm: lo = mid
        else: hi = mid
    return hi


q = S.build_queue()
par = R7.smooth(q)
qs = R7.apply_smooth(q, par)
par_nl = dict(par); par_nl['v0 nt1 long'] = par['v0 nt1']
qs_nl = R7.apply_smooth(q, par_nl)
# pure-w variant: every v0 output at the pooled v0 rate and tokens (only the 1/n_test weight differs)
v0 = [it for it in q if it['v'] == 0 and it['src'] in ('real61', 'imp45')]
p0 = sum(it['p'] for it in v0) / len(v0); t0 = sum(it['tok'] for it in v0) / len(v0)
qs_w = []
for it in qs:
    x = dict(it)
    if x['v'] == 0 and not (x['nv'] == 'unreached-solved'):
        x['p'], x['tok'] = p0, t0; x['val'] = x['w'] * p0
    qs_w.append(x)
ncand = sum(1 for it in q if it['v'] > 0)
out = []
pr = lambda s: (print(s), out.append(s))
pr(f'queue/half {len(q)}, cand {ncand}; pooled v0 rate {p0:.3f} tok {t0 / 1e3:.1f}K; PTS {S.PTS:.3f}')

pr('\n(1) bm4 walk (free sweep) vs FAITHFUL walk: admitted per half under v7 at ro multipliers')
for m in (0.88, 1.0, 1.1, 1.2, 1.3):
    B = S.HALF_TOK * m
    a = walk(q, ORD['v7'], B, faithful=False); b = walk(q, ORD['v7'], B, faithful=True)
    pr(f'   x{m:.2f}: bm4-walk full {a[1]} + {NSW} swept = {a[2]} admitted ({a[2] - ncand:+d} past cand) | '
       f'faithful full {b[1]} + {NSW} = {b[2]} admitted ({b[2] - ncand:+d} past cand)')

TB3 = [('v7 baseline', 109.5), ('v7 + PC (v7.2)', 117.7), ('PC + sweep6/admit10/f1.0', 123.8), ('engine x1.25', 125.0),
       ('PC x1.25', 140.7), ('PC+knobs x1.25', 148.1)]
tasks = collections.defaultdict(list)
for it in q:
    tasks[it['task']].append(it)
tl = list(tasks)
for sf in (0.5, 0.35):
    pr(f'\n(2) ADMITTED map (tb3 sim admissions; tb3 cand tier 56/half vs ours {ncand}: shift by {ncand - 56}); sweep value {sf}')
    pr('   scenario                     adm/half  past-cand | pts vs v7 at the same admissions:  V0W REAL [90% task boot] | V0W SMOOTH | V0W pure-w | V0WL REAL | V0WL SMOOTH | V0WL SMOOTH no-long')
    for name, adm_run in TB3:
        adm = round(adm_run / 2 + (ncand - 56))
        row = f'   {name:28s} {adm:5d}  {adm - ncand:+5d}     |'
        res = {}
        for lab, Q, o in (('V0W R', q, 'V0W'), ('V0W S', qs, 'V0W'), ('V0W W', qs_w, 'V0W'), ('V0WL R', q, 'V0WL'),
                          ('V0WL S', qs, 'V0WL'), ('V0WL SNL', qs_nl, 'V0WL')):
            Bv = budget_for_admitted(Q, ORD['v7'], adm)
            Bo = budget_for_admitted(Q, ORD[o], adm)
            d = walk(Q, ORD[o], Bo, sf=sf)[0] - walk(Q, ORD['v7'], Bv, sf=sf)[0]
            res[lab] = S.PTS * d
            if lab in ('V0W R', 'V0WL R'):
                rng = random.Random(5); ds = []
                for _ in range(400):
                    qq = [x for t in (rng.choice(tl) for _ in tl) for x in tasks[t]]
                    b1 = budget_for_admitted(qq, ORD['v7'], adm); b2 = budget_for_admitted(qq, ORD[o], adm)
                    ds.append(S.PTS * (walk(qq, ORD[o], b2, sf=sf)[0] - walk(qq, ORD['v7'], b1, sf=sf)[0]))
                ds.sort()
                res[lab + 'ci'] = (ds[20], ds[380])
        row += (f" {res['V0W R']:+.2f} [{res['V0W Rci'][0]:+.2f},{res['V0W Rci'][1]:+.2f}] | {res['V0W S']:+.2f} | {res['V0W W']:+.2f} |"
                f" {res['V0WL R']:+.2f} [{res['V0WL Rci'][0]:+.2f},{res['V0WL Rci'][1]:+.2f}] | {res['V0WL S']:+.2f} | {res['V0WL SNL']:+.2f}")
        pr(row)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v3_operating_points_output.txt'), 'w').write('\n'.join(out))
