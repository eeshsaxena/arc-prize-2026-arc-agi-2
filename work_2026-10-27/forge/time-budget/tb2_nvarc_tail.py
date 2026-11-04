"""time-budget lens, part 2: the NVARC -> Qwen boundary.
v3/v7 NVARC worker (cell 5): a rank starts a new task only while time <= end_time, but the TTT (training) of a
started task never checks the clock; decode stops at end_time. The starter (cell 6) waits until end_time + 120 s
(PASSA_GRACE), then terminates live ranks (15 s grace, then kill). So a rank that is in TRAINING at end_time
burns up to ~2.25 min more and the whole node waits for it; its task yields nothing.

Simulation: hidden set proxy = 240 tasks bootstrapped from eval2 with the Kaggle per-task times of the stock
full-config NVARC run (argszeroreg dev120 v2: total seconds + train_runtime per task), cheap-first order by the
lux work proxy, 4 ranks with v7's measured start offsets, end_time = 420 min after cell 1.
Variants:
  base  = v7 rule.
  DA    = duration-aware admission: a rank skips (exits) when now + 1.15 * predicted_train + 90 s > end_time,
          predicted_train from a log-log fit of train_runtime on the work proxy (leave-one-out residuals kept).
Outputs: handoff delay H - end_time, P(grace), doomed-training GPU minutes, completed tasks lost by DA."""
import json, math, random, re, sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M

NB = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/'
kt = json.load(open(NB + 'kaggle_nvarc_fullcost_eval2_times.json'))
txt = open(NB + 'raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt', encoding='utf-8', errors='replace').read()
TR = {m.group(1): float(m.group(2)) for m in re.finditer(
    r"training stats for puzzle (\w+): TrainOutput\(global_step=\d+, training_loss=[^,]+, metrics=\{.train_runtime.: ([0-9.]+)", txt)}
TOT = {k: v['seconds'] for k, v in kt['finished'].items()}
EW = {k: M.ew(M.ch[k]) for k in TOT}
keys = [k for k in TOT if k in TR]

# log-log fit train ~ a * ew^b
xs = [math.log(EW[k]) for k in keys]; ys = [math.log(TR[k]) for k in keys]
n = len(xs); mx, my = sum(xs) / n, sum(ys) / n
b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); a = my - b * mx
res = [y - (a + b * x) for x, y in zip(xs, ys)]
sd = (sum(r * r for r in res) / (n - 2)) ** 0.5
pred = lambda k: math.exp(a + b * math.log(EW[k]))
print(f'train fit: train_s = exp({a:.2f}) * ew^{b:.3f}; residual sd (log) {sd:.3f} (x{math.exp(sd):.2f})')
late = sorted(keys, key=lambda k: EW[k])[int(0.6 * n):]
print(f'late-queue tasks (top 40% proxy): mean total {sum(TOT[k] for k in late) / len(late) / 60:.1f} min, '
      f'mean train {sum(TR[k] for k in late) / len(late) / 60:.1f} min, train share {sum(TR[k] for k in late) / sum(TOT[k] for k in late):.2f}')

OFFS = [108, 163, 208, 250]          # v7 commit log: '[Rank r] start!' at 122/177/222/264 s, cell 1 at ~14 s
END = 420 * 60
GRACE, TERM = 120, 15
DEC_STOP = 20                        # a rank in decode stops within ~one DFS step / scoring call


def sim(tasks, rule='base', safety=1.15, pad=90):
    order = sorted(tasks, key=lambda k: EW[k[0]])
    q = list(order); t = OFFS[:]; exits = [None] * 4
    doomed = 0.0; partial = 0; done = 0; skipped_would_finish = 0
    active = [True] * 4
    while any(active):
        r = min((i for i in range(4) if active[i]), key=lambda i: t[i])
        now = t[r]
        if now > END or not q:
            exits[r] = now; active[r] = False; continue
        k, _ = q[0]
        tr, tot = TR[k], TOT[k]
        if rule == 'DA' and now + safety * pred(k) + pad > END:
            if now + tot <= END:
                skipped_would_finish += 1
            exits[r] = now; active[r] = False; continue   # this rank idles; others may still take cheaper? queue is cheap-first
        q.pop(0)
        if now + tot <= END:
            t[r] = now + tot; done += 1; continue
        if now + tr > END:                               # in training at END: whole task is wasted
            ex = min(now + tr, END + GRACE + TERM)
            doomed += (ex - now) / 60
            exits[r] = ex; active[r] = False; continue
        partial += 1                                     # in decode at END: partial candidates kept
        exits[r] = END + DEC_STOP; active[r] = False
    H = max(exits)
    return dict(H=H - END, doomed=doomed, partial=partial, done=done, lost=skipped_would_finish,
                grace=any(e > END + DEC_STOP + 1 for e in exits), idle=sum(H - e for e in exits) / 60)


random.seed(11)
pool = [(k, None) for k in keys]
out = {'base': [], 'DA': [], 'DA_s1.3': []}
for it in range(2000):
    tasks = [(random.choice(keys), i) for i in range(240)]
    tasks = [(k, i) for k, i in tasks]
    out['base'].append(sim(tasks, 'base'))
    out['DA'].append(sim(tasks, 'DA', 1.15, 90))
    out['DA_s1.3'].append(sim(tasks, 'DA', 1.30, 120))
for name, rs in out.items():
    m = lambda f: sum(r[f] for r in rs) / len(rs)
    Hs = sorted(r['H'] for r in rs)
    print(f'{name:8s} handoff delay H-end mean {m("H") / 60:+.2f} min (p10 {Hs[200] / 60:+.2f}, p90 {Hs[1800] / 60:+.2f}); '
          f'P(grace) {m("grace"):.2f}; doomed-training GPU-min {m("doomed"):.1f}; partial decodes {m("partial"):.2f}; '
          f'completed {m("done"):.1f}; DA-skipped tasks that would have finished {m("lost"):.3f}; idle GPU-min before handoff {m("idle"):.1f}')
b, d = out['base'], out['DA']
gain = [(x['H'] - y['H']) / 60 for x, y in zip(b, d)]
gain.sort()
print(f'DA vs base: Qwen starts earlier by mean {sum(gain) / len(gain):.2f} min (p10 {gain[200]:.2f}, p90 {gain[1800]:.2f}); '
      f'partial decodes lost {sum(x["partial"] - y["partial"] for x, y in zip(b, d)) / len(b):.2f} per run')
