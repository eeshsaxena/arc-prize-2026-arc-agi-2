"""Compare V100 reduced-config NVARC statuses with Kaggle stock-config pass-A results (public sonic240612 commit logs),
and fit task time vs our estimated_work proxy on Kaggle-measured per-task wall times."""
import json, math
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
ch = json.load(open(B + 'work_2026-10-07/hybrid/rehearsal/ev2_ch.json'))
st = json.load(open(B + 'work_2026-10-07/qwen38/nvarc_eval2_peroutput.json'))
tt = json.load(open(B + 'work_2026-10-23/research/c1_skeptic/kaggle_task_times.json'))

def ntok(g): return len(g) * (len(g[0]) + 1) if len(g) else 0
def ew(task):
    t = sum(ntok(p['input']) + ntok(p['output']) for p in task['train'])
    r = sorted(ntok(p['output']) / max(1, ntok(p['input'])) for p in task['train']); ratio = r[len(r) // 2]
    te = sum(ntok(x['input']) * (1 + ratio) for x in task['test'])
    return t * 16 + te * 8 * len(task['test'])
order = sorted(ch, key=lambda k: ew(ch[k]))
W = sum(ew(ch[k]) for k in order); cum = {}; c = 0
for k in order:
    c += ew(ch[k]); cum[k] = c / W

def v100(k):
    n = len(ch[k]['test']); return sum(st[f'{k}_{i}'] == 'solved' for i in range(n)) / n, [st[f'{k}_{i}'] for i in range(n)]

# Kaggle full-config pass A (kgmon, pass A alone) on the 20-task stratified set
kag20_solved = {'3a25b0d8_1', '45a5af55_0', '2b83f449_0', '1ae2feb7_2', 'd35bdbdc_2', '800d221b_0', '9aaea919_0', '6e453dd6_0', '3a25b0d8_0'}
set20 = tt['sonic_arc26-nvarc-full-half-q20-4xl4']
print('20-task stratified set: key  cumwork  V100(score,status)  Kaggle-full score  kaggle_time_s')
tot_v = tot_k = 0
rows = []
for k in sorted(set20, key=lambda k: ew(ch[k])):
    n = len(ch[k]['test'])
    ks = sum(f'{k}_{i}' in kag20_solved for i in range(n)) / n
    vs, vst = v100(k)
    tot_v += vs; tot_k += ks
    rows.append((k, cum[k], vs, ks, set20[k]['total']))
    print(f'  {k} {cum[k]:.3f}  {vs:.2f} {vst}  {ks:.2f}  {set20[k]["total"]:.0f}{" TIMEOUT" if set20[k]["timeout"] else ""}')
print(f'  totals: V100 {tot_v:.2f}/20  Kaggle full {tot_k:.2f}/20 (log says 6.7)')
# split by work half
for lo, hi in [(0, 0.5), (0.5, 1.01)]:
    sub = [r for r in rows if lo <= r[1] < hi]
    print(f'  cumwork [{lo},{hi}): n {len(sub)}  V100 {sum(r[2] for r in sub):.2f}  Kaggle {sum(r[3] for r in sub):.2f}')
six = ['0934a4d8', '36a08778', '7ed72f31', '8b9c3697', '981571dc', 'aa4ec2a5']
print('6-task set (4 are NVARC demo tasks -> selection-biased): V100', round(sum(v100(k)[0] for k in six), 2), ' Kaggle full 4.5/6 (two runs)')
for k in six: print('   ', k, f'{cum[k]:.3f}', v100(k))
resc = ['13e47133', '271d71e2', '446ef5d2', '4e34c42c', '5dbc8537', '6e4f6532']
print('6-task rescue set: V100', round(sum(v100(k)[0] for k in resc), 2), ' Kaggle full 0/6')

# time vs proxy fit on all Kaggle stock-config measurements (mean over runs)
full_runs = ['sonic_arc26-nvarc-full-half-q20-4xl4', 'sonic_arc26-nvarc-q20-4xl4', 'sonic_cost_order', 'sonic_arc26-nvarc-q20-rescue-4xl4']
meas = {}
for r in full_runs:
    for k, v in tt[r].items():
        meas.setdefault(k, []).append(v['total'])
pts = [(ew(ch[k]), sum(v) / len(v), k) for k, v in meas.items()]
xs = [math.log(p[0]) for p in pts]; ys = [math.log(p[1]) for p in pts]
mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
g = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
a = my - g * mx
res = [y - (a + g * x) for x, y in zip(xs, ys)]
se = math.sqrt(sum(r * r for r in res) / (len(xs) - 2) / sum((x - mx) ** 2 for x in xs))
print(f'\nlog-log fit over {len(pts)} tasks: time ~ ew^{g:.3f} (se {se:.3f}); ew range {min(p[0] for p in pts):.0f}-{max(p[0] for p in pts):.0f}')
# predicted full-set (120 eval2 tasks) time with that fit, and implied 240-task hidden time
pred = {k: math.exp(a) * ew(ch[k]) ** g for k in ch}
tot = sum(pred.values())
print(f'predicted eval2 total {tot/60:.0f} worker-min = {tot/60/4:.0f} wall-min on 4 workers (x2 for 240 tasks = {tot/60/2:.0f})')
# save the fitted per-task times for the model
json.dump(dict(gamma=g, gamma_se=se, a=a, n=len(pts), pts=[[p[2], p[0], p[1]] for p in pts]),
          open(B + 'work_2026-10-23/research/c1_skeptic/time_fit.json', 'w'), indent=1)
