import json, re, sys, math, glob, statistics as st
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
EW = {t: M.ew(M.ch[t]) for t in M.ch}
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/c1_skeptic/raw/'
allpts = []
for f in sorted(glob.glob(R + '*/*.log')):
    arr = json.loads(open(f, encoding='utf-8').read())
    lines = ''.join(x.get('data', '') for x in arr).splitlines()
    fin = {}
    for l in lines:
        if 'pass-A rc=' in l: break
        m = re.search(r'finished ([0-9a-f]{8}) in ([0-9.]+)s', l)
        if m and m.group(1) not in fin: fin[m.group(1)] = float(m.group(2))
    pts = [(EW[k], v) for k, v in fin.items() if k in EW]
    allpts += pts
    xs = [math.log(a) for a, b in pts]; ys = [math.log(b) for a, b in pts]
    mx, my = st.mean(xs), st.mean(ys)
    g = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    print(f'{f.split(chr(92))[-1]:45s} passA n={len(pts):2d} gamma={g:.2f}  ew range {min(a for a,b in pts):.0f}-{max(a for a,b in pts):.0f}')
# eval2 ew distribution for context
ews = sorted(EW.values()); print('eval2 ew quantiles 10/50/90/max', [round(ews[int(q*(len(ews)-1))]) for q in (.1,.5,.9,1.0)])
