import json, re, sys, math, glob, statistics as st
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
EW = {t: M.ew(M.ch[t]) for t in M.ch}
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/c1_skeptic/raw/'
for f in sorted(glob.glob(R + '*/*.log')):
    arr = json.loads(open(f, encoding='utf-8').read())
    lines = ''.join(x.get('data', '') for x in arr).splitlines()
    cfg = [l for l in lines if l.startswith('[starter]') or 'budget' in l or 'rerun=' in l][:3]
    t = {}
    for l in lines:
        m = re.search(r'finished ([0-9a-f]{8}) in ([0-9.]+)s', l)
        if m: t.setdefault(m.group(1), set()).add(float(m.group(2)))
    print('==', f.split('/')[-1], '|', ' || '.join(c[:160] for c in dict.fromkeys(cfg)))
    pts = [(EW[k], st.median(sorted(v))) for k, v in t.items() if k in EW]
    for k, v in sorted(t.items(), key=lambda kv: EW.get(kv[0], 0)):
        print(f'   {k} ew {EW.get(k, float("nan")):9.0f} times {sorted(v)}')
    if len(pts) >= 5:
        xs = [math.log(a) for a, b in pts]; ys = [math.log(b) for a, b in pts]
        mx, my = st.mean(xs), st.mean(ys)
        g = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        print(f'   n={len(pts)} log-log slope (gamma) = {g:.2f}')
