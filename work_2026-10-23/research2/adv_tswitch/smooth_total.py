"""Smooth the cutoff discreteness: average d(420-330) over hidden-set NVARC totals 600..680 min."""
from model_kaggle_labels import M, build_out, kaggle_tm, V5, V5P, run as runA
from model_kaggle_labels_b import run as runB, build_b
tm = kaggle_tm(M.order)
outA = build_out(99, 0); outB = build_b()
tots = (600, 610, 620, 630, 640, 650, 660, 670, 680)
for name, fn, out in (('A blanks no-cand (model-like queue)', runA, outA), ('B blanks low-vote, p1 rate (realistic queue)', runB, outB)):
    for ctx, kw in (('45K rv4 (v3 config)', {}), ('v5 true60K rv3', V5), ('v5 pess rate1.15', V5P)):
        dn = []; dq = []; dE = []; d48 = []
        for tot in tots:
            a = fn(out, tm, T_switch=330, nv_full_min=tot, **kw); b = fn(out, tm, T_switch=420, nv_full_min=tot, **kw)
            c = fn(out, tm, T_switch=480, nv_full_min=tot, **kw)
            dn.append(b['nv'] - a['nv']); dq.append(b['q'] - a['q']); dE.append(b['E'] - a['E']); d48.append(c['E'] - b['E'])
        m = lambda x: sum(x) / len(x)
        print(f'{name:46s} {ctx:22s} nv {m(dn):+.2f} q {m(dq):+.2f} d420-330 {m(dE):+.2f} (min {min(dE):+.2f} max {max(dE):+.2f}) x0.6 {0.6*m(dE):+.2f} | d480-420 {m(d48):+.2f}')
