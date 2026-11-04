#!/usr/bin/env python3
"""skeptic-grace part 2: transition table between consecutive saved commit points (replay caps + 61,440 final),
split by the rows>=3 flag at the earlier point and by whether the earlier commit was right. The 'later' outcome is the
natural answer if the trace closed before the later cap, else the replayed commit at the later cap.
This is the closest offline analogue of 'grace at the real cap': the real-cap flagged group holds 5/19 right commits.
Run: python sg_trans.py (imports sg_audit's loaded traces; writes sg_trans_output.txt)"""
import collections, io, os, sys, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import sg_audit as A
OUT = []
def P(*a):
    s = " ".join(str(x) for x in a); OUT.append(s); print(s)
tab = collections.Counter(); det = []
for t in A.tr:
    caps = sorted(t["rep"])
    for a, b in zip(caps, caps[1:]):
        if t["close"] is not None and t["close"] <= a:
            continue
        if b - a > 16384:
            continue
        f = A.flag(t, a)
        base = t["rep"][a]
        if t["close"] is not None and t["close"] <= b:
            later, how = t["ok"], "nat"
        else:
            later, how = t["rep"][b], "commit"
        tab[(f, base, later)] += 1
        if base != later:
            det.append(f"{t['set']} {t['key']} {a // 1024}K->{b // 1024}K flag={int(f)} {int(base)}->{int(later)} via {how}")
P("== transitions between consecutive saved commit points (gap <= 16K), base-model traces")
for f in (True, False):
    for base in (True, False):
        n1, n0 = tab[(f, base, True)], tab[(f, base, False)]
        P(f"   flag={int(f)} base_right={int(base)}: later right {n1}/{n1 + n0}")
P("   changes:")
for d in det:
    P("    ", d)
# expected value at the real cap under these transition rates
g_fw = (tab[(True, False, True)], tab[(True, False, True)] + tab[(True, False, False)])
l_fr = (tab[(True, True, False)], tab[(True, True, False)] + tab[(True, True, True)])
l_ar = (tab[(True, True, False)] + tab[(False, True, False)], sum(tab[(f, True, x)] for f in (True, False) for x in (True, False)))
P(f"\n== real cap projection: 19 flagged, 5 right / 14 wrong at 61,440")
P(f"   P(gain | flagged, wrong) = {g_fw[0]}/{g_fw[1]} = {g_fw[0] / g_fw[1]:.3f}  -> expected gains {14 * g_fw[0] / g_fw[1]:.2f}")
P(f"   P(loss | flagged, right) = {l_fr[0]}/{l_fr[1]}; pooled any flag {l_ar[0]}/{l_ar[1]} = {l_ar[0] / l_ar[1]:.3f} -> expected losses {5 * l_ar[0] / l_ar[1]:.2f}")
net = 14 * g_fw[0] / g_fw[1] - 5 * l_ar[0] / l_ar[1]
P(f"   net eval2 solves per 63 forced traces {net:+.2f} -> x0.226 pts = {net * 0.226:+.2f} pts gross")
for lab, ppm in (("bm4 sweep-margin marginal ~1.5 pts/1M (cq_sweep_bm4: 12->4 min = +0.24 pts)", 1.5), ("proposal avg 1.94 pts/1M", 1.94), ("blank-tier lambda 2.3-4.5/1M x0.728x0.311 = 0.52-1.02 pts/1M (low)", 0.52)):
    P(f"   cost 0.165M tokens at {lab}: {0.165 * ppm:.2f} pts -> net {net * 0.226 - 0.165 * ppm:+.2f}")
with open(os.path.join(HERE, "sg_trans_output.txt"), "w") as fh:
    fh.write("\n".join(OUT) + "\n")
