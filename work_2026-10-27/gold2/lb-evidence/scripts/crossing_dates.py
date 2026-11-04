# Read-only: first score date crossing 40/50/60/70 for top-140 teams (score dates are 13-33 h after submission after 10-07).
import json, sys, collections
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold2/lb-evidence/"
T = json.load(open(B + "out/trajectories_top140.json", encoding="utf-8"))
def first(r, th):
    for k, v, mn in r["jumps"]:
        if v >= th: return k[:10]
    return None
bins = [("<=09-17", "0000", "2026-09-17"), ("09-18..09-30", "2026-09-18", "2026-09-30"), ("10-01..10-07", "2026-10-01", "2026-10-07"),
        ("10-08..10-14", "2026-10-08", "2026-10-14"), ("10-15..10-21", "2026-10-15", "2026-10-21"), ("10-22..10-27", "2026-10-22", "2026-10-27")]
for th in (40, 50, 60, 70):
    c = collections.Counter()
    for r in T.values():
        d = first(r, th)
        if d is None: continue
        for name, a, b in bins:
            if a <= d <= b: c[name] += 1
    print("first score >= %d:" % th, ", ".join("%s %d" % (n, c[n]) for n, _, _ in bins), "| total", sum(c.values()))
print()
for r in T.values():
    if r["score"] >= 55:
        print("#%d %-28s %.2f  >=40 %s  >=50 %s  >=60 %s  >=70 %s" % (r["rank"], r["team"][:28], r["score"], first(r, 40), first(r, 50), first(r, 60), first(r, 70)))
# change distribution 10-19 -> now and 10-23 -> now for teams >=35 on 10-19
print()
for d0 in ("2026-10-16", "2026-10-20", "2026-10-23"):
    ch = []
    for r in T.values():
        a = r["best_at"].get(d0)
        if a is not None and a >= 35: ch.append(r["score"] - a)
    ch.sort()
    n = len(ch)
    print("teams >=35 on %s: n=%d  median gain to now %.2f  p25 %.2f  p75 %.2f  share >=+5 %.2f  share >=+10 %.2f" % (d0, n, ch[n//2], ch[n//4], ch[3*n//4], sum(1 for x in ch if x >= 5)/n, sum(1 for x in ch if x >= 10)/n))
