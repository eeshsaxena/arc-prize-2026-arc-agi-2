# Read-only: base rate of +10 / +13 jumps within 5 days for teams scoring 28-46 (pooled over start days 10-10..10-21),
# to compare with jumps that followed public Flash-Next / engine asset uploads.
import json, sys, datetime as dt
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold2/lb-evidence/"
H = json.load(open(B + "raw/huikang_history_arc2_1027T2006.json", encoding="utf-8"))
top = [p[0] for p in H["positions"][:300]]
def best(e, day):
    v = [float(s) for k, (s, m) in e if k[:10] <= day]
    return max(v) if v else None
n = j10 = j13 = 0
for d0 in range(10, 22):
    day = "2026-10-%02d" % d0; day5 = "2026-10-%02d" % (d0 + 5)
    for tid in top:
        e = sorted(H["history"].get(tid, {}).items())
        a = best(e, day); b = best(e, day5)
        if a is None or not (28 <= a <= 46): continue
        n += 1; j10 += (b - a) >= 10; j13 += (b - a) >= 13
print("team-days (top-300 now, score 28-46 at start, start 10-10..10-21): %d; P(gain>=10 in 5 d) = %.3f; P(gain>=13) = %.3f" % (n, j10 / n, j13 / n))
