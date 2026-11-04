# Read-only: members of ARC-2 top-60 teams who also sit in the ARC-AGI-3 top-200 (ARC-3 milestone stacks are Flash-Next + Duck).
import csv, sys, glob
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold2/lb-evidence/raw/"
a2 = list(csv.DictReader(open(B + "arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T20_06_15.csv", encoding="utf-8-sig")))
p3 = sorted(glob.glob(B + "arc3/*.csv"))[-1]
a3 = list(csv.DictReader(open(p3, encoding="utf-8-sig")))
u3 = {}
for r in a3:
    for u in r["TeamMemberUserNames"].split(","):
        u3[u.strip()] = r
print("ARC-3 LB file:", p3.split("/")[-1], "teams", len(a3))
for r in a2[:60]:
    hits = [(u, u3[u]["Rank"], u3[u]["Score"]) for u in [x.strip() for x in r["TeamMemberUserNames"].split(",")] if u in u3 and int(u3[u]["Rank"]) <= 200]
    if hits:
        print(f"ARC-2 #{r['Rank']} {r['TeamName'][:30]} {r['Score']} | ARC-3: " + ", ".join(f"{u} #{rk} {sc}" for u, rk, sc in hits))
print()
for lo, hi in ((75, 101), (60, 75), (45, 60), (34, 45), (31.9, 34)):
    band = [r for r in a2 if lo <= float(r["Score"]) < hi]
    def best3(r):
        rk = [int(u3[u]["Rank"]) for u in [x.strip() for x in r["TeamMemberUserNames"].split(",")] if u in u3]
        return min(rk) if rk else None
    b = [best3(r) for r in band]
    print("ARC-2 score [%g,%g): %d teams; with a member in ARC-3 top-50: %d (%.0f%%), top-200: %d (%.0f%%)" % (
        lo, hi, len(band), sum(1 for x in b if x and x <= 50), 100.0 * sum(1 for x in b if x and x <= 50) / len(band),
        sum(1 for x in b if x and x <= 200), 100.0 * sum(1 for x in b if x and x <= 200) / len(band)))
