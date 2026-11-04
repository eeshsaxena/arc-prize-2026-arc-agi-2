# Read-only: compare fresh LB CSV with the 10-27 04:49 snapshot. Usage: python -I scripts/lb_delta.py
import csv, sys
sys.stdout.reconfigure(encoding="utf-8")
R = "C:/Users/eeshs/Downloads/arc-prize-2026/"
NEW = R + "work_2026-10-27/gold2/lb-evidence/raw/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T20_06_15.csv"
OLD = R + "work_2026-10-27/forum2/lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T04_49_44.csv"
def load(p):
    rows = []
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        r["Rank"] = int(r["Rank"]); r["Score"] = float(r["Score"]); r["SubmissionCount"] = int(r["SubmissionCount"]); rows.append(r)
    return rows
new, old = load(NEW), load(OLD)
N = len(new); g = 10 + int(N * 0.002); s = int(N * 0.05); b = int(N * 0.10)
print("N", N, "gold", g, new[g-1]["Score"], "silver", s, new[s-1]["Score"], "bronze", b, new[b-1]["Score"])
for k in (10, 16, 20, 30, 50, 75, 100, 120, 150):
    print(" rank", k, new[k-1]["Score"])
ob = {r["TeamId"]: r for r in old}
print("\nmovers (>= +0.5) and new score >= 33:")
for r in new:
    o = ob.get(r["TeamId"])
    os_ = o["Score"] if o else 0.0
    if r["Score"] - os_ >= 0.5 and r["Score"] >= 33:
        print(f"{r['Rank']:4d} <- {o['Rank'] if o else 'new':>5} | {r['TeamName'][:32]:32s} | {os_:6.2f} -> {r['Score']:6.2f} (+{r['Score']-os_:.2f}) | subs {r['SubmissionCount']} | last {r['LastSubmissionDate'][:16]} | {r['TeamMemberUserNames'][:60]}")
ours = [r for r in new if "eeshsaxena" in r["TeamMemberUserNames"].split(",")]
print("\nours", [(r["Rank"], r["Score"], r["SubmissionCount"], r["LastSubmissionDate"]) for r in ours])
cnt = lambda t: sum(1 for r in new if r["Score"] >= t - 1e-9)
print("counts >=34,40,50,60,70:", cnt(34), cnt(40), cnt(50), cnt(60), cnt(70))
