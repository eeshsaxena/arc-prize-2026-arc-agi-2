import csv, sys, math, collections
sys.stdout.reconfigure(encoding="utf-8")
snaps = [
 ("10-23T06:47", "../../work_2026-10-23/research/leaderboard/lb_2026-10-23/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-23T06_47_27.csv"),
 ("10-23T15:30", "../../work_2026-10-23/research2/top_band_forum/lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-23T15_30_21.csv"),
 ("10-24T05:57", "../../work_2026-10-24/lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-24T05_57_16.csv"),
 ("10-26T18:59", "../forum/lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-26T18_59_56.csv"),
 ("10-27T04:49", "lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T04_49_44.csv"),
]
def load(p):
    rows = []
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        r["Rank"] = int(r["Rank"]); r["Score"] = float(r["Score"]); r["SubmissionCount"] = int(r["SubmissionCount"]); rows.append(r)
    return rows
data = {k: load(p) for k, p in snaps}
def lines(rows):
    N = len(rows)
    gold = 10 + int(N * 0.002)
    silver = int(N * 0.05)
    bronze = int(N * 0.10)
    return N, gold, silver, bronze
print("snapshot      N   gold(rank:score) silver(rank:score) bronze(rank:score) top50 top100 top150 rank200  #>=34 #>=35 #>=40 #>=50 #>=60 #>=70  ours")
for k, rows in data.items():
    N, g, s, b = lines(rows)
    sc = lambda i: rows[i-1]["Score"]
    ours = [r for r in rows if "eeshsaxena" in r["TeamMemberUserNames"].split(",")]
    o = ours[0] if ours else None
    cnt = lambda t: sum(1 for r in rows if r["Score"] >= t - 1e-9)
    print(f"{k} {N:5d}  {g}:{sc(g):.2f}  {s}:{sc(s):.2f}  {b}:{sc(b):.2f}  {sc(50):.2f} {sc(100):.2f} {sc(150):.2f} {sc(200):.2f}  {cnt(34):4d} {cnt(35):4d} {cnt(40):4d} {cnt(50):4d} {cnt(60):4d} {cnt(70):4d}  {o['Rank'] if o else None}:{o['Score'] if o else None}")
new = data["10-27T04:49"]; old = data["10-26T18:59"]; old2 = data["10-24T05:57"]
N, g, s, b = lines(new)
print("\nCurrent medal lines: N=%d gold rank %d = %.2f, silver rank %d = %.2f, bronze rank %d = %.2f" % (N, g, new[g-1]["Score"], s, new[s-1]["Score"], b, new[b-1]["Score"]))
ours = [r for r in new if "eeshsaxena" in r["TeamMemberUserNames"].split(",")][0]
tied = [r for r in new if abs(r["Score"] - ours["Score"]) < 1e-9]
print("ours", ours["Rank"], ours["Score"], "subs", ours["SubmissionCount"], "tied block ranks %d-%d (%d teams)" % (tied[0]["Rank"], tied[-1]["Rank"], len(tied)))
oldby = {r["TeamId"]: r for r in old}; old2by = {r["TeamId"]: r for r in old2}
print("\nTOP 60 now (delta vs 10-26T18:59):")
for r in new[:60]:
    o = oldby.get(r["TeamId"])
    d = r["Score"] - o["Score"] if o else None
    print(f"{r['Rank']:>4} ({o['Rank'] if o else 'new':>4}) | {r['TeamName'][:32]:32} | {r['Score']:6.2f} | {('%+.2f' % d) if d is not None else 'NEW':>7} | subs {r['SubmissionCount']:>4} | last {r['LastSubmissionDate'][:16]} | {r['TeamMemberUserNames'][:50]}")
print("\nJUMPERS (score up >= 0.5 since 10-26T18:59), sorted by new score:")
j = []
for r in new:
    o = oldby.get(r["TeamId"])
    base = o["Score"] if o else 0.0
    if r["Score"] - base >= 0.5 and r["Score"] >= 30:
        j.append((r, o))
for r, o in sorted(j, key=lambda x: -x[0]["Score"]):
    print(f"  {r['Rank']:>4} <- {o['Rank'] if o else 'new':>5} | {r['TeamName'][:32]:32} | {o['Score'] if o else 0:6.2f} -> {r['Score']:6.2f} ({r['Score'] - (o['Score'] if o else 0):+.2f}) | subs {r['SubmissionCount']} | {r['TeamMemberUserNames'][:40]}")
print("  count jumpers >=30:", len(j))
print("\n34-50 band now: %d teams (was %d at 10-24T05:57, %d at 10-23T06:47)" % (sum(1 for r in new if 34 <= r["Score"] < 50), sum(1 for r in old if 34 <= r["Score"] < 50), sum(1 for r in old2 if 34 <= r["Score"] < 50)))
bands = [(30,31),(31,32),(32,33),(33,34),(34,35),(35,36),(36,38),(38,40),(40,45),(45,50),(50,60),(60,70),(70,101)]
print("band       10-24T05  10-26T18  10-27T04")
for lo, hi in bands:
    print(f"[{lo},{hi}) " + "  ".join("%8d" % sum(1 for r in data[k] if lo <= r["Score"] < hi) for k in ["10-24T05:57", "10-26T18:59", "10-27T04:49"]))
print("\nRank thresholds now vs 10-24:")
for k in [10,16,20,30,50,75,100,111,120,150,168,200,250,300,337,400,500]:
    print(f"  rank {k}: {new[k-1]['Score']:.2f} (10-26T18: {old[k-1]['Score']:.2f}; 10-24: {old2[k-1]['Score']:.2f})")
print("\nScore histogram near us (score: count, first rank):")
c = collections.Counter(r["Score"] for r in new)
for scv in sorted(c, reverse=True):
    if 33.0 <= scv <= 37.5:
        print("  %.2f: %d (first rank %d)" % (scv, c[scv], min(r["Rank"] for r in new if r["Score"] == scv)))
print("\nTeams in 34-50 band who moved since 10-24 (new or up):")
for r in new:
    if 34 <= r["Score"] < 50:
        o = oldby.get(r["TeamId"])
        if not o or r["Score"] > o["Score"] + 1e-9:
            print(f"  {r['Rank']:>4} | {r['TeamName'][:32]:32} | {(o['Score'] if o else 0):6.2f} -> {r['Score']:6.2f} | subs {r['SubmissionCount']} | last {r['LastSubmissionDate'][:16]}")
