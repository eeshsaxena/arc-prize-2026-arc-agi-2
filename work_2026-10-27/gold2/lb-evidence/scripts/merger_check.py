# Read-only: detect team mergers among LB jumpers (member list grew, or a team with the new score vanished).
import csv, sys, glob
sys.stdout.reconfigure(encoding="utf-8")
R = "C:/Users/eeshs/Downloads/arc-prize-2026/"
snaps = [("10-23T06", R + "work_2026-10-23/research/leaderboard/lb_2026-10-23/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-23T06_47_27.csv"),
         ("10-24T05", R + "work_2026-10-24/lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-24T05_57_16.csv"),
         ("10-26T18", R + "work_2026-10-27/forum/lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-26T18_59_56.csv"),
         ("10-27T20", R + "work_2026-10-27/gold2/lb-evidence/raw/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T20_06_15.csv")]
def load(p):
    return {r["TeamId"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
S = [(k, load(p)) for k, p in snaps]
first, last = S[0][1], S[-1][1]
lastrows = sorted(last.values(), key=lambda r: int(r["Rank"]))[:140]
print("Teams in top-140 now whose member set changed since 10-23 06:47, or who are new team ids:")
for r in lastrows:
    o = first.get(r["TeamId"])
    mem_now = set(x.strip() for x in r["TeamMemberUserNames"].split(",") if x.strip())
    if o is None:
        print(f"  NEW-ID #{r['Rank']} {r['TeamName']} {r['Score']} members={sorted(mem_now)}")
        continue
    mem_old = set(x.strip() for x in o["TeamMemberUserNames"].split(",") if x.strip())
    if mem_now != mem_old:
        print(f"  #{r['Rank']} {r['TeamName']} {o['Score']}->{r['Score']} added={sorted(mem_now-mem_old)} removed={sorted(mem_old-mem_now)}")
# teams that vanished from the LB (merged away) between consecutive snapshots, with score >= 40
print("\nTeams with score >= 35 that vanished between snapshots (merged into another team):")
for (k0, a), (k1, b) in zip(S, S[1:]):
    allmem_b = {}
    for r in b.values():
        for u in r["TeamMemberUserNames"].split(","):
            allmem_b[u.strip()] = r
    for tid, r in a.items():
        if tid not in b and float(r["Score"]) >= 35:
            mems = [u.strip() for u in r["TeamMemberUserNames"].split(",")]
            dest = [allmem_b.get(u) for u in mems if allmem_b.get(u)]
            d = dest[0] if dest else None
            print(f"  {k0}->{k1}: {r['TeamName']} ({r['Score']}, rank {r['Rank']}, {mems}) -> {d['TeamName'] + ' ' + d['Score'] + ' #' + d['Rank'] if d else '?'}")
