import sys; sys.stdout.reconfigure(encoding="utf-8")
import csv, sys, collections, math
path = sys.argv[1]
rows = []
with open(path, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        r['Rank'] = int(r['Rank']); r['Score'] = float(r['Score']); r['SubmissionCount'] = int(r['SubmissionCount'])
        rows.append(r)
N = len(rows)
print("teams", N)
ours = [r for r in rows if 'eeshsaxena' in r['TeamMemberUserNames'].split(',') or r['TeamName'].lower().startswith('eesh saxena')]
for r in ours: print("OURS", r)
print()
print("Top 40:")
for r in rows[:40]:
    print(f"{r['Rank']:>4} | {r['TeamName'][:40]:40} | {r['Score']:6.2f} | {r['SubmissionCount']:>4} | {r['LastSubmissionDate'][:10]} | {r['TeamMemberUserNames'][:60]}")
print()
for t in [31.53,33,35,38,40,45,50,55,60,65,70,75,80,85]:
    ge = sum(1 for r in rows if r['Score'] >= t - 1e-9)
    gt = sum(1 for r in rows if r['Score'] > t + 1e-9)
    print(f"score>={t}: {ge}   score>{t}: {gt}")
print()
# ties at our score
if ours:
    s = ours[0]['Score']
    tied = [r for r in rows if abs(r['Score']-s) < 1e-9]
    print("tied at our score", len(tied), "ranks", tied[0]['Rank'], "-", tied[-1]['Rank'])
# bands
bands = [(0,10),(10,20),(20,25),(25,28),(28,30),(30,31),(31,32),(32,33),(33,35),(35,38),(38,40),(40,45),(45,50),(50,60),(60,70),(70,101)]
for lo,hi in bands:
    c = sum(1 for r in rows if lo <= r['Score'] < hi)
    print(f"[{lo},{hi}): {c}")
print()
# rank thresholds
for k in [10,20,30,50,75,100,150,200,250,300,320,400,500,640,700,1000]:
    if k <= N:
        r = rows[k-1]
        print(f"rank {k}: score {r['Score']}")
# score distribution counts of exact scores near top
print()
c = collections.Counter(r['Score'] for r in rows)
for sc in sorted(c, reverse=True)[:80]:
    print(sc, c[sc], "first rank", min(r['Rank'] for r in rows if r['Score']==sc))
