import sys, csv, collections, datetime
sys.stdout.reconfigure(encoding="utf-8")
rows=[]
with open(sys.argv[1], encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        r['Rank']=int(r['Rank']); r['Score']=float(r['Score']); r['n']=int(r['SubmissionCount'])
        r['d']=datetime.datetime.strptime(r['LastSubmissionDate'],'%Y-%m-%d %H:%M:%S')
        rows.append(r)
for r in rows[40:140]:
    print(f"{r['Rank']:>4} | {r['TeamName'][:32]:32} | {r['Score']:6.2f} | {r['n']:>4} | {r['LastSubmissionDate'][:16]} | {r['TeamMemberUserNames'][:50]}")
print()
for day in ["2026-10-21","2026-10-22","2026-10-23"]:
    sub=[r for r in rows if str(r['d'].date())==day]
    sc=collections.Counter()
    for r in sub:
        s=r['Score']
        b = ">=45" if s>=45 else "33-45" if s>=33 else "31.53-33" if s>=31.53 else "30-31.53" if s>=30 else "28-30" if s>=28 else "<28"
        sc[b]+=1
    hrs=collections.Counter(r['d'].hour for r in sub)
    print(day, len(sub), dict(sc), "by hour", sorted(hrs.items()))
for q in ["jack","cole","koushik","blackbox"]:
    for r in rows:
        if q in r['TeamName'].lower() or q in r['TeamMemberUserNames'].lower():
            print("FIND",q,r['Rank'],r['TeamName'],r['Score'],r['n'],r['LastSubmissionDate'],r['TeamMemberUserNames'][:60])
