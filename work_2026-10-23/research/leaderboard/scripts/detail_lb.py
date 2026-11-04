import sys, csv, collections, datetime
sys.stdout.reconfigure(encoding="utf-8")
rows=[]
with open(sys.argv[1], encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        r['Rank']=int(r['Rank']); r['Score']=float(r['Score']); r['n']=int(r['SubmissionCount'])
        r['d']=datetime.datetime.strptime(r['LastSubmissionDate'],'%Y-%m-%d %H:%M:%S')
        rows.append(r)
N=len(rows)
print("N",N)
# exact score histogram 30..36 with cumulative strictly-above counts
c=collections.Counter(r['Score'] for r in rows)
print("score | count | teams strictly above | rank range")
for sc in sorted([s for s in c if 30<=s<=36.2], reverse=True):
    above=sum(1 for r in rows if r['Score']>sc)
    print(f"{sc:6.2f} | {c[sc]:4d} | {above:4d} | {above+1}-{above+c[sc]}")
# medal thresholds
for label,k in [("gold(10+0.2%)",10+0.002*N),("silver 5%",0.05*N),("bronze 10%",0.10*N),("top100",100),("top250",250)]:
    import math
    kk=math.floor(k)
    r=rows[kk-1]
    print(label, k, "rank", kk, "score", r['Score'], "next", rows[kk]['Score'])
# activity
def band(s):
    for lo,hi in [(0,10),(10,28),(28,30),(30,31.53),(31.53,33),(33,35),(35,40),(40,45),(45,50),(50,60),(60,70),(70,101)]:
        if lo<=s<hi: return f"[{lo},{hi})"
cut=[datetime.datetime(2026,10,8),datetime.datetime(2026,10,16),datetime.datetime(2026,10,20)]
agg=collections.defaultdict(lambda:[0,0,0,0,0,[]])
for r in rows:
    b=band(r['Score']); a=agg[b]
    a[0]+=1
    a[1]+= r['d']>=cut[0]
    a[2]+= r['d']>=cut[1]
    a[3]+= r['d']>=cut[2]
    a[4]+= (r['n']==1 and r['d']>=cut[0])
    a[5].append(r['n'])
print("band | teams | last sub>=10-08 | >=10-16 | >=10-20 | single-sub teams first seen after 10-08 | median subs")
order=["[70,101)","[60,70)","[50,60)","[45,50)","[40,45)","[35,40)","[33,35)","[31.53,33)","[30,31.53)","[28,30)","[10,28)","[0,10)"]
import statistics
for b in order:
    a=agg[b]
    print(b, a[0], a[1], a[2], a[3], a[4], statistics.median(a[5]) if a[5] else None)
# single-sub teams by week of their (only) submission => new team arrival rate lower bound
wk=collections.Counter()
for r in rows:
    if r['n']==1:
        wk[r['d'].strftime('%G-W%V')]+=1
print("single-sub teams by ISO week of their only sub:", sorted(wk.items())[-10:])
# daily for last 20 days
dd=collections.Counter(r['d'].date() for r in rows if r['n']==1)
print("single-sub teams by day (last 20):", [(str(k),v) for k,v in sorted(dd.items())[-20:]])
# last sub date dist overall
ld=collections.Counter(r['d'].date() for r in rows)
print("teams by last-sub day (last 20):", [(str(k),v) for k,v in sorted(ld.items())[-20:]])
# named teams from 10-07
for name in ["Tufa Labs","rabbithole","Yi-Chia Chen","nvbanana","ALbert RUehlman","_hans","Dawid Kopiczko","Majkel1337","ARC Raiders","Khaotic Sethesis","Anil Thomas","Nguyen","Team BlackBox","Mithil A Vakde","Jack Cole","luxluxshan","mikelou1","adam99","Adarsh","Lux"]:
    m=[r for r in rows if name.lower() in r['TeamName'].lower() or name.lower() in r['TeamMemberUserNames'].lower()]
    for r in m[:3]:
        print("NAMED", name, "|", r['Rank'], r['TeamName'], r['Score'], r['n'], r['LastSubmissionDate'], r['TeamMemberUserNames'])
