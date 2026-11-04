import json,csv
r=list(csv.DictReader(open(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forum2/lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T04_49_44.csv',encoding='utf-8')))
users={}
for i,x in enumerate(r):
    s=float(x['Score'])
    if 34.5<=s<=60:
        for u in x['TeamMemberUserNames'].split(','):
            users[u.strip()]=(i+1,x['TeamName'],s)
d=json.load(open(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forum2/new_since_1026_19.json',encoding='utf-8'))
for m in sorted(d,key=lambda m:m['date']):
    if m['user'] in users and m['date']>='2026-09-01':
        t=(m.get('text') or '').replace('\n',' ')
        t=' '.join(w for w in t.split() if 'googleapis.com' not in w)
        rk=users[m['user']]
        print(f"--- {m['date']} tid={m['tid']} [{m['title'][:50]}] {m['name']} LB#{rk[0]} {rk[2]}: {t[:900]}")
