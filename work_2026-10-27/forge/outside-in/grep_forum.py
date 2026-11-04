import json,re,sys
d=json.load(open(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forum2/new_since_1026_19.json',encoding='utf-8'))
pat=re.compile(sys.argv[1],re.I)
since=sys.argv[2] if len(sys.argv)>2 else '2026-07-01'
n=0
for m in d:
    if m['date']<since: continue
    t=m.get('text') or ''
    if pat.search(t) or pat.search(m.get('title','')):
        n+=1
        # print snippet around matches
        snips=[]
        for mm in pat.finditer(t):
            a=max(0,mm.start()-250); b=min(len(t),mm.end()+250)
            snips.append(t[a:b].replace('\n',' '))
            if len(snips)>=2: break
        print(f"== {m['date']} tid={m['tid']} [{m['title'][:60]}] {m['name']} (rank {m.get('rank')}) votes={m.get('votes')}")
        for s in snips: print('   ...',s)
print('N=',n)
