import json,sys
d=json.load(open(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forum2/new_since_1026_19.json',encoding='utf-8'))
tid=int(sys.argv[1]); mx=int(sys.argv[2]) if len(sys.argv)>2 else 3000
for m in sorted([m for m in d if m['tid']==tid], key=lambda m:m['date']):
    t=(m.get('text') or '').replace('\n',' ')
    t=' '.join(w for w in t.split() if 'googleapis.com' not in w)
    print(f"--- {m['date']} {m['name']} (rank {m.get('rank')}) v={m.get('votes')}: {t[:mx]}")
