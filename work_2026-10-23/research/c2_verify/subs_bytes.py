from kaggle.api.kaggle_api_extended import KaggleApi
a = KaggleApi(); a.authenticate()
subs = a.competition_submissions('arc-prize-2026-arc-agi-2')
for s in subs:
    d = {}
    for k in dir(s):
        if k.startswith('_'): continue
        try:
            v = getattr(s, k)
        except Exception:
            continue
        if callable(v): continue
        if any(x in k.lower() for x in ('token','key','secret','url')): continue
        d[k] = v
    print({k: d[k] for k in sorted(d) if k in ('ref','date','total_bytes','public_score','status','description','file_name','size')})
    print('  other keys:', [k for k in sorted(d)])
    break
for s in subs:
    print(getattr(s,'ref',None), getattr(s,'date',None), getattr(s,'total_bytes',None), getattr(s,'public_score',None))
