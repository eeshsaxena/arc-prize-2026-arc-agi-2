import csv, json, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
rows = list(csv.DictReader(open('../lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-23T15_30_21.csv', encoding='utf-8-sig')))
out = {}
for r in rows[:100]:
    for u in [x.strip() for x in r['TeamMemberUserNames'].split(',') if x.strip()]:
        if u.startswith('del='): continue
        rec = {'rank': int(r['Rank']), 'team': r['TeamName'], 'score': float(r['Score']), 'models': [], 'datasets': [], 'kernels': []}
        try:
            ms = api.model_list(owner=u, page_size=50) or []
            for m in ms:
                rec['models'].append({'ref': getattr(m, 'ref', None) or getattr(m, 'slug', None), 'title': getattr(m, 'title', None), 'subtitle': getattr(m, 'subtitle', None)})
        except Exception as e:
            rec['models_err'] = str(e)[:120]
        try:
            ds = api.dataset_list(user=u, page=1) or []
            for d in ds:
                rec['datasets'].append({'ref': d.ref, 'title': d.title, 'size': getattr(d, 'total_bytes', None) or getattr(d, 'totalBytes', None), 'updated': str(getattr(d, 'last_updated', None) or getattr(d, 'lastUpdated', ''))})
        except Exception as e:
            rec['datasets_err'] = str(e)[:120]
        try:
            ks = api.kernels_list(user=u, page_size=100) or []
            for k in ks:
                rec['kernels'].append({'ref': k.ref, 'title': k.title, 'updated': str(getattr(k, 'last_run_time', None) or getattr(k, 'lastRunTime', ''))})
        except Exception as e:
            rec['kernels_err'] = str(e)[:120]
        out[u] = rec
        print(r['Rank'], u, len(rec['models']), len(rec['datasets']), len(rec['kernels']), flush=True)
        time.sleep(0.3)
json.dump(out, open('../raw/owner_assets.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
