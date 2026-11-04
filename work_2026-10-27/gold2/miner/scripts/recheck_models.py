# Read-only re-check that Kaggle Models are still public/usable (anonymous internal GetModel metadata only).
# Usage: python -P recheck_models.py OUT.json owner/slug ...
import sys, json, time
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forum2/scripts')
from kapi import call
out = {}
for ref in sys.argv[2:]:
    o, s = ref.split('/')
    try:
        g = call('models.ModelService', 'GetModel', {'ownerSlug': o, 'modelSlug': s})
        out[ref] = {'isPrivate': g.get('isPrivate', False), 'updateTime': g.get('updateTime'), 'notebookCount': g.get('notebookCount'),
                    'instances': [{'fw': i.get('framework'), 'slug': i['slug'], 'v': i.get('versionNumber'), 'bytes': i.get('totalUncompressedBytes'),
                                   'canUse': i.get('canUse'), 'license': (i.get('license') or {}).get('name'),
                                   'dl': (i.get('downloadSummary') or {}).get('totalDownloads')} for i in g.get('instances', [])]}
    except Exception as e:
        out[ref] = {'error': str(e)[:160]}
    print(ref, json.dumps(out[ref])[:400], flush=True)
    time.sleep(1.5)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
