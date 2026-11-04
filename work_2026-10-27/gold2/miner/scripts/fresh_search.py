# Read-only: keyword search of public Kaggle Datasets (sort=updated) and Models (sort=createTime) via the
# authenticated Kaggle API, keeping entries updated/created on or after SINCE. List metadata only.
# Usage: python -P fresh_search.py OUT.json SINCE term [term...]
import json, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
out, since, terms = sys.argv[1], sys.argv[2], sys.argv[3:]
a = KaggleApi(); a.authenticate()
rows = []
def retry(fn):
    for t in range(4):
        try:
            return fn()
        except Exception as e:
            sys.stderr.write('retry: %s\n' % str(e)[:150]); time.sleep(6 * (t + 1))
    return []
for t in terms:
    for page in (1, 2):
        ds = retry(lambda: a.dataset_list(search=t, sort_by='updated', page=page))
        for d in ds:
            if str(d.last_updated) >= since:
                rows.append({'kind': 'ds', 'term': t, 'ref': d.ref, 'title': d.title, 'version': d.current_version_number,
                             'license': d.license_name, 'bytes': d.total_bytes, 'updated': str(d.last_updated),
                             'downloads': d.download_count, 'kernels': d.kernel_count})
        time.sleep(1.5)
        if not ds or str(ds[-1].last_updated) < since:
            break
    ms = retry(lambda: a.model_list(search=t, sort_by='createTime', page_size=50))
    for m in (ms or []):
        ct = str(getattr(m, 'create_time', '') or getattr(m, 'createTime', '') or '')
        upd = str(getattr(m, 'update_time', '') or '')
        if ct >= since or upd >= since:
            rows.append({'kind': 'md', 'term': t, 'ref': getattr(m, 'ref', '') or ('%s/%s' % (getattr(m, 'author', ''), getattr(m, 'slug', ''))),
                         'title': getattr(m, 'title', ''), 'created': ct, 'updated': upd})
    time.sleep(1.5)
json.dump(rows, open(out, 'w', encoding='utf-8'), indent=1)
seen = set()
for r in sorted(rows, key=lambda r: r.get('updated', '') or r.get('created', ''), reverse=True):
    if r['ref'] in seen:
        continue
    seen.add(r['ref'])
    print('%s %-64s %s v%s %s dl=%s k=%s | %s [%s]' % (r['kind'], r['ref'], (r.get('updated') or r.get('created'))[:16], r.get('version', ''),
          r.get('bytes', ''), r.get('downloads', ''), r.get('kernels', ''), (r.get('title') or '')[:60], r['term']))
