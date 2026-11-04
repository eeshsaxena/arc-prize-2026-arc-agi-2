# Read-only: per-owner public dataset list via the authenticated Kaggle API (list metadata only).
# Gives current_version_number, is_private, license, total_bytes, last_updated, kernel_count, downloads.
# Usage: python -P owner_ds_versions.py OUT.json owner [owner...]
import json, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
out, owners = sys.argv[1], sys.argv[2:]
a = KaggleApi(); a.authenticate()
rows = []
for o in owners:
    for page in (1, 2):
        for t in range(4):
            try:
                ds = a.dataset_list(user=o, sort_by='updated', page=page)
                break
            except Exception as e:
                sys.stderr.write('retry %s p%d: %s\n' % (o, page, str(e)[:120])); time.sleep(5 * (t + 1)); ds = []
        for d in ds:
            rows.append({'owner': o, 'ref': d.ref, 'title': d.title, 'subtitle': d.subtitle, 'version': d.current_version_number,
                         'is_private': d.is_private, 'license': d.license_name, 'total_bytes': d.total_bytes,
                         'last_updated': str(d.last_updated), 'kernel_count': d.kernel_count, 'downloads': d.download_count,
                         'votes': d.vote_count})
        time.sleep(1.5)
        if len(ds) < 20:
            break
json.dump(rows, open(out, 'w', encoding='utf-8'), indent=1)
for r in rows:
    if r['last_updated'] >= '2026-08-01':
        print('%-60s v%-3s priv=%s %-34s %14s %s k=%s dl=%s | %s' % (r['ref'], r['version'], r['is_private'], (r['license'] or '')[:34],
              r['total_bytes'], r['last_updated'][:16], r['kernel_count'], r['downloads'], r['title'][:60]))
