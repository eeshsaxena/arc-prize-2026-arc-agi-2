import json, glob, os, sys
d = sys.argv[1]
ds, md = {}, {}
for f in sorted(glob.glob(os.path.join(d, '*.json'))):
    txt = open(f, encoding='utf-8', errors='replace').read()
    i = txt.find('[')
    if i < 0:
        print('NOJSON', os.path.basename(f), txt.strip().replace('\n', ' ')[-120:]); continue
    try:
        arr = json.loads(txt[i:])
    except Exception as e:
        print('BAD', f, e); continue
    term = os.path.basename(f)[3:-5]
    tgt = ds if os.path.basename(f).startswith('ds_') else md
    for a in arr:
        r = a.get('ref') or a.get('id')
        tgt.setdefault(r, dict(a, terms=[]))['terms'].append(term)
print('DATASETS', len(ds))
for r, a in sorted(ds.items(), key=lambda x: x[1].get('lastUpdated', ''), reverse=True):
    print('%-70s %14s %s dl=%s %s' % (r, a.get('size'), a.get('lastUpdated', '')[:16], a.get('downloadCount'), ','.join(a['terms'])[:60]))
print('MODELS', len(md))
for r, a in sorted(md.items(), key=lambda x: str(x[1].get('id', '')), reverse=True):
    print('%-8s %-70s %s' % (a.get('id'), a.get('ref'), ','.join(a['terms'])[:60]))
