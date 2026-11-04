import json, glob, os, sys
import sys as _s; _s.stdout.reconfigure(encoding="utf-8")
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.json'))):
    txt = open(f, encoding='utf-8', errors='replace').read(); i = txt.find('[')
    b = os.path.basename(f)
    if i < 0:
        print('==', b, '(none)'); continue
    arr = json.loads(txt[i:])
    print('==', b, len(arr))
    for a in arr:
        if b.startswith('ds_'):
            print('   %-60s %14s %s dl=%s | %s' % (a['ref'], a.get('size'), a.get('lastUpdated', '')[:16], a.get('downloadCount'), a.get('title', '')[:60]))
        else:
            print('   %-8s %-62s | %s | %s' % (a.get('id'), a.get('ref'), (a.get('title') or '')[:50], (a.get('subtitle') or '')[:90]))
