# Read-only Kaggle metadata harvest for the MINER asset table.
# Models: anonymous internal GetModel (instances, licence, sizes, dates, downloads) + CLI per-variation file lists.
# Datasets: CLI file lists (paged) + dataset-metadata.json (licence, description) + list entry (lastUpdated, downloads).
# Nothing is downloaded except metadata/listings. Usage: python -P harvest.py OUTDIR spec...
import subprocess, sys, time, os, json, re
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forum2/scripts')
from kapi import call
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def run(cmd, ok, tries=6):
    o = ''
    for a in range(tries):
        time.sleep(2.0 + 2 * a)
        p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
        o = p.stdout
        if p.returncode == 0 and ok(o):
            return o
        err = (p.stderr or '') + o
        if re.search(r'40[34]|Not Found|not found|Permission', err):
            return 'ERROR: ' + err.strip()[-300:]
    return 'ERROR(retries): ' + o[-300:]
def files_paged(base, ref):
    rows, tok = [], None
    for _ in range(40):
        cmd = ['kaggle'] + base + [ref, '--page-size', '200'] + (['--page-token', tok] if tok else [])
        o = run(cmd, ok=lambda s: ('name' in s and 'size' in s) or 'No files' in s)
        rows.append(o)
        m = re.search(r'Next Page Token = (\S+)', o)
        if not m: break
        tok = m.group(1)
    return '\n'.join(rows)
FW = lambda f: f.replace('MODEL_FRAMEWORK_', '').lower().replace('_', '')
for spec in sys.argv[2:]:
    kind, ref = spec.split(':', 1); tag = ref.replace('/', '__')
    try:
        if kind == 'md':
            o, s = ref.split('/')
            g = call('models.ModelService', 'GetModel', {'ownerSlug': o, 'modelSlug': s})
            json.dump(g, open(os.path.join(out, 'getmodel_%s.json' % tag), 'w', encoding='utf-8'), indent=1)
            for i in g.get('instances', []):
                fw = FW(i.get('framework', ''))
                fw = {'pytorch': 'pyTorch'}.get(fw, fw)
                iref = '%s/%s/%s/%s' % (ref, fw, i['slug'], i.get('versionNumber', 1))
                open(os.path.join(out, 'mdfiles_%s__%s__%s.txt' % (tag, fw, i['slug'])), 'w', encoding='utf-8').write(files_paged(['models', 'instances', 'versions', 'files'], iref))
        else:
            open(os.path.join(out, 'dsfiles_%s.txt' % tag), 'w', encoding='utf-8').write(files_paged(['datasets', 'files'], ref))
            md = os.path.join(out, 'dsmeta_%s' % tag); os.makedirs(md, exist_ok=True)
            run(['kaggle', 'datasets', 'metadata', '-p', md, ref], ok=lambda s: True)
        print('done', spec, flush=True)
    except Exception as e:
        print('FAIL', spec, repr(e)[:300], flush=True)
