# Read-only Kaggle metadata harvester: dataset file listings (paged) + dataset-metadata.json,
# model metadata + variation list + per-variation file listings. No weights or wheels are downloaded.
# Usage: python -I asset_details.py OUTDIR ds:owner/slug ... md:owner/slug ...
import subprocess, sys, time, os, json, re
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def run(cmd, ok=lambda o: True, tries=5):
    o = ''
    for a in range(tries):
        time.sleep(2.5)
        p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
        o = p.stdout + ('\nSTDERR: ' + p.stderr.strip() if p.returncode else '')
        if p.returncode == 0 and ok(p.stdout):
            return p.stdout
        if '404' in o or 'not found' in o.lower() or '403' in o:
            return o
        sys.stderr.write('retry %s: %s\n' % (' '.join(cmd[1:4]), (p.stderr or p.stdout).strip()[-160:]))
    return o
def files_paged(kind, ref):
    rows, tok, pages = [], None, 0
    while pages < 40:
        cmd = ['kaggle'] + kind + [ref, '--page-size', '200']
        if tok: cmd += ['--page-token', tok]
        o = run(cmd, ok=lambda s: 'name' in s or 'No files' in s)
        pages += 1
        rows.append(o)
        m = re.search(r'Next Page Token = (\S+)', o)
        if not m: break
        tok = m.group(1)
    return '\n'.join(rows)
for spec in sys.argv[2:]:
    kind, ref = spec.split(':', 1)
    tag = ref.replace('/', '__')
    if kind == 'ds':
        open(os.path.join(out, 'dsfiles_%s.txt' % tag), 'w', encoding='utf-8').write(files_paged(['datasets', 'files'], ref))
        md = os.path.join(out, 'dsmeta_%s' % tag); os.makedirs(md, exist_ok=True)
        run(['kaggle', 'datasets', 'metadata', '-p', md, ref])
    else:
        md = os.path.join(out, 'mdmeta_%s' % tag); os.makedirs(md, exist_ok=True)
        o = run(['kaggle', 'models', 'get', '-p', md, ref])
        open(os.path.join(md, 'get_stdout.txt'), 'w', encoding='utf-8').write(o)
        lst = run(['kaggle', 'models', 'instances', 'list', ref, '--page-size', '50', '--format', 'json'], ok=lambda s: '[' in s or 'No ' in s)
        open(os.path.join(out, 'mdinst_%s.json' % tag), 'w', encoding='utf-8').write(lst)
        try:
            arr = json.loads(lst[lst.find('['):])
        except Exception:
            arr = []
        for inst in arr:
            fw = inst.get('framework') or inst.get('frameworkName'); slug = inst.get('slug') or inst.get('instanceSlug')
            if not fw or not slug: continue
            iref = '%s/%s/%s' % (ref, str(fw).lower(), slug)
            open(os.path.join(out, 'mdfiles_%s__%s__%s.txt' % (tag, str(fw).lower(), slug)), 'w', encoding='utf-8').write(files_paged(['models', 'instances', 'files'], iref))
            g = run(['kaggle', 'models', 'instances', 'get', '-p', md, iref])
            open(os.path.join(md, 'instget_%s_%s.txt' % (str(fw).lower(), slug)), 'w', encoding='utf-8').write(g)
    print('done', spec, flush=True)
