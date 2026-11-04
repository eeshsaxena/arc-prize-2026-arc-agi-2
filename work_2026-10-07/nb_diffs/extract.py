import json, sys, glob, os
D = sys.argv[1]
for nb in glob.glob(os.path.join(D, '*', '*.ipynb')):
    j = json.load(open(nb, encoding='utf-8'))
    out = []
    md = []
    for i, c in enumerate(j['cells']):
        src = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
        if c['cell_type'] == 'code':
            out.append(f"# ===== CELL {i} =====\n" + src + "\n")
        else:
            md.append(f"# ----- MD {i} -----\n" + src + "\n")
    name = os.path.basename(os.path.dirname(nb))
    open(os.path.join(D, name + '.py'), 'w', encoding='utf-8').write('\n'.join(out))
    open(os.path.join(D, name + '.md.txt'), 'w', encoding='utf-8').write('\n'.join(md))
    print(name, len(j['cells']), 'cells', sum(1 for c in j['cells'] if c['cell_type']=='code'), 'code', len('\n'.join(out).splitlines()), 'lines')
