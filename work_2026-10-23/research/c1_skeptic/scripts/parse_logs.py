"""Extract pass-A per-task wall times (stock NVARC config, Kaggle 1x L4 per worker) from public commit logs."""
import json, re, sys, glob, os
RAW = sys.argv[1]
res = {}
for f in sorted(glob.glob(os.path.join(RAW, 'sonic_*', '*.log'))):
    d = json.load(open(f, encoding='utf-8'))
    # cut at the end of pass A if marked
    lines = []
    for e in d:
        for ln in e.get('data', '').splitlines():
            lines.append((e.get('time', 0), ln))
    passA = []
    for t, ln in lines:
        if 'pass-A rc=' in ln:
            break
        passA.append((t, ln))
    fin = {}
    tr = {}
    to = set()
    for t, ln in passA:
        m = re.search(r'\[Rank (\d)\] finished (\w+) in ([\d.]+)s', ln)
        if m and m.group(2) not in fin:
            fin[m.group(2)] = float(m.group(3))
        m = re.search(r"training stats for puzzle (\w+):.*?'train_runtime': ([\d.]+)", ln)
        if m and m.group(1) not in tr:
            tr[m.group(1)] = float(m.group(2))
        m = re.search(r'timeout after ([\d.]+)s for puzzle (\w+)', ln)
        if m:
            to.add(m.group(2))
    name = os.path.basename(os.path.dirname(f))
    res[name] = {k: dict(total=fin[k], train=tr.get(k), timeout=k in to) for k in fin}
    print(name, len(fin), 'tasks; total', round(sum(fin.values())), 's')
    for k, v in sorted(res[name].items(), key=lambda kv: kv[1]['total']):
        print('   ', k, v)
json.dump(res, open(os.path.join(RAW, '..', 'kaggle_task_times.json'), 'w'), indent=1)
