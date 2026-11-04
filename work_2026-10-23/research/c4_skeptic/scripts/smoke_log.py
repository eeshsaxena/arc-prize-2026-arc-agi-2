import re, sys
pat = re.compile(r'INFO 10-07 (\d+):(\d+):(\d+) \[loggers.py.*?prompt throughput: ([0-9.]+).*?generation throughput: ([0-9.]+).*?Running: (\d+)')
rows = []
for line in open(sys.argv[1], encoding='utf-8', errors='ignore'):
    m = pat.search(line)
    if m:
        h, mi, s, p, g, r = m.groups()
        rows.append((int(h)*3600+int(mi)*60+int(s), float(p), float(g), int(r)))
P = sum(p*10 for _, p, _, _ in rows); G = sum(g*10 for _, _, g, _ in rows)
print('windows', len(rows), 'prompt tokens ~%.0f gen tokens ~%.0f' % (P, G))
t0 = rows[0][0]
dec = [x for x in rows if x[1] == 0 and x[3] >= 23]
print('pure-decode windows', len(dec), 'mean gen %.0f' % (sum(x[2] for x in dec)/len(dec)))
pre = [x for x in rows if x[1] > 1000 and x[0] - t0 > 300]
print('commit-phase prefill windows', len(pre), 'mean prompt %.0f mean gen %.0f' % (sum(x[1] for x in pre)/len(pre), sum(x[2] for x in pre)/len(pre)))
first_commit = min(x[0] for x in pre); last = rows[-1][0]
print('decode phase %.1f min, commit phase %.1f min' % ((first_commit - t0)/60, (last - first_commit)/60))
