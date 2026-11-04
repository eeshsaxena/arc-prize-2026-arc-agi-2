import json, collections, sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
c = collections.Counter(o['st'] for o in M.OUT)
print('eval2 outputs by NVARC(V100) status', dict(c), 'n', len(M.OUT))
for st in c:
    print(st, 'task-weighted pts', round(100 * sum(o['w'] for o in M.OUT if o['st'] == st) / 120, 2))
