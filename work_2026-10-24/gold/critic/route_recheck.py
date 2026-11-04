import json, sys
sys.path.insert(0, sys.argv[1])
import arc_code_harness as H
ch = json.load(open(sys.argv[2]))
rows = [json.loads(l) for l in open(sys.argv[3], encoding='utf-8')]
code_tasks = set(l.strip() for l in open(sys.argv[4]) if l.strip())
per_out_code = 0; per_out_code_corr = 0; per_out_tok = 0
task_code = 0; task_code_corr = 0
mismatch = []
for r in rows:
    tid, i = r['key'].rsplit('_', 1); i = int(i)
    po = H.route_mode(ch[tid], [i]) == 'code'
    tk = H.route_mode(ch[tid]) == 'code'
    if po: per_out_code += 1; per_out_code_corr += r['correct']; per_out_tok += r['stage1_tokens']
    if tk: task_code += 1; task_code_corr += r['correct']
    if po != tk: mismatch.append((r['key'], po, tk, r['correct']))
    if tk != (tid in code_tasks): print('LIST MISMATCH', r['key'])
print('per-output routing: code outputs', per_out_code, 'correct', per_out_code_corr, 'stage1', per_out_tok)
print('task-level routing: code outputs', task_code, 'correct', task_code_corr)
print('mismatches', mismatch)
# whole eval2: tasks routed, outputs
n_out = sum(len(t['test']) for t in ch.values())
print('eval2 tasks', len(ch), 'outputs', n_out, 'tasks routed code', sum(H.route_mode(t)=='code' for t in ch.values()))
