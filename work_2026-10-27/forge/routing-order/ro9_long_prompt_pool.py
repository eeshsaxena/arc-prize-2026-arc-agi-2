#!/usr/bin/env python3
"""routing-order step 9: how common are single-test, >= 14K-token-prompt tasks (the 'v0 nt1 long' group) and is there
a validation pool for a rental run? Counts in eval2 (120) and the ARC-AGI-2 training set (1000), with v7's prompt
(build_text + 52 template tokens, Qwen3.8 tokenizer). Lists the training candidates (ARC-AGI-2 training contains the
ARC-AGI-1 tasks; the list marks every candidate, the experiment should prefer the hardest-looking ones)."""
import importlib.util, json, os, glob
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('qp', R + 'work_2026-10-27/v7_snapshot/qwen_phase.py')
QP = importlib.util.module_from_spec(spec); spec.loader.exec_module(QP)
from tokenizers import Tokenizer
TOK = Tokenizer.from_file(R + 'work_2026-10-23/qwen38_tokenizer/tokenizer.json')
out = []
pr = lambda s: (print(s), out.append(s))
for name, d in (('eval2', R + 'data-arc-agi-2/data/evaluation'), ('training', R + 'data-arc-agi-2/data/training')):
    files = sorted(glob.glob(d + '/*.json'))
    rows = []
    for f in files:
        t = json.load(open(f))
        n = len(t['test'])
        for i in range(n):
            p = len(TOK.encode(QP.build_text(t, i)).ids) + 52
            exp, kind = QP.expected_shape(t, i)
            rows.append((os.path.basename(f)[:-5], i, n, p, kind))
    nt1 = [r for r in rows if r[2] == 1]
    lng = [r for r in nt1 if r[3] >= 14000]
    pr(f'{name}: tasks {len(files)}, outputs {len(rows)}, single-test outputs {len(nt1)}, single-test with prompt >= 14K '
       f'{len(lng)} ({len(lng) / max(1, len(files)):.1%} of tasks); >= 14K any n_test {sum(r[3] >= 14000 for r in rows)}; '
       f'over 81,920-6,144-cap room (prompt > 20K) {sum(r[3] > 20000 for r in rows)}')
    if name == 'training':
        pr('  training candidates (task, prompt tokens, shape rule): ' +
           ', '.join(f'{r[0]} {r[3]} {r[4][:5]}' for r in sorted(lng, key=lambda r: r[3])))
open(os.path.join(HERE, 'ro9_long_prompt_pool_output.txt'), 'w').write('\n'.join(out))
