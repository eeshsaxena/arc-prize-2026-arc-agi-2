"""Grid-row formats Qwen3.8 writes in its thinking (JSON prompt), and token cost per cell of each format."""
import json, re, statistics
from tokenizers import Tokenizer
tok = Tokenizer.from_file(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/qwen38_tokenizer/tokenizer.json')
P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
pats = {'json [0, 1, 2]': re.compile(r'\[\s*\d(?:\s*,\s*\d){3,}\s*\]'),
        'spaced 0 1 2': re.compile(r'(?<![\d,\[])\b\d(?: \d){3,}\b(?![\d,\]])'),
        'compact 0123': re.compile(r'(?<![\d])\d{4,30}(?![\d])'),
        'comma 0,1,2': re.compile(r'(?<![\[\d])\d(?:,\d){3,}(?![\d\]])')}
cnt = {k: 0 for k in pats}; cells = {k: 0 for k in pats}; total_chars = 0
for r in rows:
    t = r['stage1_text'].split('</think>')[0]; total_chars += len(t)
    for k, p in pats.items():
        for m in p.finditer(t):
            cnt[k] += 1; cells[k] += sum(c.isdigit() for c in m.group(0))
print('traces', len(rows))
for k in pats:
    print(f'{k:16s} rows {cnt[k]:7d}  cells {cells[k]:8d}')
row = [0, 3, 3, 0, 5, 5, 0, 1, 1, 0, 2, 2, 7, 7, 0]
for name, s in (('json', json.dumps(row)), ('spaced', ' '.join(map(str, row))), ('compact', ''.join(map(str, row))),
                ('comma', ','.join(map(str, row)))):
    n = len(tok.encode(s, add_special_tokens=False).ids)
    print(f'{name:8s} {s!r}: {n} tokens for {len(row)} cells ({n/len(row):.2f}/cell)')
