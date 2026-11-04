#!/usr/bin/env python3
"""budget_math step 2: what share of each G2c reasoning trace is spent writing grid rows by hand?
A 'grid line' = a line whose non-space chars are >= 70% digits/commas/brackets and that has >= 3 digit cells.
Share is measured in characters (a proxy for tokens: digits and ', ' separators are ~1 token each in Qwen
tokenizers, prose ~4 chars/token, so the char share UNDER-states the token share of grid lines)."""
import json, re
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/g2c_results/'
TR = [json.loads(l) for l in open(B + 'g2c_traces.jsonl')]
DIG = re.compile(r'\d')
rows = []
for r in TR:
    think = r['stage1_text'].split('</think>', 1)[0]
    g = p = 0
    for ln in think.split('\n'):
        s = ln.strip()
        if not s:
            continue
        ns = s.replace(' ', '')
        nd = len(DIG.findall(ns))
        sep = sum(ns.count(c) for c in ',[]')
        if nd >= 3 and (nd + sep) / max(1, len(ns)) >= 0.7:
            g += len(ln) + 1
        else:
            p += len(ln) + 1
    # token-weighted estimate: grid chars ~ 1 token per 2 chars ("8, " -> '8' ',' ' ' merges ~2 chars/token),
    # prose ~ 4 chars/token; calibrate the split so it reproduces stage1_tokens
    tok = r['stage1_tokens']
    # solve a*g/2 + a*p/4 = tok for a (scale), report token share of grid lines
    a = tok / (g / 2 + p / 4) if (g + p) else 0
    rows.append((r['key'], r['mode'], r['correct'], tok, g / max(1, g + p), (a * g / 2) / max(1, tok)))
import statistics as st
print('char share of grid lines: mean %.2f median %.2f' % (st.mean(x[4] for x in rows), st.median(x[4] for x in rows)))
print('est. TOKEN share of grid lines (2 vs 4 chars/token): mean %.2f median %.2f' % (st.mean(x[5] for x in rows), st.median(x[5] for x in rows)))
for m in ('natural', 'forced'):
    s = [x for x in rows if x[1] == m]
    print(m, 'n', len(s), 'token share mean %.2f' % st.mean(x[5] for x in s))
s = [x for x in rows if x[2]]
print('solved n', len(s), 'token share mean %.2f' % st.mean(x[5] for x in s))
tot = sum(x[3] for x in rows)
print('token-weighted grid share over all traces: %.2f' % (sum(x[3] * x[5] for x in rows) / tot))
json.dump([dict(key=k, mode=m, correct=c, tokens=t, grid_char_share=round(gs, 3), grid_tok_share_est=round(ts, 3))
           for k, m, c, t, gs, ts in rows], open('bm2_grid_share.json', 'w'), indent=0)
