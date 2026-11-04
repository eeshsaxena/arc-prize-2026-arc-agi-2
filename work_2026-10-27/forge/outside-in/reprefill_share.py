"""Share of v7 Qwen engine time spent re-prefilling forced commits (prompt + ~61K trace), from real traces.
Cost unit = decode-token equivalents: a prefilled token costs c = (515-121)/1335 = 0.295 decode tokens
(v7 commit log: generation 515 -> 121 tok/s while prefill runs at ~1,335 tok/s; HANDOFF EXP-P note).
Forced answer ~1.5K tokens (v7 answer cap 6,144). In-stream commit (thinking_token_budget) keeps stage-1 KV:
no re-prefill. Outputs/h gain = cost_v7 / cost_instream."""
import json, statistics
P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
c, ans = 0.295, 1500
for scale, lab in ((1.0, 'eval2 prompts'), (0.4, 'hidden-like prompts x0.4 [U]')):
    v7 = ins = re = 0.0
    for r in rows:
        p = r['prompt_tokens'] * scale
        dec = r['stage1_tokens'] + (ans if r['mode'] == 'forced' else 0)
        pre = c * p
        rp = c * (p + r['stage1_tokens']) if r['mode'] == 'forced' else 0.0
        v7 += dec + pre + rp; ins += dec + pre; re += rp
    print(f'{lab:30s} forced {sum(r["mode"]=="forced" for r in rows)}/{len(rows)}; re-prefill share of v7 engine time '
          f'{re/v7:.1%}; outputs/h gain if removed x{v7/ins:.3f}')
