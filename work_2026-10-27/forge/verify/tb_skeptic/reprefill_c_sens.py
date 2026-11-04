"""tb_skeptic: outside-in reprefill_share.py re-run with the decode-displacement factor c re-read from the EXP-T
real-cap server log (each ~70K forced-commit prefill drops gen ~310 -> ~30 tok/s for ~60 s => c ~0.24), plus the
lever's 0.295 and a low 0.20. Same 104 G2c + MEAS-1 holdout traces, answer 1,500."""
import json
P = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
ans = 1500
for c in (0.20, 0.24, 0.295):
    for scale in (1.0, 0.4):
        v7 = ins = 0.0
        for r in rows:
            p = r['prompt_tokens'] * scale
            dec = r['stage1_tokens'] + (ans if r['mode'] == 'forced' else 0)
            rp = c * (p + r['stage1_tokens']) if r['mode'] == 'forced' else 0.0
            v7 += dec + c * p + rp; ins += dec + c * p
        print(f"c {c:.3f} prompts x{scale}: re-prefill share {1 - ins / v7:.1%}; outputs/h x{v7 / ins:.3f}")
