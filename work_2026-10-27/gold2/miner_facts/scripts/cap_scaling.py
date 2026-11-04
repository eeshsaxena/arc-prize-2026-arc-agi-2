"""Counterfactual: what happens to per-output solves if a model thinks s x longer than Qwen3.8-27B
under the same 61,440-token thinking cap (forced commit). Uses our own 27B traces only.
Inputs (read-only): work_2026-10-27/gold_rental/kit/g2c_traces.jsonl (48), work_2026-10-27/meas1/holdout_traces.jsonl (56),
work_2026-10-27/meas1/holdout_replay.jsonl (56 x caps 32,768 / 45,056).
Model [M]: S_new(cap) = q * S_27B(cap / s); q = quality ratio at unconstrained budget (unknown, from proxies)."""
import json, statistics as st, sys
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
g2c = [json.loads(l) for l in open(R + 'gold_rental/kit/g2c_traces.jsonl')]
ho = [json.loads(l) for l in open(R + 'meas1/holdout_traces.jsonl')]
rep = [json.loads(l) for l in open(R + 'meas1/holdout_replay.jsonl')]
allt = g2c + ho
CAP = 61440
nat = [x for x in allt if x['mode'] == 'natural']
cap_hit = [x for x in allt if x['mode'] != 'natural']
print('27B traces n=%d, correct=%d (%.1f%%)' % (len(allt), sum(x['correct'] for x in allt), 100 * sum(x['correct'] for x in allt) / len(allt)))
print('  natural close n=%d correct=%d ; capped/forced n=%d correct=%d (forced-commit hit rate %.1f%%)' % (
    len(nat), sum(x['correct'] for x in nat), len(cap_hit), sum(x['correct'] for x in cap_hit), 100 * sum(x['correct'] for x in cap_hit) / len(cap_hit)))
print('  mean stage1 tokens all %.0f, natural median %.0f, natural-correct median %.0f, p75 %.0f' % (
    st.mean(x['stage1_tokens'] for x in allt), st.median(x['stage1_tokens'] for x in nat),
    st.median(x['stage1_tokens'] for x in nat if x['correct']), sorted(x['stage1_tokens'] for x in nat if x['correct'])[int(0.75 * sum(x['correct'] for x in nat))]))
print('  mean prompt tokens %.0f' % st.mean(x['prompt_tokens'] for x in allt))
# replay curve on holdout
by = {}
for x in rep:
    by.setdefault(x.get('kind', x.get('cap')), []).append(x)
for k, v in sorted(by.items(), key=lambda kv: str(kv[0])):
    print('  replay', k, 'n', len(v), 'correct', sum(bool(y['correct']) for y in v), 'mean tokens', round(st.mean(y.get('tokens', 0) for y in v)))
h61 = sum(x['correct'] for x in ho)
print('  holdout @61,440 correct', h61, '/', len(ho))
fc_rate = sum(x['correct'] for x in cap_hit) / len(cap_hit)
def s27_at(c):
    """Natural-length model on all 104 traces: a natural trace of length L survives a cap c if L<=c; otherwise it
    becomes a forced commit with the measured forced-commit hit rate. Capped traces stay forced commits."""
    tot = 0.0
    for x in allt:
        if x['mode'] == 'natural' and x['stage1_tokens'] <= c:
            tot += 1 if x['correct'] else 0
        else:
            tot += fc_rate
    return tot
base = s27_at(CAP)
print('\nNatural-length model check: S27(61,440)=%.1f vs observed %d' % (base, sum(x['correct'] for x in allt)))
for c in (32768, 40960, 45056, 61440):
    print('  S27(%d) = %.1f  (%.2f of S27(61,440))' % (c, s27_at(c), s27_at(c) / base))
print('\nPer-output solves of a model that thinks s x longer, same 61,440 cap, relative to 27B (= q * S27(61440/s)/S27(61440)):')
for s in (1.0, 1.25, 1.5, 1.6):
    r = s27_at(CAP / s) / base
    print('  s=%.2f: truncation factor %.2f ; break-even q = %.2f ; q=1.15 -> %.2f ; q=1.30 -> %.2f ; q=1.50 -> %.2f' % (s, r, 1 / r, 1.15 * r, 1.30 * r, 1.50 * r))

print('\nMean stage-1 tokens per output under scaling s (natural L -> s*L, capped stay capped), cap C:')
for C in (61440, 81920 - 7181 - 2048, 92160):
    for s in (1.0, 1.5, 1.6):
        m = st.mean(min(s * x['stage1_tokens'], C) if x['mode'] == 'natural' else C for x in allt)
        print('  C=%d s=%.1f mean stage1 %.0f (%.2fx of 27B at 61,440 = %.0f)' % (C, s, m, m / st.mean(x['stage1_tokens'] for x in allt), st.mean(x['stage1_tokens'] for x in allt)))
# empirical truncation factor from the holdout replay (actual re-runs at lower caps, same 56 keys)
print('\nEmpirical holdout replay truncation: 32,768 -> 11/17 = %.2f ; 45,056 -> 13/17 = %.2f ; linear interp at 40,960 = %.2f' % (
    11 / 17, 13 / 17, (11 + (13 - 11) * (40960 - 32768) / (45056 - 32768)) / 17))
