import json, re, sys, csv
msgs = json.load(open('../raw/_all_msgs.json', encoding='utf-8'))
rows = list(csv.DictReader(open('../lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-23T15_30_21.csv', encoding='utf-8-sig')))
mem = {}
for r in rows:
    for u in r['TeamMemberUserNames'].split(','):
        mem[u.strip().lower()] = (int(r['Rank']), float(r['Score']), r['TeamName'])
KW = [r'attempt', r'vot', r'majority', r'self[- ]?consisten', r'verif', r'train(ing)? pair', r'\bcode\b', r'python', r'program', r'augment', r'rotat', r'transpos', r'colou?r perm', r'dihedral', r'ensembl', r'sampl', r'temperat', r'budget', r'early[- ]?stop', r'max_tokens', r'qwen ?3\.8', r'27b', r'vllm', r'sglang', r'specul', r'tok/s', r'tok(en)?s? ?/ ?s', r'tps', r'minute', r'hour', r'repl', r'harness', r'agent', r'distill', r'flash', r'mtp', r'eagle', r'lora', r'sft', r'\brl\b', r'rollout', r'pass@', r'cv\b', r'concurren', r'kv', r'context', r'quant', r'awq', r'gptq', r'int4', r'fp8', r'4b\b', r'8b\b', r'14b', r'32b', r'gemma', r'nemotron', r'gpt-oss', r'thinking', r'reasoning']
byid = {m['mid']: m for m in msgs}
out = []
for m in sorted(msgs, key=lambda m: m['date']):
    t = m['text'].lower()
    hits = [k for k in KW if re.search(k, t)]
    p = byid.get(m['parent'])
    repl_top = p and p['user'] in mem and mem[p['user']][0] <= 100
    me = mem.get(m['user'])
    if hits or repl_top:
        out.append((m, hits, me, p if repl_top else None))
print(len(out))
with open('../raw/kw_hits.txt', 'w', encoding='utf-8') as f:
    for m, hits, me, p in out:
        f.write("=" * 6 + " [%s] %s | %s (%s) LB=%s | %s | votes=%s mid=%s\n" % (m['tid'], m['title'][:55], m['name'], m['user'], me, m['date'], m['votes'], m['mid']))
        f.write("   kw: %s%s\n" % (",".join(hits), (" | REPLY TO top100 %s (%s)" % (p['name'], mem[p['user']][:2])) if p else ""))
        f.write(m['text'][:3000] + "\n")
