# Read-only Hugging Face public API metadata (no weights). Usage: python -P hf_meta.py OUTDIR
# Writes info_<id>.json (?blobs=true), refs_<id>.json, search_<q>.json and a summary hf_summary.txt.
import json, os, sys, time, re
import requests
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
S = requests.Session(); S.headers['User-Agent'] = 'Mozilla/5.0 (read-only metadata)'
def get(url):
    for i in range(4):
        r = S.get(url, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503):
            time.sleep(3 * (i + 1)); continue
        return {'_error': r.status_code, '_text': r.text[:300]}
    return {'_error': 'retries'}
REPOS = [
    'doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw', 'turboderp/Qwen3.8-Flash-Next-exl3',
    'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF', 'halt95/Qwen3.8-Flash-Next-W4A16-Merlin',
    'halt95/Qwen3.8-27B-W4A16-Merlin', 'albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE',
    'Intel/Qwen3.8-Flash-Next-W4A16-AutoRound', 'bottlecapai/ThinkingCap-Qwen3.8-27B-FP8',
    'Qwen/Qwen3.8-27B-FP8', 'turboderp/Qwen3.8-27B-exl3',
]
SEARCH = ['Flash-Next exl3', 'Flash-Next EXL3', 'Qwen3.8-27B exl3', 'Qwen3.8-27B DFlash', 'Qwen3.8-27B DSpark',
          'Flash-Next DFlash', 'Flash-Next GGUF', 'Flash-Next IQ3', 'Qwen3.8-27B-DFlash2', 'DSpark']
def tag(s): return re.sub(r'[^A-Za-z0-9_.-]+', '_', s)
summ = []
for rid in REPOS:
    d = get('https://huggingface.co/api/models/%s?blobs=true' % rid)
    json.dump(d, open(os.path.join(out, 'info_%s.json' % tag(rid)), 'w', encoding='utf-8'), indent=1)
    refs = get('https://huggingface.co/api/models/%s/refs' % rid)
    json.dump(refs, open(os.path.join(out, 'refs_%s.json' % tag(rid)), 'w', encoding='utf-8'), indent=1)
    if '_error' in d:
        summ.append('### %s ERROR %s %s' % (rid, d['_error'], d.get('_text', '')[:120])); continue
    sib = d.get('siblings', [])
    tot = sum((s.get('size') or 0) for s in sib)
    card = d.get('cardData') or {}
    summ.append('### %s sha=%s lastModified=%s created=%s gated=%s private=%s license=%s downloads=%s files=%d total_bytes=%d' % (
        rid, (d.get('sha') or '')[:12], d.get('lastModified'), d.get('createdAt'), d.get('gated'), d.get('private'),
        card.get('license'), d.get('downloads'), len(sib), tot))
    for s in sib:
        if (s.get('size') or 0) > 50_000_000 or s['rfilename'].endswith(('.json', '.md')) and (s.get('size') or 0) < 200000:
            summ.append('   %s %s' % (s['rfilename'], s.get('size')))
    if isinstance(refs, dict):
        br = [b.get('name') for b in refs.get('branches', [])]
        summ.append('   branches: %s' % br)
    time.sleep(1.0)
for q in SEARCH:
    d = get('https://huggingface.co/api/models?search=%s&limit=60&sort=lastModified&direction=-1' % requests.utils.quote(q))
    json.dump(d, open(os.path.join(out, 'search_%s.json' % tag(q)), 'w', encoding='utf-8'), indent=1)
    summ.append('### search "%s": %s' % (q, ', '.join('%s(%s)' % (m.get('id'), (m.get('lastModified') or m.get('createdAt') or '')[:10]) for m in (d if isinstance(d, list) else []))))
    time.sleep(1.0)
open(os.path.join(out, 'hf_summary.txt'), 'w', encoding='utf-8').write('\n'.join(summ) + '\n')
print('\n'.join(summ))
