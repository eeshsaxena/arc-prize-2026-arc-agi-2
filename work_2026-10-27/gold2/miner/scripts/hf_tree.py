# Read-only HF tree listing per branch (sizes only). Usage: python -P hf_tree.py OUTDIR repo branch [branch...]
import json, os, sys, time, requests
out, repo, brs = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
S = requests.Session(); S.headers['User-Agent'] = 'Mozilla/5.0 (read-only metadata)'
for b in brs:
    r = S.get('https://huggingface.co/api/models/%s/tree/%s?recursive=1' % (repo, requests.utils.quote(b, safe='')), timeout=60)
    d = r.json() if r.status_code == 200 else {'_error': r.status_code}
    json.dump(d, open(os.path.join(out, 'tree_%s__%s.json' % (repo.replace('/', '_'), b)), 'w'), indent=1)
    if isinstance(d, list):
        tot = sum(x.get('size', 0) for x in d if x.get('type') == 'file')
        big = [(x['path'], x.get('size')) for x in d if x.get('type') == 'file' and x.get('size', 0) > 100_000_000]
        ng = sum(s for p, s in big if 'ngram' in p)
        print('%s@%s total=%d (%.1f GB) ngram=%.1f GB nonngram=%.1f GB files=%d' % (repo, b, tot, tot/1e9, ng/1e9, (tot-ng)/1e9, len(d)))
        for p, s in big: print('    ', p, s)
    else:
        print(repo, b, d)
    time.sleep(0.7)
