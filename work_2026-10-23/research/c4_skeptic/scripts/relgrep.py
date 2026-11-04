import json, re, sys
sys.stdout.reconfigure(encoding='utf-8')
d = json.load(open(sys.argv[1], encoding='utf-8'))
pat = re.compile(sys.argv[2])
for r in d:
    body = r.get('body') or ''
    for line in body.splitlines():
        for m in pat.finditer(line):
            s = max(0, m.start() - 250); e = min(len(line), m.end() + 250)
            print(r['tag_name'], '|', line[s:e].strip())
