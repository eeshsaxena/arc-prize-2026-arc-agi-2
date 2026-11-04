import requests, json
UA='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36'
r=requests.get('https://arcprize.org/media/data/evaluations.json',headers={'User-Agent':UA},timeout=30)
print(r.status_code, len(r.content))
open('arcprize_evaluations_live_2026-10-23.json','wb').write(r.content)
d=r.json()
for x in d:
    if x.get('modelId','').startswith('alibaba-qwen3-8-27b') and x['datasetId'].startswith('v2'):
        print(x['datasetId'],x['modelId'],x['score'],x.get('costPerTask'))
