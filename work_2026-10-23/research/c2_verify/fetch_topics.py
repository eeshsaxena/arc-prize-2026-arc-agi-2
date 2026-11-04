import requests, json, sys
UA='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36'
s=requests.Session(); s.headers['User-Agent']=UA
s.get('https://www.kaggle.com/',timeout=30)
tok=s.cookies.get('XSRF-TOKEN')
H={'x-xsrf-token':tok,'content-type':'application/json','User-Agent':UA}
def walk(c, out, depth=0):
    a=(c.get('author') or {}).get('displayName')
    out.append(('  '*depth)+f"[{c.get('postDate')}] {a}: {(c.get('content') or c.get('rawMarkdown') or '')[:400]}")
    for r in c.get('replies') or []:
        walk(r,out,depth+1)
for tid in [int(x) for x in sys.argv[1:]] or (750546, 748082):
    r=s.post('https://www.kaggle.com/api/i/discussions.DiscussionsService/GetForumTopicById',headers=H,data=json.dumps({'forumTopicId':tid,'includeComments':True}),timeout=30)
    print(tid, r.status_code)
    d=r.json(); open(f'topic_{tid}_live.json','w',encoding='utf-8').write(json.dumps(d))
    t=d.get('forumTopic') or d
    out=[]
    fm=t.get('firstMessage') or {}
    out.append(f"TOPIC {t.get('name')} first: [{fm.get('postDate')}] {(fm.get('author') or {}).get('displayName')}: {(fm.get('rawMarkdown') or fm.get('content') or '')[:400]}")
    for c in t.get('comments') or []:
        walk(c,out,1)
    open(f'topic_{tid}_live.txt','w',encoding='utf-8').write('\n'.join(out))
    print('\n'.join(x for x in out if any(n in x for n in ('Anil','Darren','Bushi','mikelou1','Hi')))[:4000])
