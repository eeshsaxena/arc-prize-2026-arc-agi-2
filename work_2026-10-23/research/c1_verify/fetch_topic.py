import requests, json, sys
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36'
s = requests.Session(); s.headers['User-Agent'] = UA
s.get('https://www.kaggle.com/', timeout=30)
tok = s.cookies.get('XSRF-TOKEN')
r = s.post('https://www.kaggle.com/api/i/discussions.DiscussionsService/GetForumTopicById',
           json={'forumTopicId': 750546, 'includeComments': True},
           headers={'x-xsrf-token': tok or '', 'content-type': 'application/json'}, timeout=30)
print(r.status_code)
d = r.json()
json.dump(d, open('topic_750546.json', 'w'), indent=1)
def walk(c, depth=0):
    a = c.get('author', {}) or {}
    msg = c.get('rawMarkdown') or c.get('content') or ''
    if any(x in msg for x in ('35 to 45', '240 tasks', '4 hours')):
        print(depth, a.get('displayName'), c.get('postDate'), '|', msg[:400].replace('\n', ' '))
    for ch in c.get('replies', []) or []:
        walk(ch, depth + 1)
t = d.get('forumTopic', d)
fm = t.get('firstMessage', {})
print('TOPIC', t.get('name'), (fm.get('author') or {}).get('displayName'), fm.get('postDate'))
walk(fm)
for c in t.get('comments', []) or []:
    walk(c)
