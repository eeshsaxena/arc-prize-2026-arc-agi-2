import json, sys, os, re, html
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
def strip(s):
    s = re.sub(r"<[^>]+>", " ", s or "")
    return html.unescape(re.sub(r"\s+", " ", s)).strip()
for tid in sys.argv[1:]:
    st, t = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": int(tid), "includeComments": True})
    d = json.loads(t)
    open(f"topic_{tid}.json", "w", encoding="utf-8").write(t)
    top = d.get("forumTopic", d)
    out = []
    def walk(msg, depth=0):
        a = msg.get("author", {}) or {}
        out.append(f"{'  '*depth}[{(msg.get('postDate') or '')[:16]}] {a.get('displayName')} (@{(a.get('url') or '').strip('/')}) votes={msg.get('votes', {}).get('totalVotes') if isinstance(msg.get('votes'), dict) else msg.get('votes')}: {strip(msg.get('content') or msg.get('rawMarkdown'))}")
        for r in msg.get("replies", []) or []:
            walk(r, depth + 1)
    fm = top.get("firstMessage") or {}
    out.insert(0, f"TOPIC {tid}: {top.get('name') or top.get('title')}")
    walk(fm)
    for c in top.get("comments", []) or []:
        walk(c, 1)
    open(f"topic_{tid}.txt", "w", encoding="utf-8").write("\n".join(out))
    print(tid, len(out), "messages; keys", list(top.keys())[:20])
