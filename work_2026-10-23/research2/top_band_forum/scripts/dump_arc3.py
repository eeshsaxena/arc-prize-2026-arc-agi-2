import json, os, time
from kapi import call
RAW = "../raw/arc3"
idx = json.load(open(os.path.join(RAW, "_index.json"), encoding="utf-8"))
msgs = []
def walk(m, tid, title, parent, depth):
    a = m.get("author") or {}
    msgs.append(dict(tid=tid, title=title, mid=m.get("id"), parent=parent, depth=depth, user=(a.get("url") or "").strip("/").lower(), name=a.get("displayName"), date=(m.get("postDate") or "")[:16], rank_at_post=m.get("competitionRanking"), votes=(m.get("votes") or {}).get("totalVotes", 0), text=m.get("rawMarkdown") or ""))
    for r in m.get("replies") or []:
        walk(r, tid, title, m.get("id"), depth + 1)
for t in idx:
    tid = t["id"]; p = os.path.join(RAW, "%d.json" % tid)
    if not os.path.exists(p):
        try:
            r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": tid, "includeComments": True})
        except Exception as e:
            print("ERR", tid, str(e)[:100]); continue
        json.dump(r, open(p, "w", encoding="utf-8"))
        time.sleep(0.35)
    ft = json.load(open(p, encoding="utf-8"))["forumTopic"]
    walk(ft["firstMessage"], tid, ft.get("name"), None, 0)
    for c in ft.get("comments") or []:
        walk(c, tid, ft.get("name"), ft["firstMessage"].get("id"), 1)
json.dump(msgs, open(os.path.join(RAW, "_all_msgs.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("arc3 messages", len(msgs))
