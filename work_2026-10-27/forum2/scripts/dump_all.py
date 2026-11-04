import json, sys, os, time
from kapi import call
RAW = sys.argv[1]
idx = json.load(open(os.path.join(RAW, "_index.json"), encoding="utf-8"))
def who(m):
    a = m.get("author") or {}
    return "%s (%s)" % (a.get("displayName"), (a.get("url") or "").strip("/"))
def render(m, depth, out):
    pad = "    " * depth
    out.append("%s--- [%s] %s | %s | rank=%s | votes=%s | msgid=%s" % (pad, m.get("authorType"), who(m), (m.get("postDate") or "")[:16], m.get("competitionRanking"), (m.get("votes") or {}).get("totalVotes", 0), m.get("id")))
    for line in (m.get("rawMarkdown") or "").splitlines():
        out.append(pad + line)
    for r in m.get("replies") or []:
        render(r, depth + 1, out)
n = 0
for t in idx:
    tid = t["id"]
    try:
        r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": tid, "includeComments": True})
    except Exception as e:
        print("ERR", tid, str(e)[:200]); continue
    json.dump(r, open(os.path.join(RAW, "%d.json" % tid), "w", encoding="utf-8"), indent=1)
    ft = r["forumTopic"]
    out = ["# [%d] %s" % (tid, ft.get("name")), "author: %s (%s) | posted %s | votes %s | url https://www.kaggle.com%s" % (ft.get("authorUserDisplayName"), ft.get("authorUserName"), ft.get("postDate", "")[:16], ft.get("totalVotes"), ft.get("url")), ""]
    render(ft["firstMessage"], 0, out)
    out.append("")
    out.append("## COMMENTS (%d top-level)" % len(ft.get("comments") or []))
    for c in sorted(ft.get("comments") or [], key=lambda c: c.get("postDate") or ""):
        render(c, 0, out)
    open(os.path.join(RAW, "%d.txt" % tid), "w", encoding="utf-8").write("\n".join(out))
    n += 1
    print(tid, len(ft.get("comments") or []), (ft.get("name") or "")[:70])
    time.sleep(0.4)
print("dumped", n)
