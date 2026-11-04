import json, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
OUT = sys.argv[1]; ids = [int(x) for x in sys.argv[2:]]
def who(m):
    a = m.get("author") or {}
    return "%s (%s)" % (a.get("displayName"), (a.get("url") or "").strip("/"))
def render(m, depth, out):
    pad = "    " * depth
    v = (m.get("votes") or {}).get("totalVotes", 0)
    out.append("%s--- %s | %s | rank=%s | votes=%s | msgid=%s" % (pad, who(m), (m.get("postDate") or "")[:19], m.get("competitionRanking"), v, m.get("id")))
    for line in (m.get("rawMarkdown") or "").splitlines():
        out.append(pad + line)
    for r in m.get("replies") or []:
        render(r, depth + 1, out)
for tid in ids:
    r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": tid, "includeComments": True})
    json.dump(r, open(os.path.join(OUT, "%d.json" % tid), "w", encoding="utf-8"), indent=1)
    ft = r["forumTopic"]
    out = ["# [%d] %s" % (tid, ft.get("name")), "fetched %s" % time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())]
    render(ft["firstMessage"], 0, out)
    for c in sorted(ft.get("comments") or [], key=lambda c: c.get("postDate") or ""):
        render(c, 0, out)
    open(os.path.join(OUT, "%d.txt" % tid), "w", encoding="utf-8").write("\n".join(out))
    print(tid, len(ft.get("comments") or []), ft.get("name")[:80])
    time.sleep(0.5)
