import sys, json, os, time
sys.path.insert(0, r"C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/forum/scripts")
from kapi import call
OUT = os.path.dirname(os.path.abspath(__file__)) + "/raw"
def who(m):
    a = m.get("author") or {}
    return "%s (%s)" % (a.get("displayName"), (a.get("url") or "").strip("/"))
def render(m, depth, out):
    pad = "    " * depth
    out.append("%s--- [%s] %s | %s | rank=%s | msgid=%s" % (pad, m.get("authorType"), who(m), (m.get("postDate") or "")[:16], m.get("competitionRanking"), m.get("id")))
    for line in (m.get("rawMarkdown") or "").splitlines():
        out.append(pad + line)
    for r in m.get("replies") or []:
        render(r, depth + 1, out)
for tid in map(int, sys.argv[1:]):
    r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": tid, "includeComments": True})
    json.dump(r, open(OUT + "/%d.json" % tid, "w", encoding="utf-8"), indent=1)
    ft = r["forumTopic"]
    out = ["# [%d] %s" % (tid, ft.get("name")), "url https://www.kaggle.com%s" % ft.get("url"), ""]
    render(ft["firstMessage"], 0, out)
    for c in sorted(ft.get("comments") or [], key=lambda c: c.get("postDate") or ""):
        render(c, 0, out)
    open(OUT + "/%d.txt" % tid, "w", encoding="utf-8").write("\n".join(out))
    print(tid, len(ft.get("comments") or []))
    time.sleep(0.5)
