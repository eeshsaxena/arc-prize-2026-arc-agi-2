import json, sys
sys.path.insert(0, r"C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/forum/scripts")
from kapi import call
def walk(m, depth, out):
    a = m.get("author") or {}
    out.append("%s[%s] %s | %s | rank=%s | msgid=%s" % ("  "*depth, m.get("authorType"), a.get("displayName"), (m.get("postDate") or "")[:16], m.get("competitionRanking"), m.get("id")))
    for line in (m.get("rawMarkdown") or "").splitlines():
        out.append("  "*depth + "  " + line)
    for r in m.get("replies") or []:
        walk(r, depth+1, out)
for tid in map(int, sys.argv[1:]):
    r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": tid, "includeComments": True})
    json.dump(r, open("topic_%d.json" % tid, "w", encoding="utf-8"), indent=1)
    ft = r["forumTopic"]; out = ["# [%d] %s" % (tid, ft.get("name"))]
    walk(ft["firstMessage"], 0, out)
    for c in sorted(ft.get("comments") or [], key=lambda c: c.get("postDate") or ""):
        walk(c, 0, out)
    open("topic_%d.txt" % tid, "w", encoding="utf-8").write("\n".join(out))
    print(tid, "messages:", sum(1 for l in out if l.lstrip().startswith("[")))
