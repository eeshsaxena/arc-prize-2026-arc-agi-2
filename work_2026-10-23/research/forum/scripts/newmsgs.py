import json, sys, os
RAW = sys.argv[1]; since = sys.argv[2]; ids = sys.argv[3:]
def walk(m, out):
    out.append(m)
    for r in m.get("replies") or []: walk(r, out)
for tid in ids:
    ft = json.load(open(os.path.join(RAW, tid + ".json"), encoding="utf-8"))["forumTopic"]
    ms = []
    walk(ft["firstMessage"], ms)
    for c in ft.get("comments") or []: walk(c, ms)
    ms = [m for m in ms if (m.get("postDate") or "") >= since]
    print("=" * 10, tid, ft["name"], "| new msgs:", len(ms))
    for m in sorted(ms, key=lambda m: m["postDate"]):
        a = m.get("author") or {}
        print("--- %s (%s) %s rank=%s" % (a.get("displayName"), (a.get("url") or "").strip("/"), m["postDate"][:16], m.get("competitionRanking")))
        print(m.get("rawMarkdown") or "")
