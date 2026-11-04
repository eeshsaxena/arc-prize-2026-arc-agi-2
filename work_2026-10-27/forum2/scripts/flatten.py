import json, os, sys, csv, re
RAW = sys.argv[1]; LB = sys.argv[2]; OUT = sys.argv[3]
rows = list(csv.DictReader(open(LB, encoding="utf-8-sig")))
mem = {}
for r in rows[:100]:
    for u in r["TeamMemberUserNames"].split(","):
        u = u.strip().lower()
        if u: mem[u] = (int(r["Rank"]), r["TeamName"], float(r["Score"]))
idx = json.load(open(os.path.join(RAW, "_index.json"), encoding="utf-8"))
msgs = []
def walk(m, tid, title, parent, depth):
    a = m.get("author") or {}
    u = (a.get("url") or "").strip("/").lower()
    rec = dict(tid=tid, title=title, mid=m.get("id"), parent=parent, depth=depth, user=u, name=a.get("displayName"),
               date=(m.get("postDate") or "")[:16], rank_at_post=m.get("competitionRanking"), votes=(m.get("votes") or {}).get("totalVotes", 0),
               text=m.get("rawMarkdown") or "", authorType=m.get("authorType"), tier=a.get("tier") or a.get("performanceTier"))
    rec["lb"] = mem.get(u)
    msgs.append(rec)
    for r in m.get("replies") or []:
        walk(r, tid, title, m.get("id"), depth + 1)
for t in idx:
    p = os.path.join(RAW, "%d.json" % t["id"])
    ft = json.load(open(p, encoding="utf-8"))["forumTopic"]
    walk(ft["firstMessage"], t["id"], ft.get("name"), None, 0)
    for c in ft.get("comments") or []:
        walk(c, t["id"], ft.get("name"), ft["firstMessage"].get("id"), 1)
json.dump(msgs, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("messages", len(msgs), "topics", len(idx))
byid = {m["mid"]: m for m in msgs}
top = [m for m in msgs if m["lb"]]
print("top100-member messages", len(top))
from collections import Counter
c = Counter((m["lb"][0], m["user"], m["lb"][1], m["lb"][2]) for m in top)
for k, v in sorted(c.items()): print(k, v)
