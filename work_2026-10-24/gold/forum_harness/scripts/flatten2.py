"""Flatten refreshed forum JSON into one message list per forum + a full-text dump.
Usage: python flatten2.py <raw_dir> <lb_csv>
"""
import json, os, sys, csv

RAW, LB = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(LB, encoding="utf-8-sig")))
mem = {}
for r in rows:
    for u in r["TeamMemberUserNames"].split(","):
        u = u.strip().lower()
        if u:
            mem[u] = (int(r["Rank"]), r["TeamName"], float(r["Score"]))

for sub in ["arc2", "arc3"]:
    d = os.path.join(RAW, sub)
    idx = json.load(open(os.path.join(d, "_index.json"), encoding="utf-8"))
    msgs = []

    def walk(m, tid, title, parent, depth):
        a = m.get("author") or {}
        u = (a.get("url") or "").strip("/").lower()
        msgs.append(dict(forum=sub, tid=tid, title=title, mid=m.get("id"), parent=parent, depth=depth, user=u,
                         name=a.get("displayName"), date=(m.get("postDate") or "")[:16],
                         rank_at_post=m.get("competitionRanking"), votes=(m.get("votes") or {}).get("totalVotes", 0),
                         text=m.get("rawMarkdown") or "", authorType=m.get("authorType"), arc2_lb=mem.get(u)))
        for r in m.get("replies") or []:
            walk(r, tid, title, m.get("id"), depth + 1)

    for t in idx:
        p = os.path.join(d, "%d.json" % t["id"])
        if not os.path.exists(p):
            print("missing", sub, t["id"]); continue
        ft = json.load(open(p, encoding="utf-8"))["forumTopic"]
        walk(ft["firstMessage"], t["id"], ft.get("name"), None, 0)
        for c in ft.get("comments") or []:
            walk(c, t["id"], ft.get("name"), ft["firstMessage"].get("id"), 1)
    json.dump(msgs, open(os.path.join(d, "_all_msgs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    with open(os.path.join(d, "_fulltext.txt"), "w", encoding="utf-8") as f:
        cur = None
        for m in msgs:
            if m["tid"] != cur:
                cur = m["tid"]
                f.write("\n\n######## [%s %d] %s\n" % (sub, m["tid"], m["title"]))
            f.write("%s--- %s (%s) | %s | rank_at_post=%s | arc2LB=%s | votes=%s | mid=%s\n" % (
                "  " * m["depth"], m["name"], m["user"], m["date"], m["rank_at_post"], m["arc2_lb"], m["votes"], m["mid"]))
            for line in m["text"].splitlines():
                f.write("  " * m["depth"] + "  " + line + "\n")
    ds = sorted(m["date"] for m in msgs)
    print(sub, "messages", len(msgs), "topics", len(idx), ds[0], ds[-1])
