import json, os, sys, glob
D, CUT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
msgs = []
def walk(m, tid, title, parent, depth):
    a = m.get("author") or {}
    msgs.append(dict(tid=tid, title=title, mid=m.get("id"), parent=parent, depth=depth,
        user=(a.get("url") or "").strip("/"), name=a.get("displayName"), tier=a.get("tier") or a.get("performanceTier"),
        date=(m.get("postDate") or "")[:16], rank=m.get("competitionRanking"), votes=(m.get("votes") or {}).get("totalVotes", 0),
        authorType=m.get("authorType"), text=m.get("rawMarkdown") or m.get("content") or ""))
    for r in m.get("replies") or []:
        walk(r, tid, title, m.get("id"), depth + 1)
for p in glob.glob(os.path.join(D, "[0-9]*.json")):
    ft = json.load(open(p, encoding="utf-8"))["forumTopic"]
    tid = ft["id"]
    walk(ft["firstMessage"], tid, ft.get("name"), None, 0)
    for c in ft.get("comments") or []:
        walk(c, tid, ft.get("name"), ft["firstMessage"].get("id"), 1)
json.dump(msgs, open(OUT + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
byid = {m["mid"]: m for m in msgs}
new = [m for m in msgs if m["date"] >= CUT]
tids = sorted({m["tid"] for m in new}, key=lambda t: max(m["date"] for m in new if m["tid"] == t))
out = []
for t in tids:
    allm = [m for m in msgs if m["tid"] == t]
    first = [m for m in allm if m["depth"] == 0][0]
    out.append("#" * 100)
    out.append("# TOPIC %d: %s | started %s by %s (%s) | total msgs %d, new %d" % (t, first["title"], first["date"], first["name"], first["user"], len(allm), sum(1 for m in allm if m["date"] >= CUT)))
    if first["date"] < CUT:
        out.append("## [first msg, OLD, truncated] " + first["text"][:1500])
    for m in sorted(allm, key=lambda m: m["date"]):
        if m["date"] < CUT and m["depth"] > 0:
            continue
        if m["date"] < CUT: continue
        out.append("=" * 8 + " %s | %s (%s) %s | rank=%s votes=%s depth=%d mid=%s" % (m["date"], m["name"], m["user"], m["authorType"], m["rank"], m["votes"], m["depth"], m["mid"]))
        if m["parent"] in byid and byid[m["parent"]]["depth"] >= 1:
            p = byid[m["parent"]]
            out.append("   >> reply to %s (%s): %s" % (p["name"], p["date"], p["text"][:500].replace("\n", " ")))
        out.append(m["text"])
open(OUT + ".txt", "w", encoding="utf-8").write("\n".join(out))
print("all msgs", len(msgs), "new", len(new), "topics", len(tids))
