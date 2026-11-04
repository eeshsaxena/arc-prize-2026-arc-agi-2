import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
out = open(sys.argv[2], "w", encoding="utf-8")
ft = d["forumTopic"]
out.write(f"TOPIC {ft.get('id')}: {ft.get('name')} | author {ft.get('authorUserDisplayName')} (@{ft.get('authorUserName')}) {ft.get('postDate')} msgs={ft.get('totalMessages')}\n")
def walk(c, depth=0):
    a = c.get("author", {}) or {}
    v = c.get("votes", {}) or {}
    out.write("\n" + "  "*depth + f"--- [{c.get('id')}] {a.get('displayName')} ({a.get('url')}) {c.get('postDate')} rank={c.get('competitionRanking')} votes={v.get('totalVotes')}\n")
    for line in (c.get("rawMarkdown") or "").splitlines():
        out.write("  "*depth + "  | " + line + "\n")
    for r in c.get("replies", []) or []:
        walk(r, depth+1)
fm = ft.get("firstMessage")
if fm:
    out.write("FIRST MESSAGE:")
    walk(fm)
for c in ft.get("comments", []) or []:
    walk(c)
