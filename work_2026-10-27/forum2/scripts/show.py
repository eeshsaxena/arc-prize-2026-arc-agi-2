import json, sys
msgs = json.load(open(sys.argv[1], encoding="utf-8"))
byid = {m["mid"]: m for m in msgs}
users = set(sys.argv[2].split(","))
ctx = len(sys.argv) > 3 and sys.argv[3] == "ctx"
sel = [m for m in msgs if m["user"] in users]
for m in sorted(sel, key=lambda m: m["date"]):
    print("=" * 6, "[%s] %s | %s (%s) %s | rank_at_post=%s votes=%s mid=%s parent=%s" % (m["tid"], m["title"][:60], m["name"], m["user"], m["date"], m["rank_at_post"], m["votes"], m["mid"], m["parent"]))
    if ctx and m["parent"] in byid and byid[m["parent"]]["depth"] >= 1:
        p = byid[m["parent"]]
        print("   >> replying to %s (%s): %s" % (p["name"], p["date"], p["text"][:400].replace("\n", " ")))
    print(m["text"])
