import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
OUT, CUTOFF = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
r = call("competitions.CompetitionService", "GetCompetition", {"competitionName": "arc-prize-2026-arc-agi-3"})
fid = r.get("forumId") or (r.get("competition") or {}).get("forumId")
allt = {}
for page in range(1, 80):
    rr = call("discussions.DiscussionsService", "GetTopicListByForumId", {"forumId": fid, "page": page})
    ts = rr.get("topics", [])
    if not ts: break
    for t in ts:
        allt[t["id"]] = {k: t.get(k) for k in ["id", "title", "postDate", "lastCommentPostDate", "commentCount"]}
idx = sorted(allt.values(), key=lambda t: t.get("lastCommentPostDate") or t["postDate"] or "", reverse=True)
json.dump(idx, open(os.path.join(OUT, "_index.json"), "w", encoding="utf-8"), indent=1)
for t in idx:
    last = (t.get("lastCommentPostDate") or t.get("postDate") or "")[:16]
    if last < CUTOFF: continue
    for i in range(3):
        try:
            r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": t["id"], "includeComments": True}); break
        except Exception as e:
            print("err", t["id"], str(e)[:80]); time.sleep(4); r = None
    if r:
        json.dump(r, open(os.path.join(OUT, "%d.json" % t["id"]), "w", encoding="utf-8"))
        print("fetched", t["id"], last, (t.get("title") or "")[:80])
    time.sleep(0.4)
print("topics", len(idx))
