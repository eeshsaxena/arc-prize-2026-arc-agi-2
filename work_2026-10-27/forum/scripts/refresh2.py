"""Refresh ARC-AGI-2 forum dump (read-only). Usage: python -I refresh2.py <out_dir> <old_dir> <cutoff>"""
import json, os, sys, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
OUT, OLD, CUTOFF = sys.argv[1], sys.argv[2], sys.argv[3]
r = call("competitions.CompetitionService", "GetCompetition", {"competitionName": "arc-prize-2026-arc-agi-2"})
json.dump(r, open(os.path.join(OUT, "_getcompetition.json"), "w", encoding="utf-8"), indent=1)
fid = r.get("forumId") or (r.get("competition") or {}).get("forumId")
print("forumId", fid)
allt = {}
for page in range(1, 80):
    rr = call("discussions.DiscussionsService", "GetTopicListByForumId", {"forumId": fid, "page": page})
    ts = rr.get("topics", [])
    if page == 1: print({k: rr[k] for k in rr if k != "topics"})
    if not ts: break
    for t in ts:
        allt[t["id"]] = {k: t.get(k) for k in ["id", "title", "postDate", "lastCommentPostDate", "commentCount", "votes", "isSticky", "authorType", "lastCommenterName"]}
        allt[t["id"]]["author"] = (t.get("authorUser") or {}).get("displayName")
        allt[t["id"]]["authorUrl"] = (t.get("authorUser") or {}).get("url")
    print("page", page, len(ts), "total", len(allt))
idx = sorted(allt.values(), key=lambda t: t.get("lastCommentPostDate") or t["postDate"] or "", reverse=True)
json.dump(idx, open(os.path.join(OUT, "_index.json"), "w", encoding="utf-8"), indent=1)
nf = nc = 0
for t in idx:
    tid = t["id"]
    p_old = os.path.join(OLD, "%d.json" % tid); p_new = os.path.join(OUT, "%d.json" % tid)
    last = (t.get("lastCommentPostDate") or t.get("postDate") or "")[:16]
    if os.path.exists(p_old) and last < CUTOFF:
        shutil.copyfile(p_old, p_new); nc += 1; continue
    try:
        r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": tid, "includeComments": True})
    except Exception as e:
        print("ERR", tid, str(e)[:150])
        if os.path.exists(p_old): shutil.copyfile(p_old, p_new)
        continue
    json.dump(r, open(p_new, "w", encoding="utf-8"))
    nf += 1
    print("fetched", tid, last, t.get("postDate", "")[:16], (t.get("title") or "")[:80])
    time.sleep(0.35)
print("fetched", nf, "copied", nc, "topics", len(idx))
