"""Refresh ARC-AGI-2 and ARC-AGI-3 forum dumps (read-only Kaggle internal API).
Usage: python -I refresh.py <out_raw_dir> <old_arc2_raw_dir> <old_arc3_raw_dir>
Re-fetches topics that are new or whose lastCommentPostDate is after CUTOFF; copies old JSON otherwise.
"""
import json, os, sys, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call

OUT, OLD2, OLD3 = sys.argv[1], sys.argv[2], sys.argv[3]
CUTOFF = "2026-10-23T12:00"


def forum_id(comp):
    r = call("competitions.CompetitionService", "GetCompetition", {"competitionName": comp})
    return r.get("forumId") or (r.get("competition") or {}).get("forumId")


def list_topics(fid):
    allt = {}
    for sort in [None, "FORUM_TOPICS_SORT_BY_RECENT", "FORUM_TOPICS_SORT_BY_TOP", "FORUM_TOPICS_SORT_BY_MOST_COMMENTS"]:
        for page in range(1, 80):
            body = {"forumId": fid, "page": page}
            if sort:
                body["sortBy"] = sort
            try:
                r = call("discussions.DiscussionsService", "GetTopicListByForumId", body)
            except Exception as e:
                print("ERR", sort, page, str(e)[:200]); break
            ts = r.get("topics", [])
            if not ts:
                break
            for t in ts:
                allt[t["id"]] = {k: t.get(k) for k in ["id", "title", "postDate", "lastCommentPostDate", "commentCount", "votes"]}
                allt[t["id"]]["author"] = (t.get("authorUser") or {}).get("displayName")
                allt[t["id"]]["authorUrl"] = (t.get("authorUser") or {}).get("url")
        print("fid", fid, "sort", sort, "total", len(allt))
    return sorted(allt.values(), key=lambda t: t.get("lastCommentPostDate") or t["postDate"] or "", reverse=True)


for comp, sub, old in [("arc-prize-2026-arc-agi-2", "arc2", OLD2), ("arc-prize-2026-arc-agi-3", "arc3", OLD3)]:
    fid = forum_id(comp)
    print(comp, "forumId", fid)
    idx = list_topics(fid)
    d = os.path.join(OUT, sub)
    os.makedirs(d, exist_ok=True)
    json.dump(idx, open(os.path.join(d, "_index.json"), "w", encoding="utf-8"), indent=1)
    nf = nc = 0
    for t in idx:
        tid = t["id"]
        p_old = os.path.join(old, "%d.json" % tid)
        p_new = os.path.join(d, "%d.json" % tid)
        last = (t.get("lastCommentPostDate") or t.get("postDate") or "")[:16]
        if os.path.exists(p_old) and last < CUTOFF:
            shutil.copyfile(p_old, p_new); nc += 1
            continue
        try:
            r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": tid, "includeComments": True})
        except Exception as e:
            print("ERR", tid, str(e)[:150])
            if os.path.exists(p_old):
                shutil.copyfile(p_old, p_new)
            continue
        json.dump(r, open(p_new, "w", encoding="utf-8"))
        nf += 1
        print("fetched", sub, tid, last, (t.get("title") or "")[:70])
        time.sleep(0.35)
    print(sub, "fetched", nf, "copied", nc, "topics", len(idx))
