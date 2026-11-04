import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
OUT = sys.argv[1]
allt = {}
for sort in [None, "FORUM_TOPICS_SORT_BY_RECENT"]:
    for page in range(1, 6):
        body = {"forumId": 10403419, "page": page}
        if sort: body["sortBy"] = sort
        st, t = call("discussions.DiscussionsService", "GetTopicListByForumId", body)
        if st != 200: print("ERR", st, t[:200]); break
        r = json.loads(t); ts = r.get("topics", [])
        if not ts: break
        for x in ts:
            allt[x["id"]] = {k: x.get(k) for k in ["id","title","postDate","lastCommentPostDate","commentCount","votes","lastCommenterName"]}
            allt[x["id"]]["author"] = (x.get("authorUser") or {}).get("displayName")
            allt[x["id"]]["authorUrl"] = (x.get("authorUser") or {}).get("url")
        print(sort, page, len(ts))
L = sorted(allt.values(), key=lambda t: t.get("lastCommentPostDate") or t["postDate"], reverse=True)
json.dump(L, open(OUT, "w"), indent=1)
for t in L[:40]:
    print(t["id"], (t["postDate"] or "")[:16], (t.get("lastCommentPostDate") or "")[:16], t.get("commentCount"), t.get("votes"), t["author"], "|", t["title"], "| last:", t.get("lastCommenterName"))
