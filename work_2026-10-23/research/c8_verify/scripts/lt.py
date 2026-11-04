import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
allt = {}
for sort in [None, "FORUM_TOPICS_SORT_BY_RECENT"]:
    for page in range(1, 40):
        body = {"forumId": 10403419, "page": page}
        if sort: body["sortBy"] = sort
        try:
            r = call("discussions.DiscussionsService", "GetTopicListByForumId", body)
        except Exception as e:
            print("ERR", sort, page, e); break
        ts = r.get("topics", [])
        if not ts: break
        new = 0
        for t in ts:
            if t["id"] not in allt: new += 1
            allt[t["id"]] = {k: t.get(k) for k in ["id","title","postDate","lastCommentPostDate","commentCount","authorType","lastCommenterName"]}
        if new == 0 and page > 2: break
L = sorted(allt.values(), key=lambda t: t.get("lastCommentPostDate") or t["postDate"], reverse=True)
json.dump(L, open(sys.argv[1], "w"), indent=1)
for t in L: print(t["id"], (t.get("lastCommentPostDate") or "")[:16], t["commentCount"], t["title"][:90])
