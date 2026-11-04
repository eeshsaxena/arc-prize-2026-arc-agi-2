import json, sys
from kapi import call
OUT = sys.argv[1]
allt = {}
for sort in [None, "FORUM_TOPICS_SORT_BY_RECENT", "FORUM_TOPICS_SORT_BY_TOP", "FORUM_TOPICS_SORT_BY_MOST_COMMENTS"]:
    for page in range(1, 60):
        body = {"forumId": 10403419, "page": page}
        if sort: body["sortBy"] = sort
        try:
            r = call("discussions.DiscussionsService", "GetTopicListByForumId", body)
        except Exception as e:
            print("ERR", sort, page, str(e)[:200]); break
        ts = r.get("topics", [])
        if page == 1: print(sort, {k: r[k] for k in r if k != "topics"})
        if not ts: break
        new = 0
        for t in ts:
            if t["id"] not in allt: new += 1
            allt[t["id"]] = {k: t.get(k) for k in ["id","title","postDate","lastCommentPostDate","commentCount","votes","isSticky","authorType","lastCommenterName"]}
            allt[t["id"]]["author"] = (t.get("authorUser") or {}).get("displayName")
            allt[t["id"]]["authorUrl"] = (t.get("authorUser") or {}).get("url")
        print(sort, page, len(ts), "new", new, "total", len(allt))
json.dump(sorted(allt.values(), key=lambda t: t.get("lastCommentPostDate") or t["postDate"], reverse=True), open(OUT, "w", encoding="utf-8"), indent=1)
print("total", len(allt))
