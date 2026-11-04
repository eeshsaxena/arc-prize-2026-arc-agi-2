import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
r = call("discussions.DiscussionsService", "GetTopicListByForumId", {"forumId": 10403419, "page": 1})
ts = r.get("topics", [])
json.dump(ts, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
for t in ts[:25]:
    print(t["id"], (t.get("postDate") or "")[:16], (t.get("lastCommentPostDate") or "")[:16], t.get("commentCount"), (t.get("authorUser") or {}).get("displayName"), "|", t.get("title")[:90])
