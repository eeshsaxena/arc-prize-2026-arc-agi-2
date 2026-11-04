import sys, json, os
sys.path.insert(0, r"C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/forum/scripts")
from kapi import call
OUT = os.path.dirname(os.path.abspath(__file__)) + "/raw"
# recent topics
r = call("discussions.DiscussionsService", "GetTopicListByForumId", {"forumId": 10403419, "page": 1})
ts = r.get("topics", [])
rows = [{k: t.get(k) for k in ["id","title","postDate","lastCommentPostDate","commentCount"]} for t in ts]
json.dump(rows, open(OUT + "/recent_topics.json", "w", encoding="utf-8"), indent=1)
for t in rows[:25]:
    print(t["id"], (t.get("lastCommentPostDate") or "")[:16], t["commentCount"], t["title"][:80])
