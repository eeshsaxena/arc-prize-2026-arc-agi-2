import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
st, t = call("competitions.CompetitionService", "GetCompetition", {"competitionName": "arc-prize-2026-arc-agi-2"})
d = json.loads(t)
fid = d.get("forumId") or d.get("competition", {}).get("forumId")
print("forumId", fid)
topics = []
for page in range(1, 6):
    st, t = call("discussions.DiscussionsService", "GetTopicListByForumId", {"forumId": fid, "page": page, "sort": "RECENT"})
    if st != 200:
        print(st, t[:300]); break
    dd = json.loads(t)
    ts = dd.get("topics", [])
    if page == 1:
        print(list(dd.keys())); print(list(ts[0].keys()) if ts else None)
    topics += ts
    if not ts: break
json.dump(topics, open("forum_topics.json", "w"), indent=0)
for x in topics:
    print(x.get("id"), (x.get("lastCommentPostDate") or x.get("postDate") or "")[:10], x.get("authorUser", {}).get("url"), "|", x.get("title"), "|", x.get("commentCount"))
