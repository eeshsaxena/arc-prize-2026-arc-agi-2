import requests, json, sys, os
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
s = requests.Session(); s.headers["User-Agent"] = UA
s.get("https://www.kaggle.com/"); tok = s.cookies.get("XSRF-TOKEN")
def call(svc, method, body):
    rr = s.post(f"https://www.kaggle.com/api/i/{svc}/{method}", json=body, headers={"x-xsrf-token": tok, "content-type": "application/json"})
    return rr.status_code, rr.text
code, txt = call("competitions.CompetitionService", "GetCompetition", {"competitionName": "arc-prize-2026-arc-agi-2"})
c = json.loads(txt); fid = c.get("forumId"); print("forumId", fid, c.get("id"))
allt = []
for sort in ["FORUM_TOPIC_SORT_BY_RECENT_COMMENTS", "RECENT_COMMENTS", "RECENT"]:
    code, txt = call("discussions.DiscussionsService", "GetTopicListByForumId", {"forumId": fid, "page": 1, "sortBy": sort})
    print(sort, code, txt[:200])
    if code == 200 and '"topics"' in txt:
        for p in range(1, 6):
            code, txt = call("discussions.DiscussionsService", "GetTopicListByForumId", {"forumId": fid, "page": p, "sortBy": sort})
            d = json.loads(txt); allt += d.get("topics", [])
        break
json.dump(allt, open("raw/topic_list.json", "w", encoding="utf-8"))
print(len(allt))
