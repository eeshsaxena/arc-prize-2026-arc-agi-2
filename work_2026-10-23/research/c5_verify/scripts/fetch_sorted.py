import requests, json, sys
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
s = requests.Session(); s.headers["User-Agent"] = UA
s.get("https://www.kaggle.com/"); tok = s.cookies.get("XSRF-TOKEN")
tid=int(sys.argv[1])
for body in [{"forumTopicId": tid, "includeComments": True, "commentSort": "COMMENT_SORT_BY_NEWEST"},
             {"forumTopicId": tid, "includeComments": True, "commentSort": "NEWEST"},
             {"forumTopicId": tid, "includeComments": True, "commentSortBy": "NEWEST"}]:
    r = s.post("https://www.kaggle.com/api/i/discussions.DiscussionsService/GetForumTopicById", json=body, headers={"x-xsrf-token": tok, "content-type": "application/json"})
    d = r.text
    import re
    dates = sorted(re.findall(r'"postDate":"([^"]+)"', d))
    print(body, r.status_code, len(d), dates[-3:] if dates else None, re.findall(r'"commentSort":"?([^",}]+)', d)[:2])
    if r.status_code==200: open(f"raw/topic_{tid}_alt.json","w",encoding="utf-8").write(d)
