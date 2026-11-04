import requests, json, sys, os
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
OUT = sys.argv[1]
ids = [int(x) for x in sys.argv[2:]]
s = requests.Session()
s.headers["User-Agent"] = UA
r = s.get("https://www.kaggle.com/")
tok = s.cookies.get("XSRF-TOKEN")
print("xsrf ok:", bool(tok), r.status_code)
def call(svc, method, body):
    url = f"https://www.kaggle.com/api/i/{svc}/{method}"
    rr = s.post(url, json=body, headers={"x-xsrf-token": tok, "content-type": "application/json", "User-Agent": UA})
    return rr.status_code, rr.text
for tid in ids:
    code, txt = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": tid, "includeComments": True})
    print(tid, code, len(txt))
    open(os.path.join(OUT, f"topic_{tid}.json"), "w", encoding="utf-8").write(txt)
