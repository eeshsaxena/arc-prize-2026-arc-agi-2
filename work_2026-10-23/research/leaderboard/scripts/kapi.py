import sys, json, requests
sys.stdout.reconfigure(encoding="utf-8")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
s = requests.Session()
s.headers.update({"User-Agent": UA})
r = s.get("https://www.kaggle.com/", timeout=30)
tok = s.cookies.get("XSRF-TOKEN")
def call(svc, method, body):
    url = f"https://www.kaggle.com/api/i/{svc}/{method}"
    r = s.post(url, json=body, headers={"x-xsrf-token": tok or "", "content-type": "application/json", "User-Agent": UA}, timeout=60)
    return r.status_code, r.text
if __name__ == "__main__":
    svc, method, body, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    code, txt = call(svc, method, json.loads(body))
    open(out, "w", encoding="utf-8").write(txt)
    print(code, len(txt))
