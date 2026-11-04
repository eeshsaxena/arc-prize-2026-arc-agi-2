import requests, json, sys
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
_s = None
def sess():
    global _s
    if _s is None:
        _s = requests.Session()
        _s.headers["User-Agent"] = UA
        _s.get("https://www.kaggle.com/", timeout=60)
    return _s
def call(service, method, body):
    s = sess()
    tok = s.cookies.get("XSRF-TOKEN")
    svc = service.split(".")[0]
    url = f"https://www.kaggle.com/api/i/{service}/{method}"
    r = s.post(url, json=body, headers={"x-xsrf-token": tok or "", "content-type": "application/json", "User-Agent": UA}, timeout=120)
    return r.status_code, r.text
if __name__ == "__main__":
    st, t = call(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]))
    print(st); print(t[:int(sys.argv[4]) if len(sys.argv) > 4 else 3000])

def get(url):
    s = sess()
    r = s.get(url, timeout=120)
    return r.status_code, r.text
