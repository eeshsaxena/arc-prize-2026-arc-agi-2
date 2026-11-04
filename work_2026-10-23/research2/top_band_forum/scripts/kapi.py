import requests, json, sys, time
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
_s = None
def sess():
    global _s
    if _s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
        r = s.get("https://www.kaggle.com/", timeout=60)
        tok = s.cookies.get("XSRF-TOKEN")
        if not tok:
            raise SystemExit("no xsrf token, status %s" % r.status_code)
        s.headers.update({"x-xsrf-token": tok, "content-type": "application/json", "accept": "application/json"})
        _s = s
    return _s
def call(svc, method, body, tries=4):
    s = sess()
    url = "https://www.kaggle.com/api/i/%s/%s" % (svc, method)
    for i in range(tries):
        r = s.post(url, data=json.dumps(body), timeout=90)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503):
            time.sleep(3 * (i + 1)); continue
        raise RuntimeError("%s %s: %s" % (method, r.status_code, r.text[:500]))
    raise RuntimeError("retries exhausted %s" % method)
if __name__ == "__main__":
    svc, method, body = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    print(json.dumps(call(svc, method, body), indent=1)[:int(sys.argv[4]) if len(sys.argv) > 4 else 20000])
