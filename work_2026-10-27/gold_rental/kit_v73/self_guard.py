#!/usr/bin/env python3
"""Box-side budget guard of the v7.3 rehearsal rental (stdlib only). Uses the instance-scoped credentials Vast injects
into the container (CONTAINER_ID, CONTAINER_API_KEY, read from this process's environment only); the account's API
key is never on the box. The key is never printed or logged.

  1. GET /api/v0/instances/<id>/?owner=me (harmless): must answer 200 for this instance id, else SELF_GUARD_FAIL
     (exit 3; the laptop guard is then needed: tb_instance_id / tb_deadline + vast_guard_tb.sh).
     No credentials in the environment: SELF_GUARD_MISSING (exit 2).
  2. Deadline: --deadline (epoch, the laptop's creation + 80 min) if given; else the API's start_date + --max-life-min;
     with both, the earlier one; with neither, now + --max-life-min - 10 min. Logged as SELF_GUARD_ARMED.
  3. Every --poll s: past the deadline, or --watch-file exists (start_v73.sh creates it when the job ends) -> DELETE
     /api/v0/instances/<id>/ (destroy). A refused DELETE is retried 3 times, then PUT {"state": "stopped"} (stops
     the GPU billing) and the DELETE is retried every 60 s.
  python3 -I self_guard.py --log /workspace/v73/self_guard.log [--deadline EPOCH] [--watch-file F] [--check-only]
"""
import argparse, json, os, sys, time, urllib.error, urllib.request

API = "https://console.vast.ai"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--max-life-min", type=float, default=80.0)
    ap.add_argument("--watch-file", default="")
    ap.add_argument("--log", required=True)
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--retry-s", type=float, default=20.0)
    ap.add_argument("--api-base", default=API)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    iid, key = os.environ.get("CONTAINER_ID", "").strip(), os.environ.get("CONTAINER_API_KEY", "").strip()

    def log(msg):
        msg = msg.replace(key, "***") if key else msg
        line = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " " + msg
        print(line, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    if not iid or not key or not iid.isdigit():
        log("SELF_GUARD_MISSING: CONTAINER_ID / CONTAINER_API_KEY not in the environment; use the laptop guard")
        return 2
    url = f"{a.api_base}/api/v0/instances/{iid}/"

    def call(method, body=None, query=""):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url + query, data=data, method=method,
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                              "User-Agent": "arc-v73-self-guard"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                txt = r.read().decode("utf-8", "replace")
                return r.status, txt
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")[:200]
        except Exception as e:
            return None, type(e).__name__

    st, txt = call("GET", query="?owner=me")
    inst = None
    if st == 200:
        try:
            inst = json.loads(txt).get("instances")
            inst = inst[0] if isinstance(inst, list) and inst else inst
        except Exception:
            inst = None
    if st != 200 or not isinstance(inst, dict) or str(inst.get("id")) != iid:
        log(f"SELF_GUARD_FAIL: GET instance {iid} -> HTTP {st} ({'no instance record' if st == 200 else txt[:120]}); "
            "use the laptop guard")
        return 3
    t_start = inst.get("start_date")
    t_start = float(t_start) if isinstance(t_start, (int, float)) else None
    cands = [x for x in (a.deadline if a.deadline > 0 else None,
                         t_start + a.max_life_min * 60 if t_start else None) if x]
    deadline = min(cands) if cands else time.time() + (a.max_life_min - 10) * 60
    src = "laptop deadline" if a.deadline > 0 and deadline == a.deadline else "start_date" if t_start else "now"
    log(f"SELF_GUARD_ARMED: instance {iid} status {inst.get('actual_status')}, start_date "
        f"{time.strftime('%H:%M:%S', time.gmtime(t_start)) if t_start else '?'} UTC; destroy at "
        f"{time.strftime('%H:%M:%S', time.gmtime(deadline))} UTC (in {(deadline - time.time()) / 60:.1f} min, from {src})"
        + (f" or when {a.watch_file} appears" if a.watch_file else ""))
    if a.check_only:
        return 0
    why = None
    while why is None:
        if time.time() >= deadline:
            why = "deadline"
        elif a.watch_file and os.path.exists(a.watch_file):
            why = "job ended"
        else:
            time.sleep(a.poll)
    tries = 0
    while True:
        st, txt = call("DELETE", body={})
        if st == 200:
            log(f"SELF_GUARD_DESTROY ok ({why}): instance {iid}")
            return 0
        tries += 1
        log(f"SELF_GUARD_DESTROY refused ({why}, try {tries}): HTTP {st} {txt[:120]}")
        if tries == 3:
            s2, t2 = call("PUT", body={"state": "stopped"})
            log(f"SELF_GUARD_STOP {'ok' if s2 == 200 else 'refused'}: HTTP {s2} {t2[:120] if s2 != 200 else ''}")
        time.sleep(a.retry_s if tries < 3 else max(a.retry_s, 60.0))


if __name__ == "__main__":
    sys.exit(main())
