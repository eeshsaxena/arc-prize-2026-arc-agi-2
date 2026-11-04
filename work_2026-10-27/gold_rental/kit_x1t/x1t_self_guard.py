#!/usr/bin/env python3
"""Box-side self-destroy guard of the X1-T rental (stdlib only; adapted from kit_v73/self_guard.py). It uses the
instance-scoped credentials Vast puts into the container (CONTAINER_ID, CONTAINER_API_KEY). It reads them from this
process's environment, else from /proc/1/environ (the container's own env, for a process started from an ssh session
that did not inherit it), else from /etc/environment. The account's API key is never on the box, and this key is never
printed or logged.

  1. A harmless GET https://console.vast.ai/api/v0/instances/<id>/?owner=me must answer 200 for this instance id.
     Otherwise SELF_GUARD_FAIL (exit 3). No credentials: SELF_GUARD_MISSING (exit 2). start_x1t.sh then runs nothing.
  2. Hard deadline = the API's start_date + --life-min, where life = setup estimate + run estimate + 15 min
     (start_x1t.sh: 20 + 85 + 15 = 120 min for design A, 20 + 150 + 15 = 185 min for design AB). A laptop --deadline
     (epoch) is used instead when it is earlier. Without a start_date, the deadline is now + life - 10 min (the
     boot is already spent). Logged as SELF_GUARD_ARMED and written to --deadline-out (run_x1t.sh paces itself by it).
  3. Every --poll s it destroys the instance (DELETE /api/v0/instances/<id>/, with the Bearer key) at the first of:
     - the hard deadline;
     - --grace-min (10) after --watch-file (JOB_DONE) first appears, which leaves time to copy the results;
     - --release-file (RELEASE) appearing: the laptop touches it after a verified copy, which ends the grace early.
     A refused DELETE is retried 3 times, then PUT {"state": "stopped"} stops the GPU billing and the DELETE is
     retried every 60 s. A heartbeat line is logged every 15 min.
  python3 -I x1t_self_guard.py --log /workspace/x1t/self_guard.log --life-min 120 --watch-file /workspace/x1t/JOB_DONE \
      --release-file /workspace/x1t/RELEASE --deadline-out /workspace/x1t/DEADLINE [--deadline EPOCH] [--check-only]
"""
import argparse, json, os, sys, time, urllib.error, urllib.request

API = "https://console.vast.ai"


def creds():
    """(id, key, source) from the env, else PID 1's env, else /etc/environment"""
    iid, key = os.environ.get("CONTAINER_ID", "").strip(), os.environ.get("CONTAINER_API_KEY", "").strip()
    if iid and key:
        return iid, key, "env"
    try:
        raw = open("/proc/1/environ", "rb").read().split(b"\0")
        env = dict(x.decode("utf-8", "replace").split("=", 1) for x in raw if b"=" in x)
        if env.get("CONTAINER_ID") and env.get("CONTAINER_API_KEY"):
            return env["CONTAINER_ID"].strip(), env["CONTAINER_API_KEY"].strip(), "/proc/1/environ"
    except Exception:
        pass
    try:
        env = {}
        for line in open("/etc/environment"):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                env[k.replace("export ", "").strip()] = v.strip().strip('"').strip("'")
        if env.get("CONTAINER_ID") and env.get("CONTAINER_API_KEY"):
            return env["CONTAINER_ID"], env["CONTAINER_API_KEY"], "/etc/environment"
    except Exception:
        pass
    return "", "", "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life-min", type=float, required=True, help="setup + run estimate + 15 min, from start_date")
    ap.add_argument("--deadline", type=float, default=0.0, help="laptop epoch deadline; the earlier one wins")
    ap.add_argument("--watch-file", default="")
    ap.add_argument("--grace-min", type=float, default=10.0)
    ap.add_argument("--release-file", default="")
    ap.add_argument("--deadline-out", default="")
    ap.add_argument("--log", required=True)
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--retry-s", type=float, default=20.0)
    ap.add_argument("--heartbeat-min", type=float, default=15.0)
    ap.add_argument("--api-base", default=API)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    iid, key, src_cred = creds()

    def log(msg):
        msg = msg.replace(key, "***") if key else msg
        line = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " " + msg
        try:  # a full disk or a closed stdout must never stop the guard before it destroys the box
            print(line, flush=True)
        except Exception:
            pass
        try:
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    if not iid or not key or not iid.isdigit():
        log("SELF_GUARD_MISSING: CONTAINER_ID / CONTAINER_API_KEY not found (env, /proc/1/environ, /etc/environment)")
        return 2
    url = f"{a.api_base}/api/v0/instances/{iid}/"

    def call(method, body=None, query=""):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url + query, data=data, method=method,
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                              "User-Agent": "arc-x1t-self-guard"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            try:  # a body cut mid-read must not escape the handler (it would end the DELETE retries)
                return e.code, e.read().decode("utf-8", "replace")[:200]
            except Exception as e2:
                return e.code, type(e2).__name__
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
        log(f"SELF_GUARD_FAIL: GET instance {iid} -> HTTP {st} ({'no instance record' if st == 200 else txt[:120]})")
        return 3
    t_start = inst.get("start_date")
    t_start = float(t_start) if isinstance(t_start, (int, float)) else None
    life_end = t_start + a.life_min * 60 if t_start else time.time() + (a.life_min - 10) * 60
    deadline = min(life_end, a.deadline) if a.deadline > 0 else life_end
    src = ("the laptop deadline" if a.deadline > 0 and deadline == a.deadline else
           f"start_date + {a.life_min:g} min" if t_start else f"now + {a.life_min - 10:g} min")
    if a.deadline_out:
        with open(a.deadline_out, "w") as f:
            f.write("%d\n" % deadline)
    log(f"SELF_GUARD_ARMED: instance {iid} (credentials from {src_cred}) status {inst.get('actual_status')}, "
        f"start_date {time.strftime('%H:%M:%S', time.gmtime(t_start)) if t_start else '?'} UTC; hard deadline "
        f"{time.strftime('%H:%M:%S', time.gmtime(deadline))} UTC (in {(deadline - time.time()) / 60:.1f} min, = {src})"
        + (f"; or {a.grace_min:g} min after {a.watch_file}" if a.watch_file else "")
        + (f"; or at once on {a.release_file}" if a.release_file else ""))
    if a.check_only:
        return 0
    why, t_done, t_beat = None, None, time.time()
    while why is None:
        now = time.time()
        if now >= deadline:
            why = "hard deadline"
        elif a.release_file and os.path.exists(a.release_file):
            why = "results copied (release file)"
        elif a.watch_file and os.path.exists(a.watch_file):
            if t_done is None:
                t_done = now
                log(f"SELF_GUARD_JOB_DONE seen: destroy at {time.strftime('%H:%M:%S', time.gmtime(t_done + a.grace_min * 60))}"
                    f" UTC unless released earlier")
            if now >= t_done + a.grace_min * 60:
                why = "job ended + %g min grace" % a.grace_min
        if why is None:
            if now - t_beat >= a.heartbeat_min * 60:
                t_beat = now
                log(f"SELF_GUARD_HEARTBEAT: {(deadline - now) / 60:.1f} min to the hard deadline")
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
