"""A fake kaggle CLI for test_saturday_go.py: no network, no Kaggle call, nothing pushed or submitted. saturday_go.py
runs it through SATGO_KAGGLE=<this file>. It prints what kaggle CLI 2.2.4 prints for the calls the driver makes.

  FAKE_KAGGLE_SCENARIO  a JSON file: {"push": {slug: [result, ...]}, "status": {slug: [status, ...]},
                        "output": {slug: fixture dir | null}, "subs_csv": text}. A list is a queue: each call takes the
                        next item and the last one repeats. push results: ok | concurrency | quota | error | sources
                        (ok, but the CLI reports an invalid kernel source) | ok_nonum (ok, the CLI's line without a
                        version number). Statuses: QUEUED | RUNNING | COMPLETE | ERROR.
                        A slug answers like a missing kernel until it is pushed, unless it is in "exists" (e.g.
                        hybrid-v4b for the auth check, or a kernel pushed outside the driver's state). A slug in
                        "nosession" answers the real CLI's 404 for a kernel that exists but never ran (arc-rows8-bench
                        since its quota-refused push on 10-27) until it is pushed.
                        output null: nothing is downloaded (a missing output). "output_rc": {slug: [rc, ...]}: the
                        output call copies the fixture and then exits with that rc (a download that failed part way).
  FAKE_KAGGLE_LOG       every call is appended as one JSON line {"argv": [...]}; a submit call is logged as
                        {"VIOLATION": ...} and exits 99 (the test asserts there is none).
The fake's own counters live in <scenario>.state.

Clock-driven timeline mode (test_saturday_timeline.py; only when the scenario has these keys, so the older tests are
unchanged). The clock is SATGO_NOW (ISO UTC; saturday_go passes its environment to the CLI).
  "runs": {slug: [{"queue_h", "run_h", "final"}, ...]}  the i-th successful push of the slug runs as the i-th item (the
                        last one repeats): QUEUED for queue_h after the push, RUNNING for run_h, then final (COMPLETE or
                        ERROR). Its status comes from the clock, not from "status".
  "limit": N            the real concurrency limit: a push is refused (the CLI's message) while N runs are QUEUED or
                        RUNNING. A refused push still creates the kernel: it answers the 404 GetKernelSessionStatus
                        (no session) until it is pushed.
  "quota_h": Q          a push is refused for the quota once the billed hours reach Q; a run bills 2 x its running
                        hours (4x L4).
  "subs_error": true    the submissions listing fails (rc 1, the CLI's error text).
"""
import datetime as dt, json, os, shutil, sys


def clock():
    t = os.environ.get("SATGO_NOW")
    return dt.datetime.fromisoformat(t.replace("Z", "+00:00")) if t else dt.datetime.now(dt.timezone.utc)


def run_of(sc, slug, i):
    q = sc["runs"][slug]
    return q[min(i, len(q) - 1)]


def run_status(sc, st, slug, now):
    """timeline mode: the status of the slug's latest push at now, or None if the slug has no timeline / no push"""
    pts = st.get("push_t", {}).get(slug)
    if slug not in sc.get("runs", {}) or not pts:
        return None
    r = run_of(sc, slug, len(pts) - 1)
    e = (now - dt.datetime.fromisoformat(pts[-1])).total_seconds() / 3600
    return "QUEUED" if e < r["queue_h"] else "RUNNING" if e < r["queue_h"] + r["run_h"] else r.get("final", "COMPLETE")


def billed(sc, st, now):
    """quota hours billed by now: 2 x the running hours of every timeline run"""
    h = 0.0
    for slug, pts in st.get("push_t", {}).items():
        for i, p in enumerate(pts):
            r = run_of(sc, slug, i)
            e = (now - dt.datetime.fromisoformat(p)).total_seconds() / 3600 - r["queue_h"]
            h += 2 * max(0.0, min(e, r["run_h"]))
    return h

PUSH_MSG = {"concurrency": "Kernel push error: Maximum batch GPU session count of 2 reached.",
            "quota": "Kernel push error: Maximum weekly GPU quota of 30.00 hours reached.",
            "error": "Kernel push error: Notebook not found"}


def take(st, key, q):
    i = st.get(key, 0)
    st[key] = i + 1
    return q[min(i, len(q) - 1)]


def main(argv):
    sc_path = os.environ["FAKE_KAGGLE_SCENARIO"]
    sc = json.load(open(sc_path, encoding="utf-8"))
    st_path = sc_path + ".state"
    st = json.load(open(st_path)) if os.path.exists(st_path) else {"versions": {}, "pushed": []}
    with open(os.environ["FAKE_KAGGLE_LOG"], "a", encoding="utf-8") as f:
        if "submit" in argv:
            f.write(json.dumps({"VIOLATION": argv}) + "\n")
            print("fake kaggle: a submit call reached the CLI")
            return 99
        f.write(json.dumps({"argv": argv}) + "\n")
    rc = 0
    now = clock()
    if argv[:2] == ["kernels", "push"]:
        d = argv[argv.index("-p") + 1]
        slug = json.load(open(os.path.join(d, "kernel-metadata.json")))["id"]
        r = take(st, "push:" + slug, sc.get("push", {}).get(slug, ["ok"]))
        if r == "ok" and sc.get("limit") is not None and sum(
                run_status(sc, st, s, now) in ("QUEUED", "RUNNING") for s in st.get("push_t", {})) >= sc["limit"]:
            r = "concurrency"
        if r == "ok" and sc.get("quota_h") is not None and billed(sc, st, now) >= sc["quota_h"]:
            r = "quota"
        if r not in ("ok", "sources", "ok_nonum") and ("runs" in sc or "limit" in sc):
            st.setdefault("created", []).append(slug)  # a refused push still creates the kernel (10-27 rows8)
        if r in ("ok", "sources", "ok_nonum"):
            v = st["versions"][slug] = st["versions"].get(slug, 0) + 1
            st["pushed"].append(slug)
            st.setdefault("push_t", {}).setdefault(slug, []).append(now.isoformat())
            if r == "sources":
                print("The following are not valid kernel sources and could not be added to the kernel: ['x/y']")
            print(f"Kernel version {'' if r == 'ok_nonum' else str(v) + ' '}successfully pushed.  Please check progress at "
                  f"https://www.kaggle.com/code/{slug}")
        else:
            print(PUSH_MSG[r])
    elif argv[:2] == ["kernels", "status"]:
        slug = argv[2]
        q = sc.get("status", {}).get(slug)
        ts = run_status(sc, st, slug, now)
        if ts:
            print(f'{slug} has status "KernelWorkerStatus.{ts}"')
            if ts == "ERROR":
                print('Failure message: "Your notebook hit an error"')
        elif (slug in sc.get("nosession", []) or slug in st.get("created", [])) and slug not in st["pushed"]:
            # created by a refused push, never ran
            print("404 Client Error: Not Found for url: https://api.kaggle.com/v1/kernels.KernelsApiService/"
                  "GetKernelSessionStatus")
        elif q is None or (slug not in st["pushed"] and slug not in sc.get("exists", [])):
            print(f"Cannot access kernel '{slug}' (Permission 'kernels.get' was denied). The most likely cause is a "
                  "wrong kernel slug.")
            rc = 1
        else:
            s = take(st, "status:" + slug, q)
            print(f'{slug} has status "KernelWorkerStatus.{s}"')
            if s == "ERROR":
                print('Failure message: "Your notebook hit an error"')
    elif argv[:2] == ["kernels", "output"]:
        slug, d = argv[2], argv[argv.index("-p") + 1]
        src = sc.get("output", {}).get(slug)
        if src:
            shutil.copytree(src, d, dirs_exist_ok=True)
            for n in sorted(os.listdir(src)):
                print(f"Output file downloaded to {os.path.join(d, n)}")
        if slug in sc.get("output_rc", {}):
            rc = take(st, "output_rc:" + slug, sc["output_rc"][slug])
            if rc:
                print("requests.exceptions.ChunkedEncodingError: Connection broken (fake)")
    elif argv[:2] == ["competitions", "submissions"]:
        if sc.get("subs_error"):
            print("429 Client Error: Too Many Requests for url: https://api.kaggle.com/v1/competitions."
                  "CompetitionApiService/ListSubmissions (fake)")
            rc = 1
        else:
            print(sc.get("subs_csv", "ref,fileName,date,description,status,publicScore,privateScore\n"), end="")
    else:
        print("fake kaggle: unsupported call " + " ".join(argv))
        rc = 2
    json.dump(st, open(st_path, "w"))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
