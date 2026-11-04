#!/usr/bin/env python3
"""Realistic G-C commit fixtures for Saturday's TB builds, grafted from REAL artifacts. CPU only, read-only on the sources,
no Kaggle call, standard library only.

  python work_2026-10-27/v8_tests/fixtures/make_realtb_fixtures.py            (re)build every fixture dir below
  python work_2026-10-27/v8_tests/fixtures/make_realtb_fixtures.py --check    rebuild into a temp dir, compare byte for byte

Sources (never written):
  V7C = work_2026-10-23/v4b_v7_commit: version 7's real Kaggle commit output (notebook log, vllm_server.log,
        qwen_records.jsonl, submission.json). Everything Kaggle-side comes from it: NVARC (the [Rank N] lines, the
        Pass-A-only score 3.0), the [storage] line, the commit eval, the qwen clock, the 4x L4 server log.
  R1  = work_2026-10-27/gold_rental/v73_rehearsal_out/v73/R1_v73: the 10-28 v7.3 real-engine rehearsal (vLLM 0.27.1,
        qwen_phase 2c8e552c, --inline-commit). Everything TB-side comes from it: the 'route order r1' line, 'inline commit:
        ON', the PROBE_TB OK line, the guard and summary line formats, the record schema and field order of a TB run
        (tb / tb_exact / tb_p0, stage1 = tb_p0 + 20, finish 'stop'), tb_p0 == cap - 1 (checked on all 11 forced records),
        the server's ReasoningConfig(...) non-default arg, the timing file's start line, the deep_gemm WARNING Traceback,
        and the defect-1 records (A1 cut inside the forced phrase: rehearsal_events tb_stream t_p0 set, t_phrase null).

Fixtures (under this dir):
  v73_commit_realtb/   v7.3 (TB, r1) G-C commit: V7C with the R1 TB lines grafted into the qwen section at version 7's
                       clock (route order + inline commit ON after the routing line, PROBE_TB 41 s after PROBE_STAGE2, the
                       guard line at the 3rd forced record, the summary after the final merge), version 7's 24 records
                       turned into what classify_tb writes for them (every record tb True; the 8 forced ones: the phrase
                       exactly at p0 = cap - 1, stage1 p0 + 20, finish stop, the same answer length), the final merge's
                       token count recomputed from them, R1's ReasoningConfig in the server's non-default args, and a
                       timing file (R1's start line + version 7's PROBE_STAGE2 commit; no abort-commit lines: T1/T2 are
                       INFO). The log is named arc-agi2-hybrid-v73.log, as Kaggle names it.
  v74_commit_realtb/   v7.4 = v7.3 + ROWS8 (cell 5): rank 2's 36a08778 decode rebuilt as rows8_batches pairs it (v7's 8
                       four-row batches -> 4 eight-row batches, pairs (0,5) (1,4) (2,7) (3,6)), each merged DFS 0.75 x
                       the two halves' (G-R's central ratio; DFS 832 -> 624 s, total 1142.5 -> 934.5 s), a real-format
                       'rows8: 8 rows, ctx 2695, window ...s, dfs ...s' line per merged batch; the other tasks unchanged.
  v73t_commit_realtb/  v7.3-T (QWEN_TEMP=1.0): v7.3 + build_hybrid's QWEN_TEMP log line after the 'model ...' line, log
                       arc-agi2-hybrid-v73t.log; server log identical (Q = 1.000 against v73_commit_realtb).
  realtb_mut/<name>/   one mutation each (MUTATIONS below; EXPECT holds the pre-registered verdicts, SATURDAY_BUILDS.md
                       section 3.4). test_v73_realtb.py runs the real readouts and saturday_go.verdict_of on every one.
"""
import argparse, filecmp, hashlib, json, os, re, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
V7C = os.path.join(ROOT, "work_2026-10-23", "v4b_v7_commit")
R1 = os.path.join(ROOT, "work_2026-10-27", "gold_rental", "v73_rehearsal_out", "v73", "R1_v73")
V7LOG = "arc-agi2-hybrid-v4b.log"
NTB = 20  # len(TB_PHRASE ids) on Qwen3.8: stage1 - tb_p0 on every forced R1 record
TEMP_LINE = "QWEN_TEMP: temperature 1.0 on every request (version 7: 0.6; top_p 0.95, top_k 20 unchanged)"
HOLDER = "/kaggle/working/thinking_budget_state_patched.py"


# ---------------------------------------------------------------- small io helpers
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def read_json_lines(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_json_lines(p, rows):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def log_path(d):
    return next(os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith(".log") and n != "vllm_server.log")


def load_log(d):
    return json.load(open(log_path(d), encoding="utf-8"))


def save_log(d, L, name=None):
    p = log_path(d)
    if name:
        os.remove(p)
        p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(L, separators=(",", ":"), ensure_ascii=False))


def read_text(p):
    return open(p, "rb").read().decode("utf-8")


def write_text(p, s):
    with open(p, "wb") as f:
        f.write(s.encode("utf-8"))


def idx(L, key, start=0):
    return next(j for j in range(start, len(L)) if key in L[j]["data"])


class Clock:
    """the qwen section's 'HH:MM:SS [qwen +M.Mm] ' prefix, anchored on the 'model ...' line (qwen_phase T0)"""
    def __init__(self, L):
        e = L[idx(L, "[qwen +0.0m] model ")]
        self.t0 = e["time"]
        h, m, s = map(int, e["data"][:8].split(":"))
        self.c0 = h * 3600 + m * 60 + s

    def line(self, t, text):
        c = int(round(self.c0 + t - self.t0)) % 86400
        return f"{c // 3600:02d}:{c // 60 % 60:02d}:{c % 60:02d} [qwen +{(t - self.t0) / 60:.1f}m] {text}\r\n"

    def entry(self, t, text, stream="stdout"):
        return {"stream_name": stream, "time": round(t, 9), "data": self.line(t, text)}

    def retime(self, e, dt):
        """the same qwen line dt seconds later (prefix re-rendered); a line without the prefix only moves its time"""
        m = re.match(r"\d\d:\d\d:\d\d \[qwen \+[\d.]+m\] (.*)\r\n$", e["data"], re.S)
        e = dict(e, time=round(e["time"] + dt, 9))
        if m:
            e["data"] = self.line(e["time"], m.group(1))
        return e


def r1_line(key):
    """the text after the clock prefix of the first R1 qwen.log line containing key"""
    for l in open(os.path.join(R1, "qwen.log"), encoding="utf-8"):
        if key in l:
            return l.split("] ", 1)[1].rstrip("\n")
    raise KeyError(key)


def r1_reasoning_config():
    """", 'reasoning_config': ReasoningConfig(...)" exactly as R1's server logged it"""
    for l in open(os.path.join(R1, "vllm_server.log"), encoding="utf-8"):
        if "non-default args:" in l:
            i = l.index(", 'reasoning_config': ReasoningConfig(")
            return l[i:l.rindex("}")]
    raise KeyError("reasoning_config")


def r1_deep_gemm(pid_prefix="(EngineCore pid=3580) ", stamp="10-23 20:56:04"):
    """R1's WARNING-level deep_gemm import Traceback (vLLM's optional-module probe), re-prefixed for the Kaggle log"""
    out = []
    for l in open(os.path.join(R1, "vllm_server.log"), encoding="utf-8"):
        if "[import_utils.py:408]" in l:
            out.append(pid_prefix + "WARNING " + stamp + " " + l.split(" WARNING 10-28 09:33:26 ", 1)[1])
    assert out and "Traceback (most recent call last):" in out[1] and out[-1].rstrip().endswith("AssertionError"), out[:2]
    return out


def r1_facts():
    """check the R1 facts the graft relies on; -> (records by key, defect-1 keys)"""
    R = {r["key"]: r for r in read_json_lines(os.path.join(R1, "qwen_records.jsonl"))}
    F = [r for r in R.values() if r.get("mode") == "forced"]
    assert len(F) == 11 and all(r["tb_exact"] and r["tb_p0"] == r["cap"] - 1 and r["stage1"] == r["tb_p0"] + NTB
                                and r["finish"] == "stop" and r["tb"] is True for r in F), "R1 forced records changed"
    E = [e for e in read_json_lines(os.path.join(R1, "rehearsal_events.jsonl")) if e.get("ev") == "tb_stream"]
    d1 = sorted(e["key"] for e in E if e.get("t_p0") is not None and e.get("t_phrase") is None
                and R[e["key"]]["finish"] == "a1_abort" and e["p0"] <= R[e["key"]]["stage1"] <= e["p0"] + NTB - 1)
    assert len(d1) == 13 and all(e["p0"] == e["cap"] - 1 for e in E), d1
    return R, d1


# ---------------------------------------------------------------- the three fixtures
def tb_record(r):
    """version 7's record of one output -> what qwen_phase 2c8e552c writes for it with TB on (classify_tb), keys in
    qwen_phase's order (R1's records): forced = the phrase exactly at p0 = cap - 1, stage1 p0 + 20, finish stop, the same
    answer length; natural / aborted keep their counts"""
    o = {k: r[k] for k in ("key", "votes", "prompt_tokens", "cap")}
    o["tb"] = True
    if r["mode"] == "forced":
        p0 = r["cap"] - 1
        o.update(stage1=p0 + NTB, finish="stop", mode="forced", tb_exact=True, tb_p0=p0, stage2=r["stage2"])
    else:
        o.update(stage1=r["stage1"], finish=r["finish"], mode=r["mode"])
        if "stage2" in r:
            o["stage2"] = r["stage2"]
    o.update(parsed=r["parsed"], seconds=r["seconds"])
    return o


FINAL = re.compile(r"final merge: (\d+) Qwen answers, (\d+) attempts changed, (\d+) records, admitted (\d+)/(\d+), aborted "
                   r"(\d+); (\d+) completion tokens in ([\d.]+) min = (\d+) tok/s")


def set_final(L, recs, answers=None):
    """the final merge line's answers / aborted / token counts from the records (qwen_phase: sum of stage1 + stage2)"""
    i = idx(L, "final merge:")
    m = FINAL.search(L[i]["data"])
    toks = sum(r.get("stage1", 0) + r.get("stage2", 0) for r in recs)
    n_ab = sum(1 for r in recs if r.get("mode") == "aborted")
    ans = sum(1 for r in recs if r.get("parsed")) if answers is None else answers
    new = (f"final merge: {ans} Qwen answers, {m.group(2)} attempts changed, {len(recs)} records, admitted "
           f"{m.group(4)}/{m.group(5)}, aborted {n_ab}; {toks} completion tokens in {m.group(8)} min = "
           f"{round(toks / (float(m.group(8)) * 60))} tok/s")
    L[i] = dict(L[i], data=L[i]["data"].replace(m.group(0), new))
    return i


def tb_summary(forced, exact, fb, guard_on, lost=0, restarts=0):
    return (f"inline commit: forced {forced}, exact {exact}, fallbacks {fb}, guard {'on' if guard_on else 'off'}; "
            f"watchdog: {lost} lost streams, {restarts} restarts")


def t_solve0(L):
    """the solves start when PROBE_STAGE2 is done (main_async awaits it, then admits)"""
    return L[idx(L, "PROBE_STAGE2 OK")]["time"]


def build_v73(dst):
    os.makedirs(dst)
    _, _ = r1_facts()
    for n in ("submission.json",):
        shutil.copyfile(os.path.join(V7C, n), os.path.join(dst, n))
    L = json.load(open(os.path.join(V7C, V7LOG), encoding="utf-8"))
    ck = Clock(L)
    i = idx(L, "[qwen +0.1m] routing:")
    t = L[i]["time"]
    L[i + 1:i + 1] = [ck.entry(t, r1_line("route order r1:")), ck.entry(t, r1_line("inline commit: ON"))]
    i = idx(L, "PROBE_STAGE2 OK")
    L.insert(i + 1, ck.entry(L[i]["time"] + 41.0, r1_line("PROBE_TB OK")))
    recs7 = read_json_lines(os.path.join(V7C, "qwen_records.jsonl"))
    recs = [tb_record(r) for r in recs7]
    forced = sorted(r["seconds"] for r in recs if r["mode"] == "forced")
    i = idx(L, "final merge:")
    L.insert(i, ck.entry(t_solve0(L) + forced[2], "inline commit: guard passed (3/3 forced records exact)"))
    i = set_final(L, recs, answers=sum(1 for r in recs7 if r.get("parsed")))
    nf = len(forced)
    L.insert(i + 1, ck.entry(L[i]["time"], tb_summary(nf, nf, 0, True)))
    save_log_new(dst, L, "arc-agi2-hybrid-v73.log")
    write_json_lines(os.path.join(dst, "qwen_records.jsonl"), recs)
    # timing: R1's start line + version 7's PROBE_STAGE2 commit (key, prompt+trace, answer, seconds from its log line)
    start = read_json_lines(os.path.join(R1, "qwen_records_timing.jsonl"))[0]
    pm = re.search(r"PROBE_STAGE2 OK: key (\S+), prompt\+trace (\d+) tokens, answer (\d+) tokens, (\d+)s", read_text(
        os.path.join(V7C, V7LOG)))
    up = L[idx(L, "server up")]["time"]
    write_json_lines(os.path.join(dst, "qwen_records_timing.jsonl"), [start, {
        "key": pm.group(1), "via": "probe", "forced": True, "prompt_tokens": int(pm.group(2)), "t": round(up - ck.t0, 1),
        "seconds": float(pm.group(4)), "tokens": int(pm.group(3)), "type": "commit"}])
    s = read_text(os.path.join(V7C, "vllm_server.log"))
    j = s.index("non-default args: {")
    end = s.index("\n", j)  # the args dict ends at the last '}' of that line; R1 logs reasoning_config last
    line = s[j:end]
    new = line[:line.rindex("}")] + r1_reasoning_config() + line[line.rindex("}"):]
    write_text(os.path.join(dst, "vllm_server.log"), s[:j] + new + s[end:])
    return dst


def save_log_new(d, L, name):
    with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(L, separators=(",", ":"), ensure_ascii=False))


ROWS8_RATIO, ROWS8_WINDOW, ROWS8_TASK_CAP, ROWS8_CTX = 0.75, 135, 1740, 2695  # build_hybrid ROWS8_*; ctx: n3 36a08778


def build_v74(src, dst):
    shutil.copytree(src, dst)
    L = load_log(dst)
    a = idx(L, "[Rank 2] training stats for puzzle 36a08778")
    f = idx(L, "[Rank 2] finished 36a08778 in 1142.5s")
    task_start = L[f]["time"] - 1142.5
    r2 = [j for j in range(a + 1, f) if L[j]["data"].startswith("[Rank 2] ")]
    assert all(L[j]["data"].count("[Rank") == 1 for j in r2)
    segs, cur = [], None  # each 4-row decode: [decode entry, its scoring entries], closed by the next decode / allocated
    for j in r2:
        msg = L[j]["data"][len("[Rank 2] "):]
        if msg.startswith("decoding"):
            cur = {"dec": L[j], "score": []}
            segs.append(cur)
        elif msg.startswith("scoring"):
            cur["score"].append(L[j])
        elif msg.startswith("allocated") and "inference" in msg:
            alloc = L[j]
    nxt = [s["dec"]["time"] for s in segs[1:]] + [alloc["time"]]
    for s, t_end in zip(segs, nxt):  # DFS = decode -> first close (rows8_commit_check's rule); the scoring phase after it
        s["dfs"] = (s["score"][0]["time"] if s["score"] else t_end) - s["dec"]["time"]
        s["tail"] = t_end - s["dec"]["time"] - s["dfs"]
        s["out"] = re.search(r"'(36a08778_\d)\.", s["dec"]["data"]).group(1)
        s["keys"] = re.search(r"decoding (\[.*\])", s["dec"]["data"]).group(1)
    pairs, used = [], set()  # rows8_batches: a batch takes the LAST later unused batch of the same output (equal lengths)
    for i_, s in enumerate(segs):
        if i_ in used:
            continue
        j_ = next(j for j in range(len(segs) - 1, i_, -1) if j not in used and segs[j]["out"] == s["out"])
        used.add(j_)
        pairs.append((i_, j_))
    assert pairs == [(0, 5), (1, 4), (2, 7), (3, 6)], pairs
    new, t = [], segs[0]["dec"]["time"]
    for i_, j_ in pairs:
        A, B = segs[i_], segs[j_]
        keys = A["keys"][:-1] + ", " + B["keys"][1:]
        new.append(dict(A["dec"], time=round(t, 9), data=f"[Rank 2] decoding {keys}\r\n"))
        dfs = ROWS8_RATIO * (A["dfs"] + B["dfs"])
        window = min(ROWS8_WINDOW * 8, ROWS8_TASK_CAP - (t - task_start))
        t += dfs
        new.append(dict(A["dec"], time=round(t, 9), data=f"[Rank 2] rows8: 8 rows, ctx {ROWS8_CTX}, window {window:.0f}s, "
                                                         f"dfs {dfs:.1f}s\r\n"))
        for S in (A, B):
            t0 = S["score"][0]["time"] if S["score"] else None
            for e in S["score"]:
                new.append(dict(e, time=round(t + e["time"] - t0, 9)))
            t += S["tail"]
    saved = sum(s["dfs"] for s in segs) * (1 - ROWS8_RATIO)
    total = round(1142.5 - saved, 1)
    new.append(dict(alloc, time=round(t, 9)))
    fin = [dict(L[j], time=round(t, 9), data=L[j]["data"].replace("1142.5s", f"{total}s"))
           for j in range(f, len(L)) if L[j]["data"].startswith(("[Rank 2] finished 36a08778", "[Rank 2] done!"))]
    g = idx(L, "*** Generating submission for 5 outputs", f)  # the main loop's flush after that finish
    flush = [dict(L[g], time=round(t + 3.0, 9)), dict(L[g + 1], time=round(t + 3.0, 9))]
    drop = set(r2) | {j for j in range(f, len(L)) if L[j]["data"].startswith(("[Rank 2] finished 36a08778",
                                                                               "[Rank 2] done!"))} | {g, g + 1}
    head = [e for j, e in enumerate(L[:a + 1])]
    body = [e for j, e in enumerate(L) if j > a and j not in drop and e["time"] < 1543.0] + new + fin + flush
    tail = [e for j, e in enumerate(L) if j > a and j not in drop and e["time"] >= 1543.0]
    body.sort(key=lambda e: e["time"])  # stable: equal times keep their order
    save_log(dst, head + body + tail, "arc-agi2-hybrid-v74.log")
    return dst


def build_v73t(src, dst):
    shutil.copytree(src, dst)
    L = load_log(dst)
    ck = Clock(L)
    i = idx(L, "[qwen +0.0m] model ")
    L.insert(i + 1, ck.entry(L[i]["time"], TEMP_LINE))
    save_log(dst, L, "arc-agi2-hybrid-v73t.log")
    return dst


# ---------------------------------------------------------------- mutations
def edit_records(d, fn):
    p = os.path.join(d, "qwen_records.jsonl")
    write_json_lines(p, fn(read_json_lines(p)))


def recs_of(d):
    return read_json_lines(os.path.join(d, "qwen_records.jsonl"))


def sub_line(L, old, new):
    i = idx(L, old)
    L[i] = dict(L[i], data=L[i]["data"].replace(old, new))


def drop_lines(L, key):
    return [e for e in L if key not in e["data"]]


def v7_server_log(d):
    shutil.copyfile(os.path.join(V7C, "vllm_server.log"), os.path.join(d, "vllm_server.log"))


def v7_records(d):
    shutil.copyfile(os.path.join(V7C, "qwen_records.jsonl"), os.path.join(d, "qwen_records.jsonl"))


def set_routing(L, z, w):
    i = idx(L, "[qwen +0.1m] routing:")
    L[i] = dict(L[i], data=re.sub(r"\(\d+ without an NVARC candidate\); NVARC dumps for \d+ outputs",
                                  f"({z} without an NVARC candidate); NVARC dumps for {w} outputs", L[i]["data"]))


def m_defect1_cand(d):
    """two of version 7's blank A1 aborts are the R1 rehearsal's defect-1 records (faa9f03d_1, dd6b8c4b_1: votes 1,
    cap 6130, stage1 6145, a1_abort, no commit, unparsed): A1 cut the TB trace inside the forced phrase"""
    R1R, d1 = r1_facts()
    keys = ["faa9f03d_1", "dd6b8c4b_1"]
    assert set(keys) <= set(d1)

    def f(R):
        for r in R:
            if r["key"] in keys:
                s = R1R[r["key"]]
                r.clear()
                r.update({k: s[k] for k in ("key", "votes", "prompt_tokens", "cap", "tb", "stage1", "finish", "mode",
                                            "parsed")}, seconds=s["seconds"])
        return R
    edit_records(d, f)
    L = load_log(d)
    set_routing(L, 22, 7)
    set_final(L, recs_of(d))
    save_log(d, L)


def m_defect1_blank(d):
    """the same signature on two blank (votes 0) aborts: the cheap forced commit ran on the half phrase; one parsed, one
    not"""
    R1R, _ = r1_facts()
    keys = ["faa9f03d_1", "dd6b8c4b_1"]

    def f(R):
        for r in R:
            if r["key"] in keys:
                r.update(cap=R1R[r["key"]]["cap"], stage1=R1R[r["key"]]["stage1"])
                if r["key"] == "dd6b8c4b_1":
                    r["parsed"] = False
        return R
    edit_records(d, f)
    L = load_log(d)
    set_final(L, recs_of(d))
    save_log(d, L)


def m_cand_abort(d):
    """a normal A1 abort (cap 17.7K, stage1 6144) of an output NVARC has a candidate for: NVARC's attempts are kept, no
    commit (version 7's design), unparsed; the routing line counts one candidate more"""
    def f(R):
        r = next(r for r in R if r["key"] == "eee78d87_0")
        r["votes"] = 1
        r.pop("stage2")
        r["parsed"] = False
        return R
    edit_records(d, f)
    L = load_log(d)
    set_routing(L, 23, 6)
    set_final(L, recs_of(d))
    save_log(d, L)


def m_unparsed_blank_abort(d):
    """control: a blank (votes 0) normal A1 abort whose cheap forced commit did not parse: NOT exempt"""
    edit_records(d, lambda R: [dict(r, parsed=False) if r["key"] == "eee78d87_0" else r for r in R])
    L = load_log(d)
    set_final(L, recs_of(d))
    save_log(d, L)


def m_no_probe_tb(d):
    save_log(d, drop_lines(load_log(d), "PROBE_TB"))


def m_probe_skip(d):
    """PROBE_TB SKIP (qwen_phase's own line: the probe's trace closed its thinking before the 512-token budget); the
    forced records are still all exact and the guard passed"""
    L = load_log(d)
    i = idx(L, "PROBE_TB OK")
    L[i] = dict(L[i], data=L[i]["data"].split("PROBE_TB")[0] + "PROBE_TB SKIP: key 20270e3b_0 closed its thinking at "
                "token 402 < 511 by itself; the guard decides\r\n")
    save_log(d, L)


def m_holder_refused(d):
    """the holder cell's file fails install_tb_patch's sha check: 'inline commit: <path> is not the patched holder',
    then 'inline commit: OFF (...)'; the run is version 7 (no PROBE_TB, no summary, records without tb, plain server)"""
    L = load_log(d)
    ck = Clock(L)
    i = idx(L, "inline commit: ON")
    t = L[i]["time"]
    L[i:i + 1] = [ck.entry(t, f"inline commit: {HOLDER} is not the patched holder (sha 9f86d081884c7d65)"),
                  ck.entry(t, "inline commit: OFF (patched holder not installed; version 7 commit)")]
    for k in ("PROBE_TB", "inline commit: guard passed", "inline commit: forced"):
        L = drop_lines(L, k)
    v7_records(d)
    set_final(L, recs_of(d))
    save_log(d, L)
    v7_server_log(d)


def m_tb_server_fallback(d):
    """the TB server does not come up on Kaggle (it died ~290 s in): qwen_phase's plain-restart fallback at start; the
    plain server's start truncates vllm_server.log (start_server opens it 'w'), so it is version 7's; TB off for the whole
    run (records without tb, no PROBE_TB, no summary); everything after 'server up' 305 s later"""
    L = load_log(d)
    ck = Clock(L)
    g = idx(L, "GPU memory used before server start")
    u = idx(L, "server up")
    t = L[g]["time"]
    E = "(EngineCore pid=3580) ERROR 10-23 21:00:36 [core.py:1012] "  # the last 12 lines of the dead server's log
    tail = "".join(E + x + "\n" for x in (
        "EngineCore failed to start.", "Traceback (most recent call last):",
        '  File "/tmp/qenv/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 1003, in run_engine_core',
        "    engine_core = EngineCoreProc(*args, **kwargs)",
        '  File "/tmp/qenv/lib/python3.12/site-packages/vllm/v1/engine/core.py", line 772, in __init__',
        "    super().__init__(vllm_config, executor_class, log_stats, executor_fail_callback)",
        '  File "/tmp/qenv/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 151, in _init_executor',
        "    self.workers = WorkerProc.wait_for_ready(unready_workers)",
        '  File "/tmp/qenv/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py", line 612, in wait_for_ready',
        "    raise e from None",
        "Exception: WorkerProc initialization failed due to an exception in a background process. See stack trace for root "
        "cause.")) + "(APIServer pid=2766) ERROR 10-23 21:00:37 [launcher.py:96] Engine core initialization failed.\n"
    fb = ck.entry(t + 290.0, "server with the inline commit did not come up; restarting as version 7. Log tail: " + tail)
    fb["data"] = fb["data"].rstrip("\r\n") + "\r\n"
    gm = ck.entry(t + 295.0, "GPU memory used before the plain restart: [0, 0, 0, 0] MiB")
    dt = 305.0
    rest = [ck.retime(e, dt) for e in L[u:]]
    L = L[:u] + [fb, gm] + rest
    for k in ("PROBE_TB", "inline commit: guard passed", "inline commit: forced"):
        L = drop_lines(L, k)
    v7_records(d)
    set_final(L, recs_of(d))
    save_log(d, L)
    v7_server_log(d)


def forced_by_time(d):
    return sorted((r for r in recs_of(d) if r["mode"] == "forced"), key=lambda r: r["seconds"])


def m_guard_flip(d):
    """the 2nd forced record has the phrase one token late (tb_first p0 + 20): fallback, two-stage commit, the guard turns
    TB off for every new request ('inline commit OFF ... (forced record 2 has no phrase at the budget)'); every record was
    admitted before the flip, so all keep tb True; no 'guard passed' line"""
    k2 = forced_by_time(d)[1]["key"]

    def f(R):
        out = []
        for r in R:
            if r["key"] == k2:
                p0 = r["tb_p0"]
                n = p0 + NTB + 1 + r["stage2"]
                o = {k: r[k] for k in ("key", "votes", "prompt_tokens", "cap", "tb")}
                o.update(stage1=n, finish="stop", tb_exact=False, tb_p0=p0, tb_fallback=True, tb_first=p0 + NTB,
                         stage2=r["stage2"], mode="forced", parsed=r["parsed"], seconds=r["seconds"])
                r = o
            out.append(r)
        return out
    edit_records(d, f)
    L = load_log(d)
    ck = Clock(L)
    L = drop_lines(L, "inline commit: guard passed")
    t = t_solve0(L) + forced_by_time(d)[1]["seconds"] - 30.0
    i = idx(L, "final merge:")
    j = max(x for x in range(i) if L[x]["time"] <= t) + 1
    L.insert(j, ck.entry(t, "inline commit OFF for every new request (forced record 2 has no phrase at the budget): "
                             "version 7 two-stage commit"))
    sub_line(L, tb_summary(8, 8, 0, True), tb_summary(8, 7, 1, False))
    set_final(L, recs_of(d), answers=None)
    save_log(d, L)


def m_engine_death(d):
    """the engine dies 800 s into the solves (the 8 forced traces in flight): ENGINE_DEATH, TB off, ONE plain restart
    (402 s), the 8 kept traces requeued as two-stage commits (requeued, engine_error, no tb_exact); the TB server's log is
    kept as vllm_server.log.died, vllm_server.log is the plain restart's (truncated); the end of the run 330 s later"""
    s0 = None
    L = load_log(d)
    ck = Clock(L)
    s0 = t_solve0(L)
    t_d = s0 + 800.0
    F = {r["key"] for r in recs_of(d) if r["mode"] == "forced"}

    def f(R):
        out = []
        for r in R:
            if r["key"] in F:
                o = {k: r[k] for k in ("key", "votes", "prompt_tokens", "cap", "tb")}
                o.update(engine_error="EngineLost('stream ended without a finish_reason')", requeued=True,
                         stage1=r["tb_p0"] - 1200, stage2=r["stage2"], mode="forced", parsed=r["parsed"],
                         seconds=round(r["seconds"] + 330.0, 1))
                r = o
            out.append(r)
        return out
    edit_records(d, f)
    L = drop_lines(L, "inline commit: guard passed")
    i = idx(L, "final merge:")
    dt = 330.0
    ev = [ck.entry(t_d, "ENGINE_DEATH: rc None, /health down, 8 tasks, 8 in flight, +%.1f min" % ((t_d - ck.t0) / 60)),
          ck.entry(t_d, "inline commit OFF for every new request (engine death): version 7 two-stage commit"),
          ck.entry(t_d + 402.0, "ENGINE_RESTART ok in 402 s, inline commit OFF; requeued 8 (8 two-stage commits, 0 fresh)")]
    head = [e for e in L[:i] if e["time"] <= t_d]
    mid = [e for e in L[:i] if e["time"] > t_d]
    L = head + ev[:2] + mid + [ev[2]] + [ck.retime(e, dt) for e in L[i:]]
    sub_line(L, tb_summary(8, 8, 0, True), tb_summary(0, 0, 0, False, lost=8, restarts=1))
    set_final(L, recs_of(d), answers=None)
    save_log(d, L)
    srv = read_text(os.path.join(d, "vllm_server.log"))
    write_text(os.path.join(d, "vllm_server.log.died"), srv)
    plain = read_text(os.path.join(V7C, "vllm_server.log")).splitlines(keepends=True)
    w = [j for j, l in enumerate(plain) if "Avg generation throughput" in l]
    write_text(os.path.join(d, "vllm_server.log"), "".join(plain[:w[0]] + plain[w[-12]:]))


def m_lost_stream_live(d):
    """one forced stream lost on a LIVE server (a reset connection): 'watchdog: 1 streams lost on a live server', the key
    recommitted (requeued, no tb_exact); TB stays on, no restart"""
    k = forced_by_time(d)[-1]["key"]

    def f(R):
        out = []
        for r in R:
            if r["key"] == k:
                o = {kk: r[kk] for kk in ("key", "votes", "prompt_tokens", "cap", "tb")}
                o.update(engine_error="ClientPayloadError('Response payload is not completed')", requeued=True,
                         stage1=r["tb_p0"] - 300, stage2=r["stage2"], mode="forced", parsed=r["parsed"],
                         seconds=r["seconds"])
                r = o
            out.append(r)
        return out
    edit_records(d, f)
    L = load_log(d)
    ck = Clock(L)
    i = idx(L, "final merge:")
    t = L[i]["time"] - 60.0
    j = max(x for x in range(i) if L[x]["time"] <= t) + 1
    L.insert(j, ck.entry(t, "watchdog: 1 streams lost on a live server: 1 two-stage commits, 0 fresh"))
    sub_line(L, tb_summary(8, 8, 0, True), tb_summary(7, 7, 0, True, lost=1))
    set_final(L, recs_of(d), answers=None)
    save_log(d, L)


def m_deep_gemm_server(d):
    """vLLM's WARNING-level deep_gemm import Traceback (R1's 20 lines) in vllm_server.log, after the engine init line"""
    p = os.path.join(d, "vllm_server.log")
    s = read_text(p).splitlines(keepends=True)
    j = next(i for i, l in enumerate(s) if "Initializing a V1 LLM engine" in l) + 1
    write_text(p, "".join(s[:j] + r1_deep_gemm() + s[j:]))


def m_deep_gemm_notebook(d):
    """the same WARNING Traceback lines as one stderr entry of the notebook log (just before 'server up')"""
    L = load_log(d)
    u = idx(L, "server up")
    L.insert(u, {"stream_name": "stderr", "time": round(L[u]["time"] - 1.0, 9), "data": "".join(r1_deep_gemm())})
    save_log(d, L)


def m_qwen_temp_non_t(d):
    """build_hybrid's QWEN_TEMP 1.0 line in a T 0.6 build's log (v7.3's slug)"""
    L = load_log(d)
    ck = Clock(L)
    i = idx(L, "[qwen +0.0m] model ")
    L.insert(i + 1, ck.entry(L[i]["time"], TEMP_LINE))
    save_log(d, L)


def m_no_token_ids(d):
    """vLLM sends no per-chunk token_ids: PROBE_TB FAIL (0 ids) turns TB off for every new request; the 23 requests
    admitted while the probe held its slot keep tb True and are classified on re-tokenized text (tb_ids 'retokenized';
    placement matched, so forced = exact); the 24th (admitted after the flip) is version 7's (tb False); guard off"""
    L = load_log(d)
    i = idx(L, "PROBE_TB OK")
    L[i] = dict(L[i], data=L[i]["data"].split("PROBE_TB")[0] + "PROBE_TB FAIL: key 20270e3b_0, phrase expected at 511, "
                "first '</think>' at None, 0 ids, finish length, 41s\r\n")
    L.insert(i + 1, dict(L[i], data=L[i]["data"].split("PROBE_TB")[0] + "inline commit OFF for every new request "
                         "(PROBE_TB FAIL): version 7 two-stage commit\r\n"))
    L = drop_lines(L, "inline commit: guard passed")
    late = forced_by_time(d)[-1]["key"]
    r7 = {r["key"]: r for r in read_json_lines(os.path.join(V7C, "qwen_records.jsonl"))}

    def f(R):
        out = []
        for r in R:
            if r["key"] == late:
                o = {k: r7[late][k] for k in ("key", "votes", "prompt_tokens", "cap")}
                o["tb"] = False
                o.update({k: v for k, v in r7[late].items() if k not in o})
                r = o
            elif r["mode"] in ("forced", "natural"):
                o = {}
                for k, v in r.items():
                    if k == "mode":
                        o["tb_ids"] = "retokenized"
                    o[k] = v
                r = o
            out.append(r)
        return out
    edit_records(d, f)
    sub_line(L, tb_summary(8, 8, 0, True), tb_summary(7, 7, 0, False))
    set_final(L, recs_of(d), answers=None)
    save_log(d, L)


def m_split_entries(d):
    """Kaggle chunks stdout: the PROBE_TB and summary lines each arrive split across two log entries"""
    L = load_log(d)
    for key in ("PROBE_TB OK", "inline commit: forced"):
        i = idx(L, key)
        s = L[i]["data"]
        c = s.index(key) + len(key) + 7
        L[i:i + 1] = [dict(L[i], data=s[:c]), dict(L[i], data=s[c:])]
    save_log(d, L)


def m_v74_no_rows8_lines(d):
    """v7.4 whose merge never happened: no 'rows8: 8 rows' line (R3)"""
    save_log(d, drop_lines(load_log(d), "rows8: 8 rows"))


def m_v74_rows8_fallback(d):
    """v7.4 where one task's merged decode failed and fell back to version 7's batches (build_hybrid's own line + the
    traceback.print_exc() it prints on stderr)"""
    L = load_log(d)
    i = idx(L, "[Rank 0] finished 0934a4d8")
    t = L[i]["time"] - 5.0
    tb = ("Traceback (most recent call last):\n  File \"/kaggle/working/arc_solver.py\", line 612, in worker\n"
          "    dfs_result = rows8_dfs(model, tokens, rows8_halves[tuple(subkeys)], max_new_tokens, max_score,\n"
          "RuntimeError: CUDA error: an illegal memory access was encountered\n")
    L[i:i] = [{"stream_name": "stdout", "time": round(t, 9), "data": "[Rank 0] rows8 failed for puzzle 0934a4d8, version 7 "
               "batches for the rest: RuntimeError('CUDA error: an illegal memory access was encountered')\r\n"},
              {"stream_name": "stderr", "time": round(t, 9), "data": tb}]
    save_log(d, L)


def m_v73t_no_temp(d):
    """a T build's log without its QWEN_TEMP line (the T slug; the line is what certifies T 1.0)"""
    save_log(d, drop_lines(load_log(d), "QWEN_TEMP"))


# name: (base fixture, mutation, what it models)
MUTATIONS = {
    "m01_defect1_cand": ("v73", m_defect1_cand, "qwen_phase defect 1 (R1's records): A1 cut 2 TB traces inside the phrase, votes 1"),
    "m02_defect1_blank": ("v73", m_defect1_blank, "defect 1 on 2 blank aborts (committed; 1 unparsed)"),
    "m03_cand_abort": ("v73", m_cand_abort, "a normal A1 abort of an NVARC-candidate output (no commit by design)"),
    "m04_no_probe_tb": ("v73", m_no_probe_tb, "the PROBE_TB line is missing"),
    "m05_probe_skip": ("v73", m_probe_skip, "PROBE_TB SKIP (the probe closed early); forced records exact"),
    "m06_holder_refused": ("v73", m_holder_refused, "holder sha refusal: TB off at start"),
    "m07_tb_server_fallback": ("v73", m_tb_server_fallback, "the TB server did not come up: plain restart at start"),
    "m08_guard_flip": ("v73", m_guard_flip, "mid-run guard flip (forced record 2 misplaced)"),
    "m09_engine_death": ("v73", m_engine_death, "ENGINE_DEATH + one plain restart + 8 requeued"),
    "m10_lost_stream_live": ("v73", m_lost_stream_live, "one stream lost on a live server (recommitted)"),
    "m11_deep_gemm_server": ("v73", m_deep_gemm_server, "WARNING-level deep_gemm Traceback in vllm_server.log"),
    "m12_deep_gemm_notebook": ("v73", m_deep_gemm_notebook, "the same Traceback in the notebook log"),
    "m13_qwen_temp_non_t": ("v73", m_qwen_temp_non_t, "a QWEN_TEMP 1.0 line in a non-T build"),
    "m14_no_token_ids": ("v73", m_no_token_ids, "vLLM sends no streamed token_ids"),
    "m15_split_entries": ("v73", m_split_entries, "TB lines split across Kaggle log entries"),
    "m16_unparsed_blank_abort": ("v73", m_unparsed_blank_abort, "control: a blank A1 abort whose commit did not parse"),
    "m17_v74_no_rows8_lines": ("v74", m_v74_no_rows8_lines, "v7.4 without any 'rows8: 8 rows' line"),
    "m18_v74_no_probe_tb": ("v74", m_no_probe_tb, "v7.4 with the PROBE_TB line missing"),
    "m19_v74_rows8_fallback": ("v74", m_v74_rows8_fallback, "v7.4: one task's rows8 decode fell back (+ its traceback)"),
    "m20_v73t_no_temp": ("v73t", m_v73t_no_temp, "a T build without its QWEN_TEMP line"),
}

# pre-registered (2026-10-28 ~14 UTC, before the readout fixes ran on them; SATURDAY_BUILDS.md 3.4): the saturday_go
# verdict for the kernel name, the FAIL ids of v8_commit_readout.py, the rows8 check's verdict (v7.4 only), and readout
# lines that must have a given status
EXPECT = {
    "v73": ("v73", "PASS", [], None, {}),
    "v74": ("v74", "PASS", [], "PASS", {}),
    "v73t": ("v73t", "PASS", [], None, {}),
    "m01_defect1_cand": ("v73", "PASS", [], None, {"3b": "PASS", "3c": "WARN", "G3": "WARN"}),
    "m02_defect1_blank": ("v73", "PASS", [], None, {"3b": "PASS", "3c": "WARN"}),
    "m03_cand_abort": ("v73", "PASS", [], None, {"3b": "PASS", "3c": "PASS", "G3": "WARN"}),
    "m04_no_probe_tb": ("v73", "TB_ONLY", ["TB1", "TB5"], None, {}),
    "m05_probe_skip": ("v73", "PASS", [], None, {"TB1": "WARN", "TB5": "PASS"}),
    "m06_holder_refused": ("v73", "TB_ONLY", ["TB0", "TB1", "TB2", "TB4", "TB5"], None, {"TB3": "PASS", "TB7": "INFO"}),
    "m07_tb_server_fallback": ("v73", "TB_ONLY", ["TB1", "TB2", "TB3", "TB4", "TB5"], None,
                               {"TB0": "PASS", "TB7": "INFO", "2a": "PASS", "G1": "WARN"}),
    "m08_guard_flip": ("v73", "TB_ONLY", ["TB2", "TB3", "TB4"], None, {}),
    "m09_engine_death": ("v73", "FAIL", None, None, {"TB6": "FAIL"}),
    "m10_lost_stream_live": ("v73", "PASS", [], None, {"TB6": "WARN"}),
    "m11_deep_gemm_server": ("v73", "PASS", [], None, {"G1": "PASS"}),
    "m12_deep_gemm_notebook": ("v73", "PASS", [], None, {"G1": "WARN"}),
    "m13_qwen_temp_non_t": ("v73", "FAIL", [], None, {}),
    "m14_no_token_ids": ("v73", "TB_ONLY", ["TB1", "TB2", "TB3", "TB5"], None, {}),
    "m15_split_entries": ("v73", "PASS", [], None, {}),
    "m16_unparsed_blank_abort": ("v73", "FAIL", ["3b"], None, {}),
    "m17_v74_no_rows8_lines": ("v74", "FAIL", [], "FAIL", {}),
    "m18_v74_no_probe_tb": ("v74", "TB_ONLY", ["TB1", "TB5"], "PASS", {}),
    "m19_v74_rows8_fallback": ("v74", "PASS", [], "PASS", {"G1": "WARN"}),
    "m20_v73t_no_temp": ("v73t", "FAIL", [], None, {}),
}


def build_all(out):
    """every fixture under out -> {name: dir}"""
    D = {}
    D["v73"] = build_v73(os.path.join(out, "v73_commit_realtb"))
    D["v74"] = build_v74(D["v73"], os.path.join(out, "v74_commit_realtb"))
    D["v73t"] = build_v73t(D["v73"], os.path.join(out, "v73t_commit_realtb"))
    for name, (base, fn, _) in MUTATIONS.items():
        d = os.path.join(out, "realtb_mut", name)
        shutil.copytree(D[base], d)
        fn(d)
        D[name] = d
    prov = {"builder": os.path.relpath(__file__, ROOT).replace("\\", "/"), "builder_sha256": sha(__file__),
            "sources": {os.path.relpath(p, ROOT).replace("\\", "/"): sha(p) for p in sorted(
                [os.path.join(V7C, n) for n in os.listdir(V7C)] + [os.path.join(R1, n) for n in (
                    "qwen.log", "qwen_records.jsonl", "qwen_records_timing.jsonl", "rehearsal_events.jsonl",
                    "vllm_server.log")])},
            "fixtures": {n: os.path.relpath(d, out).replace("\\", "/") for n, d in D.items()},
            "mutations": {n: m[2] for n, m in MUTATIONS.items()}}
    with open(os.path.join(out, "realtb_provenance.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(prov, f, indent=1)
    return D


NAMES = ("v73_commit_realtb", "v74_commit_realtb", "v73t_commit_realtb", "realtb_mut", "realtb_provenance.json")


def compare(a, b):
    """-> list of differing relative paths between dirs a and b (recursive)"""
    bad = []
    for root, _, files in os.walk(a):
        for n in files:
            p = os.path.join(root, n)
            q = os.path.join(b, os.path.relpath(p, a))
            if not os.path.exists(q) or not filecmp.cmp(p, q, shallow=False):
                bad.append(os.path.relpath(p, a))
    for root, _, files in os.walk(b):
        for n in files:
            if not os.path.exists(os.path.join(a, os.path.relpath(os.path.join(root, n), b))):
                bad.append(os.path.relpath(os.path.join(root, n), b) + " (extra)")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="rebuild into a temp dir and compare with the dirs on disk")
    a = ap.parse_args(argv)
    if a.check:
        td = tempfile.mkdtemp(prefix="realtb_check_")
        try:
            build_all(td)
            bad = []
            for n in NAMES:
                p, q = os.path.join(HERE, n), os.path.join(td, n)
                if os.path.isdir(q):
                    bad += [n + "/" + x for x in (compare(q, p) if os.path.isdir(p) else ["(missing on disk)"])]
                elif not os.path.exists(p) or not filecmp.cmp(p, q, shallow=False):
                    bad.append(n)
            print("CHECK", "OK" if not bad else f"FAILED: {bad[:12]}")
            return 1 if bad else 0
        finally:
            shutil.rmtree(td, ignore_errors=True)
    for n in NAMES:
        p = os.path.join(HERE, n)
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)
    D = build_all(HERE)
    for n, d in D.items():
        print(f"  {n:26s} {os.path.relpath(d, ROOT)}")
    print("BUILT", len(D), "fixture dirs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
