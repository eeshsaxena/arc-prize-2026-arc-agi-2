#!/usr/bin/env python3
"""X1-T speed rule (c) (pre-registered 2026-10-28, code ~06:40 UTC, written up ~09:40 UTC, before any X1-T-K or T-build
result: X1TK_PREREG.md
"Speed rule", SATURDAY_RUNBOOK2.md 4.3, saturday_go.py twin_overlay / ev). Temperature 1.0 lowers MTP acceptance (EXP-T's
Kaggle server log at T 0.6: mean acceptance length 2.540 over the 475 lines with >= 20 running, 299 tok/s; the
fresh-levers model predicts 2.26-2.42 at T 1.0, 4-11 % fewer tok/s), and X1-T-K's rho counts tokens only. So a T 1.0
build replaces its T 0.6 twin only if (a) X1TK VERDICT GO, (b) its own G-C commit passes, and (c)
    speed-adjusted rho = X1-T-K rho x Q >= 1.10,
with Q = the T build's commit run / its twin's commit run (both G-C commit runs: the same smoke queue settings, the same
build apart from the temperature), measured from what a commit output holds:
  1. Qwen decode tok/s: vllm_server.log "Avg generation throughput" on decode-only stat lines (prompt throughput 0.0,
     0 waiting, >= 8 running), matched by the number running: Q = exp(sum_R w_R ln(G_T(R) / G_C(R)) / sum_R w_R),
     G(R) = the mean generation throughput of a run's lines at R running, w_R = min(the two runs' line counts at R).
     Comparable only if sum_R w_R >= 12 (two minutes of matched decode);
  2. otherwise the MTP mean acceptance length, token-weighted: 1 + k x accepted / drafted over the "SpecDecoding
     metrics" lines logged with >= 8 running (k = num_speculative_tokens, 2), each run needing >= 12 such lines;
  3. neither: INVALID (no speed measure): the twin stays at T 0.6.
The rho is the one printed on the X1TK VERDICT line. saturday_go.py books a T build's EV at the speed-adjusted rho.
Which run is which (added 10-28 with the real-TB fixtures, v8_tests/fixtures/): the T build's notebook log must carry
build_hybrid's 'QWEN_TEMP: temperature <t>' line (t != 0.6) and the twin's must carry none; otherwise INVALID (swapped
arguments would invert Q, so a slower T run would read faster).
Info only, never gates: the kernel log's "final merge ... tok/s", the timing file's commit decode rate, the key overlap
of the two queues, and the simple acceptance mean over lines with >= 20 running (EXP-T's 2.540 definition).

  python v8_tests/t_speed_check.py <T build commit out> <twin commit out> --rho R   last line "T SPEED: PASS|FAIL|INVALID"
  python v8_tests/t_speed_check.py --selftest     (version 7's real commit output work_2026-10-23/v4b_v7_commit)
Standard library only, CPU only.
"""
import argparse, glob, json, math, os, re, shutil, statistics, sys, tempfile

SPEED_GATE, R_MIN, MIN_LINES, R_INFO = 1.10, 8, 12, 20
EXPT_ACC_T06 = 2.540  # EXP-T 10-27 (T 0.6, MTP k=2, 24 seqs): simple mean over its 475 lines with >= 20 running
TS = r"(\d\d-\d\d \d\d:\d\d:\d\d) \[[^\]]*\] "
STAT = re.compile(TS + r"Engine \d+: Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) "
                  r"tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs")
SPEC = re.compile(TS + r"SpecDecoding metrics: Mean acceptance length: ([\d.]+),.*?Accepted: (\d+) tokens, Drafted: "
                  r"(\d+) tokens")
NSPEC = re.compile(r"'num_speculative_tokens': (\d+)")
MERGE = re.compile(r"final merge: .*?(\d+) completion tokens in ([\d.]+) min = (\d+) tok/s")
QTEMP = re.compile(r"QWEN_TEMP: temperature ([0-9.]+)")  # build_hybrid.py QWEN_TEMP's log line (a T build only)
QTEMP_LINE = "QWEN_TEMP: temperature 1.0 on every request (version 7: 0.6; top_p 0.95, top_k 20 unchanged)"
V7C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "work_2026-10-23", "v4b_v7_commit")


def server_log(d):
    p = os.path.join(d, "vllm_server.log")
    if os.path.exists(p):
        return p
    hits = sorted(glob.glob(os.path.join(d, "**", "vllm_server.log"), recursive=True))
    return hits[0] if hits else None


def parse_run(d):
    """one commit output dir -> {log, stats [(prompt, gen, running, waiting)], specs [(acc, accepted, drafted, running
    or None)], k, merge tok/s, timing commit decode tok/s, record keys}"""
    r = {"dir": d, "log": server_log(d), "stats": [], "specs": [], "k": 2, "merge": None, "timing": None, "keys": set(),
         "temps": []}
    if r["log"]:
        last = {}
        for line in open(r["log"], encoding="utf-8", errors="ignore"):
            m = STAT.search(line)
            if m:
                last[m.group(1)] = (float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)))
                r["stats"].append(last[m.group(1)])
                continue
            m = SPEC.search(line)
            if m:  # vLLM logs it right after the stat line of the same second
                st = last.get(m.group(1))
                r["specs"].append((float(m.group(2)), int(m.group(3)), int(m.group(4)), st[2] if st else None))
                continue
            m = NSPEC.search(line) if "non-default args" in line else None
            if m:
                r["k"] = int(m.group(1))
    for p in sorted(glob.glob(os.path.join(d, "*.log"))):
        if os.path.basename(p) == "vllm_server.log":
            continue
        try:
            L = json.load(open(p, encoding="utf-8", errors="ignore"))
            txt = "".join(e.get("data", "") for e in L if isinstance(e, dict)) if isinstance(L, list) else ""
        except ValueError:
            txt = open(p, encoding="utf-8", errors="ignore").read()
        for m in MERGE.finditer(txt):
            r["merge"] = int(m.group(3))
        r["temps"] += [float(x) for x in QTEMP.findall(txt)]
    for p in sorted(glob.glob(os.path.join(d, "*_timing.jsonl"))):
        n = s = 0.0
        for line in open(p, encoding="utf-8", errors="ignore"):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "commit" and e.get("ttft") is not None and e.get("seconds", 0) > e["ttft"]:
                n, s = n + e.get("tokens", 0), s + e["seconds"] - e["ttft"]
        r["timing"] = round(n / s, 1) if s > 0 else None
    p = os.path.join(d, "qwen_records.jsonl")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="ignore"):
            try:
                r["keys"].add(json.loads(line)["key"])
            except (ValueError, KeyError, TypeError):
                pass
    return r


def toks_ratio(T, C):
    """decode tok/s at matched concurrency -> (Q or None if not comparable, matched lines)"""
    def by_r(run):
        g = {}
        for P, G, R, W in run["stats"]:
            if P == 0 and W == 0 and R >= R_MIN:
                g.setdefault(R, []).append(G)
        return g
    gt, gc = by_r(T), by_r(C)
    num = den = 0.0
    for R in sorted(set(gt) & set(gc)):
        mt, mc = statistics.mean(gt[R]), statistics.mean(gc[R])
        if mt > 0 and mc > 0:
            w = min(len(gt[R]), len(gc[R]))
            num, den = num + w * math.log(mt / mc), den + w
    return (math.exp(num / den) if den >= MIN_LINES else None), int(den)


def acc_len(run):
    """token-weighted MTP mean acceptance length over the spec lines logged with >= R_MIN running -> (value, lines)"""
    L = [(A, D) for a, A, D, R in run["specs"] if R is not None and R >= R_MIN and D > 0]
    return (1 + run["k"] * sum(x[0] for x in L) / sum(x[1] for x in L) if L else None), len(L)


def acc_info(run):
    """EXP-T's definition (info only): the simple mean of the logged acceptance over lines with >= 20 running"""
    L = [a for a, A, D, R in run["specs"] if R is not None and R >= R_INFO]
    return (round(statistics.mean(L), 3) if L else None), len(L)


def speed(t_dir, c_dir, rho):
    """rule (c) -> {verdict PASS | FAIL | INVALID, rho, q, measure, rho_adj (None if INVALID), line, info}"""
    T, C = parse_run(t_dir), parse_run(c_dir)
    at, nt = acc_len(T)
    ac, nc = acc_len(C)
    it, ic = acc_info(T), acc_info(C)
    info = ["server logs: T %s (%d stat / %d spec lines), twin %s (%d / %d)" % (T["log"], len(T["stats"]), len(T["specs"]),
                                                                              C["log"], len(C["stats"]), len(C["specs"])),
            "MTP acceptance, token-weighted, >= %d running: T %s (%d lines) vs twin %s (%d lines); simple mean >= %d "
            "running: T %s (%d) vs twin %s (%d); EXP-T at T 0.6: %.3f" % (
                R_MIN, at and round(at, 3), nt, ac and round(ac, 3), nc, R_INFO, it[0], it[1], ic[0], ic[1], EXPT_ACC_T06),
            "final merge tok/s (client side): T %s vs twin %s; commit decode tok/s (timing file): T %s vs twin %s" % (
                T["merge"], C["merge"], T["timing"], C["timing"]),
            "queues: %d keys in common of %d (T) / %d (twin) records" % (len(T["keys"] & C["keys"]), len(T["keys"]),
                                                                          len(C["keys"])),
            "QWEN_TEMP lines: T %s, twin %s" % (T["temps"] or "none", C["temps"] or "none")]
    out = {"verdict": "INVALID", "rho": rho, "q": None, "measure": None, "rho_adj": None, "info": info}
    why = [n + " has no vllm_server.log" for n, r in (("the T build's output", T), ("the twin's output", C))
           if not r["log"]]
    if rho is None:
        why.append("no X1-T-K rho")
    q, m = toks_ratio(T, C)
    if q is not None:
        out["measure"] = "decode tok/s at matched concurrency, %d matched lines" % m
    elif at and ac and nt >= MIN_LINES and nc >= MIN_LINES and T["k"] == C["k"]:
        q = at / ac
        out["measure"] = ("MTP mean acceptance length %.3f / %.3f, %d / %d lines (tok/s not comparable: %d matched lines "
                          "< %d)" % (at, ac, nt, nc, m, MIN_LINES))
    elif not why:
        why.append("no speed measure (%d matched decode lines < %d; acceptance lines T %d / twin %d, k %s / %s)" % (
            m, MIN_LINES, nt, nc, T["k"], C["k"]))
    # which run is which (10-28 real-TB fixtures): the T build logs build_hybrid's QWEN_TEMP line, its T 0.6 twin none;
    # swapped arguments would invert Q (a slower T run would read faster)
    if not T["temps"] or any(t == 0.6 for t in T["temps"]):
        why.append("the T build's notebook log has no 'QWEN_TEMP: temperature' line != 0.6 (%s): arguments swapped, or not "
                   "a T build" % (T["temps"] or "none"))
    if C["temps"]:
        why.append("the twin's notebook log has a QWEN_TEMP line (temperature %s): not the T 0.6 twin" % C["temps"][0])
    if why:
        out["line"] = "T SPEED: INVALID %s -> the twin stays at T 0.6" % "; ".join(why)
        return out
    adj = rho * q
    out.update(q=q, rho_adj=adj, verdict="PASS" if round(adj, 9) >= SPEED_GATE else "FAIL")
    out["line"] = "T SPEED: %s speed-adjusted rho %.3f = X1-T-K rho %.2f x Q %.3f (%s) %s %.2f" % (
        out["verdict"], adj, rho, q, out["measure"], ">=" if out["verdict"] == "PASS" else "<", SPEED_GATE)
    return out


# ---------------------------------------------------------------- selftest
def add_temp_line(d, line=QTEMP_LINE):
    """build_hybrid's QWEN_TEMP log line into the notebook log of commit output d, right after qwen_phase's 'model ...'
    line (a JSON-list Kaggle log: one more entry with that line's clock; a plain-text log: one more line)"""
    for p in sorted(glob.glob(os.path.join(d, "*.log"))):
        if os.path.basename(p) == "vllm_server.log":
            continue
        txt = open(p, encoding="utf-8", errors="ignore").read()
        try:
            L = json.loads(txt)
        except ValueError:
            L = None
        if isinstance(L, list):
            i = next((j for j, e in enumerate(L) if "[qwen +0.0m] model " in e.get("data", "")), len(L) - 1)
            pre = L[i]["data"].split("[qwen +")[0] if L else ""
            L.insert(i + 1, dict(L[i], data=pre + "[qwen +0.0m] " + line + "\r\n") if L else {"data": line + "\n"})
            open(p, "w", encoding="utf-8").write(json.dumps(L, separators=(",", ":"), ensure_ascii=False))
        else:
            open(p, "w", encoding="utf-8").write(txt + ("" if txt.endswith("\n") or not txt else "\n") + line + "\n")
        return d
    open(os.path.join(d, "notebook.log"), "w", encoding="utf-8").write(line + "\n")
    return d


def scaled_copy(src, dst, gen=1.0, acc=1.0, no_decode=False, drop_log=False, temp=False):
    """a copy of a commit output dir whose vllm_server.log has every generation throughput x gen, every accepted count
    x acc (the logged mean acceptance length recomputed), and with no_decode a non-zero prompt throughput on every stat
    line (no decode-only line, so tok/s is not comparable); temp: + the QWEN_TEMP 1.0 log line (a T build's output).
    Also used by test_saturday_go.py."""
    shutil.copytree(src, dst)
    if temp:
        add_temp_line(dst)
    p = os.path.join(dst, "vllm_server.log")
    if drop_log:
        os.remove(p)
        return dst
    if gen == 1.0 and acc == 1.0 and not no_decode:
        return dst
    k = parse_run(src)["k"]

    def st(m):
        s = m.group(0).replace("Avg generation throughput: %s" % m.group(2), "Avg generation throughput: %.1f" %
                               (float(m.group(2)) * gen), 1)
        return s.replace("Avg prompt throughput: 0.0 ", "Avg prompt throughput: 1.0 ", 1) if no_decode else s

    def sp(m):
        A = int(round(int(m.group(2)) * acc))
        D = int(m.group(3))
        s = m.group(0).replace("Accepted: %s tokens" % m.group(2), "Accepted: %d tokens" % A, 1)
        return s.replace("Mean acceptance length: %s," % m.group(1), "Mean acceptance length: %.2f," %
                         (1 + k * A / D if D else 1.0), 1)
    stat = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s")
    spec = re.compile(r"Mean acceptance length: ([\d.]+),.*?Accepted: (\d+) tokens, Drafted: (\d+) tokens")
    txt = open(p, "rb").read().decode("utf-8", "ignore")
    open(p, "wb").write(spec.sub(sp, stat.sub(st, txt)).encode("utf-8"))
    return dst


def selftest(fixture):
    fails = []

    def check(name, ok, detail=""):
        print("  %-4s %s%s" % ("ok" if ok else "FAIL", name, (": " + str(detail)[:300]) if detail != "" else ""))
        if not ok:
            fails.append(name)
    print("SELFTEST on version 7's real commit output %s" % os.path.normpath(fixture))
    r = parse_run(fixture)
    dec = [x for x in r["stats"] if x[0] == 0 and x[3] == 0 and x[2] >= R_MIN]
    a, n = acc_len(r)
    check("parse: 95 stat + 95 spec lines (all paired with a stat line), k 2, final merge 276 tok/s, 24 record keys",
          len(r["stats"]) == 95 and len(r["specs"]) == 95 and all(s[3] is not None for s in r["specs"]) and r["k"] == 2
          and r["merge"] == 276 and len(r["keys"]) == 24, (len(r["stats"]), len(r["specs"]), r["k"], r["merge"],
                                                           len(r["keys"])))
    check("decode-only lines with >= 8 running: 65 (R 8 x2, 9 x34, 10, 19, 24 x27); token-weighted acceptance in "
          "[2.3, 2.7] over >= 12 lines", len(dec) == 65 and n >= MIN_LINES and 2.3 <= a <= 2.7, (len(dec), n, a))
    tmp = tempfile.mkdtemp(prefix="t_speed_selftest_")
    try:
        # the T side is a copy with build_hybrid's QWEN_TEMP line (what a T build logs); the twin is version 7 as it is
        t7 = scaled_copy(fixture, os.path.join(tmp, "t7"), temp=True)
        check("parse: the T copy logs QWEN_TEMP 1.0, version 7 no QWEN_TEMP line", parse_run(t7)["temps"] == [1.0]
              and r["temps"] == [], (parse_run(t7)["temps"], r["temps"]))
        v = speed(t7, fixture, 1.25)
        check("version 7 against itself: tok/s comparable (65 matched lines), Q 1.000, rho 1.25 -> PASS at 1.25",
              v["verdict"] == "PASS" and v["q"] == 1.0 and "65 matched lines" in v["measure"] and v["rho_adj"] == 1.25,
              v["line"])
        check("version 7 against itself at rho 1.10 -> PASS (the gate is >=)", speed(t7, fixture, 1.10)["verdict"]
              == "PASS")
        check("version 7 against itself at rho 1.09 -> FAIL", speed(t7, fixture, 1.09)["verdict"] == "FAIL")
        slow = scaled_copy(fixture, os.path.join(tmp, "slow"), gen=0.9, acc=0.85, temp=True)
        v = speed(slow, fixture, 1.25)
        check("a T run 10 % slower at matched concurrency: Q 0.900 (tok/s wins over acceptance), rho 1.25 -> 1.125 PASS",
              v["verdict"] == "PASS" and abs(v["q"] - 0.9) < 1e-3 and "tok/s" in v["measure"]
              and abs(v["rho_adj"] - 1.125) < 2e-3, v["line"])
        v = speed(slow, fixture, 1.20)
        check("the same at rho 1.20 -> 1.08 FAIL", v["verdict"] == "FAIL" and abs(v["rho_adj"] - 1.08) < 2e-3, v["line"])
        fast = scaled_copy(fixture, os.path.join(tmp, "fast"), gen=1.1, temp=True)
        slow_twin = scaled_copy(fixture, os.path.join(tmp, "slow_twin"), gen=0.9, acc=0.85)
        check("the twin 10 % slower than the T run: Q 1.111, rho 1.00 -> 1.111 PASS",
              abs(speed(t7, slow_twin, 1.0)["q"] - 1 / 0.9) < 2e-3 and speed(fast, fixture, 1.0)["verdict"] == "PASS")
        # 10-28 real-TB fixtures: the order of the two dirs is checked (swapped, a slower T run would read faster)
        v = speed(fixture, slow, 1.25)
        check("swapped arguments (the twin first, the slow T run second) -> INVALID, not Q 1.111 PASS",
              v["verdict"] == "INVALID" and v["rho_adj"] is None and "arguments swapped" in v["line"]
              and "not the T 0.6 twin" in v["line"], v["line"])
        v = speed(fixture, fixture, 1.25)
        check("a T run without its QWEN_TEMP line -> INVALID", v["verdict"] == "INVALID" and "arguments swapped" in v["line"]
              and "not the T 0.6 twin" not in v["line"], v["line"])
        v = speed(t7, t7, 1.25)
        check("a twin with a QWEN_TEMP line -> INVALID", v["verdict"] == "INVALID" and "not the T 0.6 twin" in v["line"]
              and "arguments swapped" not in v["line"], v["line"])
        t06 = add_temp_line(scaled_copy(fixture, os.path.join(tmp, "t06")), QTEMP_LINE.replace("1.0", "0.6", 1))
        check("a 'T' run whose QWEN_TEMP line says 0.6 -> INVALID", speed(t06, fixture, 1.25)["verdict"] == "INVALID")
        nod = scaled_copy(fixture, os.path.join(tmp, "nodecode"), acc=0.75, no_decode=True, temp=True)
        v = speed(nod, fixture, 1.25)
        want = acc_len(parse_run(nod))[0] / acc_len(r)[0]
        check("no decode-only line in the T run: tok/s not comparable -> acceptance fallback (accepted x 0.75: Q %.3f), "
              "rho 1.25 -> FAIL" % want, v["measure"].startswith("MTP mean acceptance") and abs(v["q"] - want) < 1e-9
              and v["verdict"] == "FAIL" and 1.25 * want < SPEED_GATE, v["line"])
        v = speed(scaled_copy(fixture, os.path.join(tmp, "nolog"), drop_log=True, temp=True), fixture, 1.40)
        check("no vllm_server.log in the T output -> INVALID", v["verdict"] == "INVALID" and v["rho_adj"] is None, v["line"])
        check("no X1-T-K rho -> INVALID", speed(t7, fixture, None)["verdict"] == "INVALID")
        empty = os.path.join(tmp, "empty")
        os.makedirs(empty)
        open(os.path.join(empty, "vllm_server.log"), "w").write("INFO nothing here\n")
        add_temp_line(empty)
        v = speed(empty, fixture, 1.40)
        check("a server log with no stat or spec line -> INVALID (no speed measure)", v["verdict"] == "INVALID"
              and "no speed measure" in v["line"] and "QWEN_TEMP" not in v["line"], v["line"])
        print("\n".join("    | " + x for x in speed(slow, fixture, 1.25)["info"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("RESULT", "ALL PASS" if not fails else "FAILED: %s" % fails)
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t_out", nargs="?", help="the T 1.0 build's G-C commit output dir")
    ap.add_argument("twin_out", nargs="?", help="its T 0.6 twin's G-C commit output dir")
    ap.add_argument("--rho", type=float, default=None, help="X1-T-K rho, as printed on the X1TK VERDICT line")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fixture", default=V7C)
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.fixture)
    if not (a.t_out and a.twin_out):
        ap.error("two commit output dirs are required (or --selftest)")
    v = speed(a.t_out, a.twin_out, a.rho)
    print("\n".join(v["info"]))
    print(v["line"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
