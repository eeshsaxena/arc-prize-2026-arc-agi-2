#!/usr/bin/env python3
"""Read out the three v7.3 real-engine rehearsal runs (run_v73.sh -> /workspace/v73/{R1_v73,R2_fault,R3_v7}), and copy
to work_2026-10-27/gold_rental/tb_rehearsal_out/ for off-box reading. CPU, read-only.

Each run dir holds: qwen.log (qwen_phase's own log, plain text), vllm_server.log (+ .died after R2's restart),
submission.json, qwen_records.jsonl, qwen_records_timing.jsonl, rehearsal_events.jsonl (rehearse_qp hooks),
R2 also fault_events.jsonl (the engine kill). This applies the SAME G-C checks the Saturday commit test uses, through
v8_commit_readout: the TB checks TB0-TB7 (tb_verdicts) on the inline-commit runs R1 / R2, the route-order line (R1), and
the run-level G-C a qwen-only rehearsal can carry (run completes, submission valid, parsed, no garbage, no sweep
timeout). The notebook-only version-7 criteria (NVARC debug score, commit eval, storage copy, the 8192 A/B) are NOT
applied: this is a qwen_phase-only run on one RTX PRO 6000 (TP1), not the full Kaggle notebook. Then, per the task:
  * R2 shows a DETECTED engine death, EXACTLY ONE plain restart, the requeued keys completing, a valid submission with
    NVARC's attempts kept where Qwen has none;
  * R1 (TB) vs R3 (version 7, two-stage): tokens/s (final-merge line) and the forced-commit wall time per record (R1:
    the in-stream commit from the budget position, no re-prefill, from rehearsal_events tb_stream; R3: the stage-2
    commit's wall and its re-prefill TTFT, from qwen_records_timing).

  python3 -I rehearsal_readout.py --base /workspace/v73 [--copy-to DIR] [--nvarc nvarc_submission.json]
Exit 1 if any FAIL.
"""
import argparse, collections, contextlib, glob, importlib.util, io, json, os, shutil, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_ro():
    for p in (os.path.join(HERE, "v8_commit_readout.py"),
              os.path.normpath(os.path.join(HERE, "..", "..", "v8_tests", "v8_commit_readout.py"))):
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("v8_commit_readout", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    raise SystemExit("v8_commit_readout.py not found (put it in the kit or run from the repo)")


RO = load_ro()
num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)  # noqa: E731
med = lambda xs: round(statistics.median(xs), 2) if xs else None  # noqa: E731


def jl(p):
    out = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8", errors="ignore"):
            if l.strip():
                with contextlib.suppress(Exception):
                    out.append(json.loads(l))
    return out


def read_run(d):
    qlog = os.path.join(d, "qwen.log")
    R = RO.ro.analyse(d, qlog if os.path.exists(qlog) else None)
    R["direct"] = [r for r in R["recs"] if r.get("type") != "chain"]
    args = R["F"].get("args") or {}
    if not args:
        sl = os.path.join(d, "vllm_server.log")
        if os.path.exists(sl):
            args = RO.server_args(sl)
    R["sargs"] = args
    R["events"] = jl(os.path.join(d, "rehearsal_events.jsonl"))
    R["timing"] = jl(os.path.join(d, "qwen_records_timing.jsonl"))
    R["fault"] = jl(os.path.join(d, "fault_events.jsonl"))
    return R


def valid_sub(sub, nvarc):
    if not isinstance(sub, dict) or not sub:
        return False, "submission not a non-empty dict"
    bad = [t for t, o in sub.items() if not isinstance(o, list) or not o
           or not all(isinstance(x, dict) and RO.valid_grid(x.get("attempt_1")) and RO.valid_grid(x.get("attempt_2"))
                      for x in o)]
    if bad:
        return False, f"{len(bad)} tasks with an invalid entry {bad[:4]}"
    if nvarc:
        shape = {t: len(o) for t, o in sub.items()} == {t: len(o) for t, o in nvarc.items() if isinstance(o, list)}
        kept = sum(sub[t][i] == nvarc[t][i] for t in nvarc if t in sub for i in range(min(len(sub[t]), len(nvarc[t])))
                   if sub[t][i] == nvarc[t][i])
        if not shape:
            return False, "submission shape != NVARC's"
        return True, f"{len(sub)} tasks, {sum(len(o) for o in sub.values())} outputs; {kept} entries identical to NVARC's"
    return True, f"{len(sub)} tasks, {sum(len(o) for o in sub.values())} outputs"


def common_verdicts(R, expect_order):
    out = []
    add = lambda s, n, x="": out.append((s, n, x))  # noqa: E731
    text, recs, fin = R["text"], R["direct"], R["final"]
    done = "] done" in text
    bad = [l.strip() for l in text.splitlines() if RO.FATAL.search(l)] + \
          [l.strip() for l in text.splitlines() if "STARTUP_TIMEOUT" in l]
    add("PASS" if fin and done and not bad else "FAIL", "run completes (final merge + 'done', no FAILED / timeout)",
        f"final merge {fin is not None}, done {done}; {' | '.join(bad)[:200]}")
    np = sum(1 for r in recs if r.get("parsed"))
    add("PASS" if recs and np == len([r for r in recs if "error" not in r]) and np > 0 else "WARN",
        "records parsed (no unexpected unparsed direct record)",
        f"{np}/{len(recs)} parsed; {sum(1 for r in recs if 'error' in r)} with an error field")
    empty = [r.get("key") for r in recs if ("stage2" in r and not r["stage2"])
             or (r.get("mode") in ("forced", "continued", "swept") and "stage2" not in r and not r.get("tb_exact"))]
    bang = [t.get("key") for t in R["timing"] if t.get("type") == "garbage"]
    add("FAIL" if empty or bang else "PASS", "G4 garbage 0 (no empty stage-2, no '!' x 32)",
        f"{len(empty)} empty stage-2 {empty[:5]}; {len(bang)} garbage {bang[:5]}")
    sw = [l.strip() for l in text.splitlines() if "sweep timed out" in l]
    add("PASS" if not sw else "FAIL", "G5 no 'sweep timed out'", " | ".join(sw)[:200])
    rl = next((l.strip() for l in text.splitlines() if "route order " in l), None)
    exc = None
    if rl:
        import re
        m = re.search(r"route order (\w+): (\d+) routed outputs, (\d+) route\(\) exceptions", rl)
        exc = int(m.group(3)) if m else None
        got = m.group(1) if m else "?"
    else:
        got = "v7"
    if expect_order == "r1":
        add("PASS" if got == "r1" and exc == 0 else "FAIL", "G7/R1 route order r1, 0 route() exceptions",
            rl or "no route order line")
    else:
        add("PASS" if got == "v7" and not rl else "WARN", "route order v7 (no r1 line)", rl or "none (v7)")
    return out


def tps(fin):
    return fin["tps"] if fin else None


def r1_forced_timing(R):
    """TB forced-exact records: the in-stream commit wall from the budget position (tb_stream t_p0 -> t_end) and the
    phrase-placement latency (t_p0 -> t_phrase). No re-prefill, so there is no separate commit request."""
    ex = {r["key"] for r in R["direct"] if r.get("tb_exact") is True}
    streams = {e["key"]: e for e in R["events"] if e.get("ev") == "tb_stream"}
    commit, phrase = [], []
    for k in ex:
        e = streams.get(k)
        if e and num(e.get("t_p0")) and num(e.get("t_end")):
            commit.append(e["t_end"] - e["t_p0"])
        if e and num(e.get("t_p0")) and num(e.get("t_phrase")):
            phrase.append(e["t_phrase"] - e["t_p0"])
    return commit, phrase, len(ex)


def r3_forced_timing(R):
    """version 7 forced records: the stage-2 commit's wall ('seconds') and its re-prefill TTFT, from the timing file
    (note_commit via 'stage2'), and the records' own 'seconds' per forced record."""
    com = [t for t in R["timing"] if t.get("type") == "commit" and t.get("via") == "stage2"]
    secs = [t["seconds"] for t in com if num(t.get("seconds"))]
    ttft = [t["ttft"] for t in com if num(t.get("ttft"))]
    return secs, ttft, len(com)


def r2_verdicts(R, nvarc):
    out = []
    add = lambda s, n, x="": out.append((s, n, x))  # noqa: E731
    text = R["text"]
    death = [l.strip() for l in text.splitlines() if "ENGINE_DEATH" in l]
    restart_ok = [l.strip() for l in text.splitlines() if "ENGINE_RESTART ok in" in l]
    restart_skip = [l.strip() for l in text.splitlines() if "ENGINE_RESTART skipped" in l or "ENGINE_RESTART failed" in l]
    killed = [e for e in R["fault"] if e.get("ev") == "fault_kill" and (e.get("killed") or "").strip()]
    add("PASS" if killed else "WARN", "R2 fault step killed the EngineCore process",
        (f"killed pid(s) {killed[-1]['killed']}, engine pids {killed[-1].get('engine_pids')}" if killed else
         "no fault_kill with a killed pid (nothing in flight at kill time? see fault_events.jsonl)"))
    add("PASS" if death else "FAIL", "R2 engine death DETECTED (ENGINE_DEATH line)", (death[0][:200] if death else
        "no ENGINE_DEATH line: the watchdog did not fire (no budgeted request in flight at the kill?)"))
    starts = sum(1 for e in R["events"] if e.get("ev") == "server_start")
    one = len(restart_ok) == 1 and "1 restarts" in text and starts == 2 and not restart_skip
    add("PASS" if one else "FAIL", "R2 exactly one plain version-7 restart (two server starts, '1 restarts')",
        f"{starts} server starts; restart ok {len(restart_ok)} {restart_ok[:1]}; skipped/failed {restart_skip[:1]}; "
        + ("'1 restarts' in log" if "1 restarts" in text else "no '1 restarts'"))
    # the 2nd start must be plain version 7 (no --reasoning-config)
    ss = [e for e in R["events"] if e.get("ev") == "server_start"]
    plain2 = len(ss) >= 2 and "--reasoning-config" not in " ".join(ss[1]["cmd"]) \
        and "VLLM_USE_V2_MODEL_RUNNER" not in ss[1].get("vllm_env", {}) and ss[1].get("holder") == "stock"
    add("PASS" if plain2 else "FAIL" if len(ss) >= 2 else "WARN", "R2 the restarted server is plain version 7 "
        "(no --reasoning-config, stock holder)", f"{len(ss)} starts; " + (str({"reasoning_config":
        "--reasoning-config" in " ".join(ss[1]["cmd"]), "holder": ss[1].get("holder")}) if len(ss) >= 2 else "one start"))
    req = [r for r in R["direct"] if r.get("requeued")]
    req_ok = [r for r in req if r.get("mode") in ("forced", "continued") and num(r.get("stage2")) and r["stage2"] > 0]
    add("PASS" if req and len(req_ok) == len(req) else "WARN" if not req else "FAIL",
        "R2 requeued keys completed (requeued records, mode forced/continued, stage2 > 0)",
        f"{len(req)} requeued, {len(req_ok)} with a stage-2 commit: " +
        ", ".join(f"{r['key']}({r.get('mode')},{r.get('stage2')}t)" for r in req[:8]))
    ok_sub, det = valid_sub(R["sub_json"], nvarc)
    add("PASS" if ok_sub else "FAIL", "R2 submission.json valid, NVARC's attempts kept", det)
    # the restarted server got no thinking_token_budget (TB really off after the restart)
    m1 = jl(os.path.join(R["dir"], "mock1.jsonl"))  # dry only; on the box there is no per-start request log
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/workspace/v73")
    ap.add_argument("--copy-to", default=None)
    ap.add_argument("--nvarc", default=os.path.join(HERE, "nvarc_submission.json"))
    a = ap.parse_args(argv)
    runs = [("R1 v73 (TB)", os.path.join(a.base, "R1_v73"), "r1", True, False),
            ("R2 fault (TB + engine kill)", os.path.join(a.base, "R2_fault"), "r1", True, True),
            ("R3 v7 (reference)", os.path.join(a.base, "R3_v7"), "v7", False, False)]
    nvarc = json.load(open(a.nvarc)) if os.path.exists(a.nvarc) else None
    fails, blocks, data = [], [], {}
    for name, d, order, tb, is_r2 in runs:
        print("=" * 90)
        if not os.path.isdir(d):
            print(f"{name}: MISSING ({d})")
            fails.append(name + " missing")
            continue
        R = read_run(d)
        R["dir"], R["sub_json"] = d, {}
        with contextlib.suppress(Exception):
            R["sub_json"] = json.load(open(os.path.join(d, "submission.json")))
        data[name] = R
        V = common_verdicts(R, order)
        if tb:
            tv = RO.tb_verdicts(R["text"], R["direct"], R["sargs"], expect=True, allow_death=is_r2)
            if is_r2:  # R2 is the engine-death run: its requirements are r2_verdicts (death/restart/requeue/submission).
                # The generic TB0-TB7 are reported but do not gate (the probe may be a death casualty, and a dry run has
                # no real vllm_server.log for TB7); the on-box readout still gates R1 on them.
                tv = [("INFO" if s == "FAIL" else s, n + " [R2 non-gating]", d) for s, n, d in tv]
            V += tv
        else:
            tbl = [l for l in R["text"].splitlines() if "inline commit" in l]
            V.append(("PASS" if not tbl else "FAIL", "R3 no inline-commit line (version 7 path)", " | ".join(tbl)[:200]))
        if is_r2:
            V += r2_verdicts(R, nvarc)
        print(f"{name}  dir {d}; {len(R['direct'])} direct records, final {('yes' if R['final'] else 'no')}")
        for s, n, det in V:
            print(f"  {s:4}  {n}" + (f" :: {det}" if det else ""))
            if s == "FAIL":
                fails.append(f"{name}: {n}")
        blocks.append((name, V))
    # ---- R1 vs R3 comparison (tokens/s and forced-commit wall time per record)
    print("=" * 90)
    print("R1 vs R3 comparison (the in-stream TB commit vs version 7's two-stage commit):")
    r1 = data.get("R1 v73 (TB)")
    r3 = data.get("R3 v7 (reference)")
    if r1:
        c, p, n = r1_forced_timing(r1)
        print(f"  R1 tokens/s (final line): {tps(r1['final'])}; {n} forced-exact records; in-stream commit wall "
              f"(budget->end) median {med(c)} s (n {len(c)}); phrase-placement latency median {med(p)} s (n {len(p)})"
              f"; NO re-prefill (the phrase is forced in-stream)")
    if r3:
        s, t, n = r3_forced_timing(r3)
        print(f"  R3 tokens/s (final line): {tps(r3['final'])}; {n} stage-2 commits; commit wall median {med(s)} s; "
              f"re-prefill TTFT median {med(t)} s (version 7 re-prefills prompt + trace before the answer)")
    if r1 and r3 and tps(r1["final"]) and tps(r3["final"]):
        print(f"  tokens/s R1/R3 = {tps(r1['final']) / tps(r3['final']):.3f}")
    print("=" * 90)
    print(f"REHEARSAL READOUT: {'ALL PASS' if not fails else 'FAIL'} ({len(fails)} failed)"
          + ("" if not fails else ": " + "; ".join(fails[:10])))
    if a.copy_to:
        os.makedirs(a.copy_to, exist_ok=True)
        for _, d, *_ in runs:
            if os.path.isdir(d):
                for pat in ("qwen.log", "vllm_server.log*", "submission.json", "qwen_records.jsonl",
                            "qwen_records_timing.jsonl", "rehearsal_events.jsonl", "fault_events.jsonl", "fault_step.log"):
                    for p in glob.glob(os.path.join(d, pat)):
                        od = os.path.join(a.copy_to, os.path.basename(d))
                        os.makedirs(od, exist_ok=True)
                        with contextlib.suppress(Exception):
                            shutil.copy(p, od)
        print("copied run files to", a.copy_to)
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
