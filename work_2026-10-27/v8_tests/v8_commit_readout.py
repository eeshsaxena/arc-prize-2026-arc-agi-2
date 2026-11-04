#!/usr/bin/env python3
"""Read out a v8 hybrid commit (--harness R): every version-7 criterion of work_2026-10-23/v6_commit_readout.py
(NVARC, server, probe, A1 aborts, zombie check, client vs server tokens, storage copy) on the DIRECT records, with
criterion 3 restated for chains, plus the harness checks H1-H12. CPU, read-only, no Kaggle calls.

  python v8_commit_readout.py <commit_dir> [--baseline <dir>] [--mode off|R|A] [--expect-route-order v7|r1]
  (default baseline: v4b_v7_commit = version 7's commit test; default mode: auto, see detect_mode)

<commit_dir> holds what `kaggle kernels output eeshsaxena/arc-agi2-hybrid-v4b -p <dir>` downloads: the notebook log
(<slug>.log), vllm_server.log, submission.json and qwen_records.jsonl (direct records in the v7 schema + one
{"type": "chain"} record per code chain). Exit code 1 if any FAIL.

Mode = the commit's qwen_phase --harness. The notebook log prints no command line, so auto reads what the flag makes
qwen_phase log (detect_mode); --mode (alias --harness) overrides it.
  R / A: unchanged: version 7's criteria with criterion 3 restated for chains, plus H1-H13 (written for harness R;
         an A commit gets the same lines, as before this option existed).
  off (a v7.x build, e.g. v7.3): version 7's criteria with criterion 3 back, 1a replaced by G-C's NVARC line, then
         FORGE_PLAN section 3 G-C for a harness-off build (off_verdicts: 3b 24/24 parsed, G1 run completes, G2
         submission.json valid, G3 routed count == version 7's, G4 garbage 0, G5 no 'sweep timed out', G6 server args
         as version 7's, G7 route order as expected when --expect-route-order is given), and H0 (no chain record, no
         harness / SANDBOX_CHECK line). Version 7's own commit reads PASS (test_v73_readout_off.py).

v7.3 lines (timing_verdicts, every mode, last): T1 commit TTFT (median / max, counts by kind), T2 the server's cached
prompt tokens, T3 /proc/uptime at qwen_phase start, all INFO, from qwen_records*_timing.jsonl (qwen_phase.write_timing);
R1 the 'route order' line of a --route-order r1 run (FAIL on any route() exception, G-C).

v7.3 TB lines (tb_verdicts, after everything else), automatic when the run used --inline-commit (qwen_phase then always
logs 'inline commit: ON' or 'inline commit: OFF (...)'); --inline-commit makes them mandatory (TB0 FAILs without that
line). G-C (FORGE_PLAN section 3, tb_integration.md sections 9 and 12):
  TB0 'inline commit: ON' at start          TB1 'PROBE_TB OK' (SKIP WARNs: the probe proved nothing; FAIL / none FAIL)
  TB2 the final 'inline commit: forced N, exact N, fallbacks K, guard on' line: exact == forced, K == 0, guard on
      (forced 0 WARNs: no forced record in this run; the guard line is reported)
  TB3 no TB-off line mid-run ('inline commit OFF for every new request', the plain-restart fallback at start)
  TB4 records: every direct record carries 'tb'; every forced TB record (requeued ones skipped, section 12) has
      tb_exact; no tb_fallback; the records' exact count == the summary's
  TB5 streamed token_ids: the probe saw > 0 ids (PROBE_TB SKIP logs no count: >= 1 TB record classified on streamed
      ids instead), no record re-tokenized ('tb_ids': 'retokenized')
  TB6 watchdog: no ENGINE_DEATH / ENGINE_RESTART line (G-C FAILs on any), lost streams on a live server or a
      'watchdog error' line WARN
  TB7 the server ran with --reasoning-config whose end string is TB_PHRASE (G6 then ignores reasoning_config); INFO when
      TB was off at start or the TB server did not come up (the plain restart's log replaced it; TB3 FAILs)
The 'non-default args' line of a TB server holds ReasoningConfig(...), which ast.literal_eval refuses; parse_args_text
reads it with ast.parse (calls become {'__call__': name, field: value}).
Real-TB fixture rules (10-28, SATURDAY_BUILDS.md 3.4; fixtures/make_realtb_fixtures.py): 3b does not count an A1 abort
that keeps NVARC's candidate (no commit by design) nor a known qwen_phase defect-1 record (defect1(): A1 cut inside the
forced phrase, commit-only), which 3c (TB runs) WARNs; a TB run whose TB server did not come up reads 2a on the plain
restart's own start (plain_restart_2a), so that branch reads TB_ONLY, not FAIL.
"""
import argparse, ast, collections, contextlib, glob, importlib.util, io, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
W23 = os.path.join(ROOT, "work_2026-10-23")
_spec = importlib.util.spec_from_file_location("v6_commit_readout", os.path.join(W23, "v6_commit_readout.py"))
ro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ro)
MAX_OUTPUTS, MIN_CODE_TASKS = 24, 4  # the commit's --max-outputs / --min-code-tasks (build_hybrid.py HARNESS_COMMIT)
GC_NVARC, OLD_NVARC = 3.0, 2.5  # 'Pass-A-only score' of version 7's commit test; the v4-v6 commits read 2.5
ROUTING = re.compile(r"routing: (\d+) of (\d+) outputs to Qwen \((\d+) without an NVARC candidate\); NVARC dumps for "
                     r"(\d+) outputs")
FATAL = re.compile(r"FAILED, keeping submission\.json|skipping Qwen|Qwen weights not found|Qwen phase skipped|"
                   r"server did not come up|commit scoring failed")
# v7.3 TB (qwen_phase.TB_PHRASE = FORCE_COMMIT minus its trailing blank line)
TB_PHRASE = "\n\nI am out of thinking time, so I will commit to my best answer now.\n</think>"
TB_START = re.compile(r"inline commit: (ON|OFF \(([^\n]*)\))")
TB_PROBE = re.compile(r"PROBE_TB (OK|FAIL|SKIP)[^\n]*")
TB_SUMMARY = re.compile(r"inline commit: forced (\d+), exact (\d+), fallbacks (\d+), guard (on|off); watchdog: (\d+) lost "
                        r"streams, (\d+) restarts")
TB_OFF = re.compile(r"inline commit OFF for every new request \(([^\n]*?)\): version 7|server with the inline commit did not "
                    r"come up|inline commit OFF: TB_PHRASE does not tokenize")
TB_FALLBACK0 = "server with the inline commit did not come up"  # qwen_phase's plain-restart fallback at start
NTB = 20  # TB_PHRASE's ids on Qwen3.8: stage1 - tb_p0 on all 11 forced records of the R1 rehearsal (10-28)


def defect1(r):
    """qwen_phase 2c8e552c's known defect 1 (HANDOFF 10:30 UTC 10-28, NOT fixed on purpose: a fix changes the sha and every
    build): --abort-at's progress check runs on the token count of the whole budgeted request, so when the cap lies within
    19 tokens below --abort-at the check fires INSIDE the server's forced phrase and A1 aborts the trace there. Signature
    in the records (SATURDAY_BUILDS.md 3.4): a TB record ('tb' True), mode 'aborted', finish 'a1_abort', stage1 in
    [p0, p0 + 19] with p0 = cap - 1 (version 7's template leaves one thinking token in the prompt: tb_p0 == cap - 1 on every
    R1 record; R1's 13 such records sit at p0 + 16 / p0 + 17, their tb_stream events t_p0 set and t_phrase null). A normal
    A1 abort sits at --abort-at (6144) far below a G-C cap (~17.7K). Commit-only: the rerun has no --abort-at."""
    try:
        return (r.get("tb") is True and r.get("mode") == "aborted" and r.get("finish") == "a1_abort"
                and r["cap"] - 1 <= r["stage1"] <= r["cap"] - 1 + NTB - 1)
    except (KeyError, TypeError):
        return False


def cand_abort(r):
    """an A1 abort of an output NVARC has a candidate for: qwen_phase keeps NVARC's attempts and sends no commit (version
    7's A1 design, v6), so the record is unparsed by construction"""
    return r.get("mode") == "aborted" and (r.get("votes") or 0) > 0 and "stage2" not in r


def _lit(n):
    """ast node -> plain data: literals as ast.literal_eval, a call Name(k=v) -> {'__call__': 'Name', 'k': v}"""
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Dict):
        return {_lit(k): _lit(v) for k, v in zip(n.keys, n.values)}
    if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
        return [_lit(x) for x in n.elts]
    if isinstance(n, ast.Call):
        d = {"__call__": ast.unparse(n.func)}
        d.update({kw.arg: _lit(kw.value) for kw in n.keywords if kw.arg})
        if n.args:
            d["__args__"] = [_lit(x) for x in n.args]
        return d
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        v = _lit(n.operand)
        return -v if isinstance(v, (int, float)) else ast.unparse(n)
    return ast.unparse(n)  # a Name or anything else: its source text


def parse_args_text(s):
    """The dict after vLLM's 'non-default args:' -> dict; {} if it is not one. Unlike ast.literal_eval it reads the
    ReasoningConfig(...) of a --reasoning-config server."""
    try:
        return ast.literal_eval(s)
    except Exception:
        pass
    try:
        v = _lit(ast.parse(s.strip(), mode="eval").body)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def server_args(server_log):
    """the first 'non-default args:' dict of a vLLM server log (parse_args_text); {} if none / unreadable"""
    try:
        for l in open(server_log, encoding="utf-8", errors="ignore"):
            if "non-default args:" in l:
                return parse_args_text(l.split("non-default args:", 1)[1])
    except Exception:
        pass
    return {}


def tb_used(text):
    """the run was started with --inline-commit: main() then always logs 'inline commit: ON' or 'OFF (...)'"""
    return TB_START.search(text) is not None


def tb_verdicts(text, recs, args, expect=False, allow_death=False):
    """v7.3 TB checks for G-C (module docstring). text: qwen_phase's log; recs: its direct records; args: the server's
    non-default args (parse_args_text). allow_death (the rehearsal's fault run only): ENGINE_DEATH / ENGINE_RESTART, a TB
    switch-off 'engine death' and the guard off at the end are expected there, so they read INFO / PASS.
    -> [(status, name, detail)]; [] when the run did not use --inline-commit and expect is False."""
    out = []
    add = lambda s, n, x="": out.append((s, n, x))  # noqa: E731
    m = TB_START.search(text)
    if not m:
        if expect:
            add("FAIL", "TB0 inline commit ON at start", "no 'inline commit: ON / OFF' line: the run did not use "
                "--inline-commit (an INLINE_COMMIT=1 build always passes it)")
        return out
    add("PASS" if m.group(1) == "ON" else "FAIL", "TB0 inline commit ON at start (the patched holder installed)",
        m.group(0).strip()[:300])
    pr = TB_PROBE.search(text)
    pids = re.search(r"(\d+) ids", pr.group(0)) if pr else None
    if not pr:
        add("FAIL", "TB1 PROBE_TB OK (the phrase exactly at the probe's budget)", "no PROBE_TB line")
    else:
        add({"OK": "PASS", "SKIP": "WARN"}.get(pr.group(1), "FAIL"), "TB1 PROBE_TB OK (the phrase exactly at the probe's "
            "budget; SKIP = the model closed its thinking first, the probe proved nothing)", pr.group(0).strip()[:300])
    sm = TB_SUMMARY.search(text)
    guard = re.search(r"inline commit: guard passed \((\d+)/(\d+) forced records exact\)", text)
    if not sm:
        add("FAIL", "TB2 final 'inline commit: forced N, exact N, fallbacks K' line: exact == forced, K == 0, guard on",
            "no summary line (the Qwen phase did not reach its final merge)")
        n_ex = None
    else:
        f, e, k, g, lost, rs = (int(sm.group(1)), int(sm.group(2)), int(sm.group(3)), sm.group(4), int(sm.group(5)),
                                int(sm.group(6)))
        n_ex = e
        bad = e != f or k != 0 or (g != "on" and not allow_death)
        add("FAIL" if bad else "WARN" if f == 0 else "PASS", "TB2 final 'inline commit: forced N, exact N, fallbacks K' "
            "line: exact == forced, K == 0, guard on" + (" (guard off allowed: fault run)" if allow_death else ""),
            f"forced {f}, exact {e}, fallbacks {k}, guard {g}" + (" (no forced record in this run)" if f == 0 else "")
            + f"; guard line: {guard.group(0) if guard else 'none'}")
    offs = [l.strip() for l in text.splitlines() if TB_OFF.search(l)]
    bad_off = [l for l in offs if not (allow_death and "(engine death)" in l)]
    add("FAIL" if bad_off else "PASS", "TB3 TB stayed on: no 'inline commit OFF for every new request' / plain-restart "
        "fallback line" + (" ('engine death' allowed: fault run)" if allow_death else ""),
        " | ".join(offs)[:400] if offs else "none")
    no_tb = [r.get("key") for r in recs if "tb" not in r]
    forced = [r for r in recs if r.get("tb") and r.get("mode") == "forced" and not r.get("tb_fallback")
              and not r.get("requeued")]
    not_exact = [r.get("key") for r in forced if r.get("tb_exact") is not True]
    fb = [r.get("key") for r in recs if r.get("tb_fallback")]
    ex = [r for r in recs if r.get("tb_exact") is True]
    no_p0 = [r.get("key") for r in ex if not isinstance(r.get("tb_p0"), int)]
    cnt_ok = n_ex is None or len(ex) == n_ex
    add("PASS" if recs and not no_tb and not not_exact and not fb and not no_p0 and cnt_ok else "FAIL",
        "TB4 records: every direct record has 'tb'; every forced TB record (requeued skipped) tb_exact with tb_p0; no "
        "tb_fallback; exact records == the summary's exact",
        f"{len(recs)} records, {len(no_tb)} without 'tb' {no_tb[:4]}; {len(forced)} forced TB records, not exact "
        f"{not_exact[:6]}; fallbacks {fb[:6]}; {len(ex)} exact records (summary {n_ex}); no tb_p0 {no_p0[:4]}; "
        f"requeued {sum(1 for r in recs if r.get('requeued'))}")
    retok = [r.get("key") for r in recs if r.get("tb_ids") == "retokenized"]
    n_ids = int(pids.group(1)) if pids else None
    # PROBE_TB SKIP logs no id count (the probe's trace closed its thinking before the budget); then the evidence is the
    # records: classify_tb marks every TB record it read without streamed ids 'retokenized', so >= 1 classified TB record
    # (natural / continued / forced, not requeued) and none re-tokenized = the ids were streamed (10-28 real-TB fixtures)
    skip = pr is not None and pr.group(1) == "SKIP"
    cls = [r for r in recs if r.get("tb") is True and r.get("mode") in ("natural", "continued", "forced")
           and not r.get("requeued")]
    add("PASS" if not retok and (n_ids or (skip and cls)) else "FAIL", "TB5 streamed token_ids: the probe got > 0 ids "
        "(PROBE_TB SKIP: >= 1 TB record classified on streamed ids), no record re-tokenized (else vLLM sent no per-chunk "
        "token_ids and TB cannot place the phrase)",
        f"probe ids {n_ids if n_ids is not None else '?'}" + (f" (PROBE_TB SKIP: {len(cls)} TB records classified on "
                                                              "streamed ids)" if skip else "")
        + f"; re-tokenized records {len(retok)} {retok[:6]}")
    wl = [l.strip() for l in text.splitlines() if re.search(r"ENGINE_DEATH|ENGINE_RESTART|watchdog: \d+ streams lost|"
                                                            r"watchdog error", l)]
    deaths = [l for l in wl if "ENGINE_DEATH" in l or "ENGINE_RESTART" in l]
    werr = [l for l in wl if "watchdog error" in l]
    lost = int(sm.group(5)) if sm else 0
    if deaths:
        add("INFO" if allow_death else "FAIL", "TB6 watchdog: no ENGINE_DEATH / ENGINE_RESTART (the restart is a safety "
            "net, not an operating mode)" + (" (expected: fault run)" if allow_death else ""), " | ".join(wl)[:500])
    else:
        add("WARN" if lost or werr else "PASS", "TB6 watchdog: no ENGINE_DEATH / ENGINE_RESTART; lost streams on a live "
            "server or a 'watchdog error' line WARN", f"{lost} lost streams; " + (" | ".join(wl)[:400] if wl else
                                                                                   "no watchdog line"))
    rc = args.get("reasoning_config") if isinstance(args, dict) else None
    end = rc.get("reasoning_end_str") if isinstance(rc, dict) else None
    if m.group(1) != "ON":
        add("INFO", "TB7 server --reasoning-config", f"TB was off at start; reasoning_config {rc!r}"[:300])
    elif TB_FALLBACK0 in text:  # the plain version 7 restart truncated vllm_server.log (start_server opens it 'w'): TB3
        add("INFO", "TB7 server --reasoning-config", "the TB server did not come up and qwen_phase restarted it as plain "
            f"version 7 (TB3), whose log replaced the TB server's: reasoning_config {rc!r}"[:300])
    else:
        add("PASS" if end == TB_PHRASE and isinstance(rc, dict) and rc.get("reasoning_start_str") == "<think>" else "FAIL",
            "TB7 server ran with --reasoning-config: start '<think>', end TB_PHRASE",
            "no 'non-default args' line" if not args else f"reasoning_config {rc!r}"[:300])
    return out


def harness_verdicts(R):
    out = []
    add = lambda s, n, d="": out.append((s, n, d))  # noqa: E731
    text, recs = R["text"], R["all_recs"]
    direct = [r for r in recs if r.get("type") != "chain"]
    chains = [r for r in recs if r.get("type") == "chain"]
    fin = R["final"]
    n_chain_out = sum(len(c.get("keys", [])) for c in chains)
    n_err = sum(1 for r in direct if "error" in r)
    add("PASS" if len(direct) + n_chain_out == MAX_OUTPUTS and not n_err and fin and fin["records"] == len(direct) + len(chains)
        else "FAIL", f"3 (v8) direct records + chain outputs == {MAX_OUTPUTS}, no direct error fields, final line counts both",
        f"{len(direct)} direct ({n_err} with errors, {sum(1 for r in direct if r.get('parsed'))} parsed) + {len(chains)} "
        f"chains covering {n_chain_out} outputs; final line records {fin['records'] if fin else '?'}")
    m = re.search(r"harness R: (\d+) code tasks \((\d+) routed outputs[^)]*\) \+ (\d+) direct outputs([^\n]*)", text)
    add("PASS" if m and int(m.group(1)) >= MIN_CODE_TASKS and int(m.group(2)) + int(m.group(3)) == MAX_OUTPUTS else "FAIL",
        f"H1 plan line: >= {MIN_CODE_TASKS} code tasks, code + direct outputs == {MAX_OUTPUTS}",
        m.group(0)[:300] if m else "no 'harness R:' line")
    if m:
        add("PASS" if "renderer jinja (== HF apply_chat_template: True)" in m.group(4) and "tokens tokenizer.json" in m.group(4)
            else "WARN", "H1b chain prompts rendered as in EXP-1 (jinja == HF template, tokenizer.json)", m.group(4)[:200])
    m = re.search(r"SANDBOX_CHECK (OK|FAIL)[^\n]*", text)
    sb_ok = bool(m) and m.group(1) == "OK" and "numpy program True" in m.group(0) and "loop killed True" in m.group(0) \
        and "6 GB allocation refused True" in m.group(0)
    add("PASS" if sb_ok else "FAIL", "H2 SANDBOX_CHECK OK: numpy program, endless loop killed, 6 GB allocation refused "
        "(RLIMIT_AS) on Kaggle", m.group(0)[:400] if m else "no SANDBOX_CHECK line")
    if m:
        add("INFO", "H2b sandbox isolation on Kaggle (network / user)", re.sub(r".*?(network: )", r"\1", m.group(0))[:200])
    bad = [l for l in text.splitlines() if re.search(r"harness R off|harness R unavailable|harness phase error|harness phase "
                                                    r"FAILED|job failed|harness final merge failed|records not written", l)]
    add("PASS" if not bad else "FAIL", "H3 no harness fallback / phase error / failed job lines", " | ".join(bad)[:400])
    started = [c for c in chains if c.get("iterations", 0) >= 1]
    add("PASS" if len(chains) >= MIN_CODE_TASKS and len(started) == len(chains) else "FAIL",
        f"H4 >= {MIN_CODE_TASKS} chain records, every chain sent >= 1 iteration",
        f"{len(chains)} chains, {len(started)} started: " + ", ".join(f"{c['task']}({c.get('iterations')} it, "
                                                                      f"{c.get('stop_reason')})" for c in chains))
    iters = [i for c in chains for i in c.get("iters", []) if "skipped" not in i]
    progs = [i for i in iters if i.get("has_code")]
    evald = [i for i in progs if i.get("sandbox") and i.get("sandbox") != "sandbox_error"]
    rate = len(progs) / len(iters) if iters else 0.0
    add("PASS" if evald else "FAIL", "H5 >= 1 program evaluated in the Kaggle sandbox",
        f"{len(evald)} evaluated, sandbox kinds {dict(collections.Counter(i.get('sandbox') for i in progs))}")
    add("PASS" if rate >= 0.8 else "WARN", "H5b code-block rate >= 0.8 of sent iterations (EXP-1 pilot gate: 0.9)",
        f"{len(progs)}/{len(iters)} = {rate:.2f}")
    crashes = sum(c.get("sandbox_crashes", 0) for c in chains) + sum(1 for i in progs if i.get("sandbox") == "sandbox_error")
    add("PASS" if not crashes else "FAIL", "H6 0 sandbox failures (harness side)", f"{crashes}")
    forced = [i for i in iters if str(i.get("mode", "")).startswith("forced") or i.get("swept") == "swept-forced"]
    fc_ok = [i for i in forced if i.get("compiles")]
    if forced:
        add("PASS" if len(fc_ok) >= 0.8 * len(forced) else "WARN", "H7 forced commits give compilable code (>= 0.8)",
            f"{len(fc_ok)}/{len(forced)}")
    else:
        add("WARN", "H7 forced commits give compilable code", "no forced commit in this run")
    http = [(c["task"], i.get("iteration"), i.get("error", "")[:120]) for c in chains for i in c.get("iters", []) if i.get("error")]
    over = [h for h in http if "HTTP 400" in h[2]]
    add("PASS" if not over else "FAIL", "H8 no HTTP 400 on a chain request (the context clamp holds)", f"{over[:4]}")
    add("PASS" if not http else "WARN", "H8b no lost chain iteration", f"{len(http)}: {http[:4]}")
    later = [i for i in iters if i.get("iteration", 1) >= 2]
    add("PASS" if later else "WARN", "H9 >= 1 feedback iteration (iteration >= 2) sent",
        f"{len(later)} (feedback levels {sorted({i.get('feedback_level') for i in later})}, kept "
        f"{sorted({i.get('kept') for i in later})})" if later else "none: the feedback prompt never ran on Kaggle")
    tcap = [(c["task"], i.get("iteration"), i.get("cap_cfg"), i.get("cap_eff")) for c in chains for i in c.get("iters", [])
            if i.get("cap_eff") is not None and i.get("cap_cfg") and i["cap_eff"] < i["cap_cfg"]]
    skipped = [(c["task"], i.get("iteration"), i.get("skipped")) for c in chains for i in c.get("iters", []) if i.get("skipped")]
    add("INFO", "H10 time-aware caps (D6): iterations cut below their configured cap / not sent",
        f"cut {tcap[:6]}; not sent {skipped[:6]}")
    m = re.search(r"harness sweep: (\d+) chain iterations in flight", text)
    sw = [(c["task"], i.get("swept"), i.get("verified")) for c in chains for i in c.get("iters", []) if i.get("swept")]
    add("INFO", "H11 deadline sweep of chains (D6)", f"{m.group(1) if m else 'no sweep'} in flight; {sw[:6]}")
    m = re.search(r"harness final: ([^\n]*)", text)
    ctoks = sum(c.get("tokens", 0) for c in chains)
    dtoks = sum(r.get("stage1", 0) + r.get("stage2", 0) for r in direct)
    cons = fin is not None and fin["toks"] == dtoks + ctoks
    add("PASS" if m and cons else "FAIL", "H12 'harness final' line; final-line tokens == direct + chain tokens (7b uses it)",
        f"{(m.group(1)[:260] if m else 'no harness final line')}; final {fin['toks'] if fin else '?'} vs direct {dtoks} + "
        f"chains {ctoks}")
    ver = [c["task"] for c in chains if c.get("verified")]
    add("INFO", "H13 verified programs / code outputs merged", f"{len(ver)} verified {ver[:8]}; "
        + (re.search(r"code outputs merged \d+", text).group(0) if re.search(r"code outputs merged \d+", text) else ""))
    return out


def read_timing(d):
    """-> (lines, unreadable lines, files) of every qwen_records*_timing.jsonl in d (qwen_phase.write_timing)."""
    T, bad, files = [], 0, sorted(glob.glob(os.path.join(d, "qwen_records*_timing.jsonl")))
    for p in files:
        for l in open(p, encoding="utf-8", errors="ignore"):
            if not l.strip():
                continue
            try:
                e = json.loads(l)
            except Exception:
                e = None
            if isinstance(e, dict):
                T.append(e)
            else:
                bad += 1
    return T, bad, files


def timing_verdicts(d, R, B):
    """v7.3 logging lines. T1-T3 are INFO (FORGE_PLAN G-C applies the prefix-caching guard 'median commit TTFT
    <= 15 s' to T1 by hand); R1 FAILs on any route() exception of a --route-order r1 run."""
    out = []
    add = lambda s, n, x="": out.append((s, n, x))  # noqa: E731
    T, bad, _ = read_timing(d)
    com = [t for t in T if t.get("type") == "commit"]
    start = [t for t in T if t.get("type") == "start"]
    if not T:
        for n in ("T1 commit TTFT", "T2 cached prompt tokens", "T3 /proc/uptime at qwen_phase start"):
            add("INFO", n, f"timing file without a readable line ({bad} unreadable)" if bad else
                "no qwen_records*_timing.jsonl in the commit dir (a run before v7.3)")
    else:
        num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)  # noqa: E731
        tt = [c["ttft"] for c in com if num(c.get("ttft"))]
        by = collections.defaultdict(list)
        for c in com:
            if num(c.get("ttft")):
                by[str(c.get("via"))].append(c["ttft"])
        kinds = "; ".join(f"{k} {len(v)} (median {statistics.median(v):.2f} s, max {max(v):.2f} s)"
                          for k, v in sorted(by.items()))
        add("INFO", "T1 commit TTFT (request sent -> first streamed chunk)",
            f"{len(com)} commits, {len(tt)} with a TTFT" + (f": median {statistics.median(tt):.2f} s, max {max(tt):.2f} s"
                                                            f"; by kind: {kinds}" if tt else "")
            + (f"; {bad} unreadable lines" if bad else ""))
        ca = [c for c in com if num(c.get("cached_tokens"))]
        if ca:
            n_c = [c["cached_tokens"] for c in ca]
            fr = [c["cached_tokens"] / c["prompt_tokens"] for c in ca if num(c.get("prompt_tokens")) and c["prompt_tokens"] > 0]
            add("INFO", "T2 cached prompt tokens (usage.prompt_tokens_details.cached_tokens)",
                f"reported on {len(ca)}/{len(com)} commits, {sum(1 for x in n_c if x > 0)} with hits; median {statistics.median(n_c):.0f}, "
                f"max {max(n_c)} tokens" + (f"; median share of the commit prompt {statistics.median(fr):.3f}" if fr else ""))
        else:
            add("INFO", "T2 cached prompt tokens", f"not reported on any of {len(com)} commits (no prefix caching, or a server "
                "without --enable-prompt-tokens-details)")
        up = [s for s in start if num(s.get("uptime_s"))]
        if up:
            add("INFO", "T3 /proc/uptime at qwen_phase start", f"{up[0]['uptime_s']:.0f} s = {up[0]['uptime_s'] / 3600:.2f} h "
                f"since boot ({len(start)} start line(s))")
        else:
            add("INFO", "T3 /proc/uptime at qwen_phase start", f"not recorded ({len(start)} start line(s) without uptime_s: "
                "/proc/uptime unreadable)" if start else "no start line")
    m = re.search(r"route order (\w+): (\d+) routed outputs, (\d+) route\(\) exceptions[^\n]*", R["text"])
    rl = re.search(r"routing: \d+ of \d+ outputs to Qwen[^\n]*", R["text"])
    bl = re.search(r"routing: \d+ of \d+ outputs to Qwen[^\n]*", B["text"])
    det = f"this run '{rl.group(0).strip() if rl else 'no routing line'}'; baseline '{bl.group(0).strip() if bl else '?'}'"
    if m:
        add("PASS" if int(m.group(3)) == 0 else "FAIL", "R1 --route-order: 0 route() exceptions (G-C; compare the routed "
            "counts)", m.group(0).strip()[:300] + "; " + det)
    else:
        add("INFO", "R1 --route-order", "no 'route order' line (order v7); " + det)
    return out


def detect_mode(R):
    """--mode auto -> (mode, why). With --harness R or A and a routed output, harness_setup always logs one 'harness R'
    / 'harness A' line (the plan, 'no routed task is code-routed' or 'unavailable'), and chain records exist only then;
    none of these -> off (a v7.x build). 'Writing arc_code_harness.py' does not match (no word boundary)."""
    m = re.search(r"\bharness ([RA])\b", R["text"])
    if m:
        return m.group(1), f"auto: 'harness {m.group(1)}' line in the log"
    if any(r.get("type") == "chain" for r in R["all_recs"]):
        return "R", "auto: chain records in qwen_records.jsonl"
    if "SANDBOX_CHECK" in R["text"]:
        return "R", "auto: SANDBOX_CHECK line"
    return "off", "auto: no harness line, no chain record"


def valid_grid(g):
    """qwen_phase.valid_grid (1-30 x 1-30, rectangular, ints 0-9), bools refused."""
    return (isinstance(g, list) and 0 < len(g) <= 30 and all(isinstance(r, list) and 0 < len(r) <= 30 for r in g)
            and len({len(r) for r in g}) == 1
            and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 9 for r in g for c in r))


def off_verdicts(R, B, d, expect_order=None, is_tb=False):
    """--mode off: FORGE_PLAN section 3 G-C for a harness-off commit (v7.x), next to version 7's criteria. -> (the 1a
    line that replaces ro.verdicts' 1a, the G-C lines). 1a: version 7's commit read 3.0; the v4-v6 commits read 2.5,
    which is a WARN (inside the v4-v7 range, but not version 7's), anything else a FAIL. tb (an --inline-commit run):
    G6 ignores reasoning_config, TB7 checks it."""
    out = []
    add = lambda s, n, x="": out.append((s, n, x))  # noqa: E731
    text, recs, fin = R["text"], R["recs"], R["final"]
    nv = R["nvarc_debug"]
    # a score above version 7's 3.0 is a luckier NVARC draw (the v6 and v7 commits ran identical NVARC cells and read
    # 2.5 and 3.0), so it passes too; only <= 2.0 fails
    a1 = ("PASS" if nv is not None and nv >= GC_NVARC else "WARN" if nv == OLD_NVARC else "FAIL",
          f"1a NVARC pass-A-only score >= {GC_NVARC}/4 as version 7's commit (G-C; v4-v6 read {OLD_NVARC})",
          "no 'Pass-A-only score' line" if nv is None else f"{nv} (baseline {B['nvarc_debug']})")
    # 3b (SATURDAY_BUILDS.md 3.4, pre-registered 10-28): every record Qwen had to answer parsed. Not counted: an A1 abort
    # that keeps NVARC's candidate (no commit by design) and a known defect-1 record (3c, TB runs). At least 1 parsed.
    n_p = sum(1 for r in recs if r.get("parsed"))
    isd1 = lambda r: is_tb and defect1(r)  # noqa: E731  (a TB run only: TB0-TB7 and 3c then report it)
    d1 = [r for r in recs if isd1(r)]
    ca = [r for r in recs if cand_abort(r) and not isd1(r)]
    bad = [r.get("key") for r in recs if not r.get("parsed") and not isd1(r) and not cand_abort(r)]
    add("PASS" if len(recs) == MAX_OUTPUTS and not bad and n_p else "FAIL", f"3b {MAX_OUTPUTS}/{MAX_OUTPUTS} parsed (G-C; "
        "not counted: an A1 abort that keeps NVARC's candidate, a known defect-1 record (3c))",
        f"{n_p} of {len(recs)} records parsed: not {bad[:8]}" + (
            f"; not counted: {len(ca)} A1 aborts of NVARC-candidate outputs (votes > 0, no commit: NVARC's attempts kept) "
            f"{[r.get('key') for r in ca][:6]}" if ca else "") + (f"; {len(d1)} defect-1 records (3c)" if d1 else ""))
    if is_tb:
        add("WARN" if d1 else "PASS", "3c known qwen_phase defect 1: no A1 abort inside the forced phrase (stage1 in "
            "[cap - 1, cap + 18]; commit-only, the rerun has no --abort-at; not a TB failure, not counted in 3b)",
            "; ".join(f"{r.get('key')} (cap {r.get('cap')}, stage1 {r.get('stage1')}, votes {r.get('votes')}, parsed "
                      f"{r.get('parsed')})" for r in d1)[:400] if d1 else "none")
    # G1 the run completed: qwen_phase's final merge and 'done', then the notebook's commit eval (cell 11's last line)
    bad = [l.strip() for l in text.splitlines() if FATAL.search(l)]
    done = re.search(r"\[qwen \+[\d.]+m\] done", text)
    tb = sum(1 for l in text.splitlines() if "Traceback" in l)
    ok = fin is not None and done is not None and R["eval"] is not None and not bad
    add("PASS" if ok and not tb else "WARN" if ok else "FAIL", "G1 run completes: final merge, qwen 'done', commit eval, "
        "no skip / FAILED / server-down line (a Traceback alone WARNs)",
        f"final merge {fin is not None}, done {done is not None}, commit eval {R['eval'] is not None}; {tb} Traceback "
        f"lines; {' | '.join(bad)[:300]}")
    # G2 submission.json: the commit dir's copy (the notebook's /kaggle/working output), shape of version 7's
    rl = ROUTING.search(text)
    try:
        sub = json.load(open(os.path.join(d, "submission.json"), encoding="utf-8"))
        err = None if isinstance(sub, dict) else f"top level {type(sub).__name__}, not a dict"
    except Exception as e:
        sub, err = None, f"not readable: {e!r}"[:200]
    if err:
        add("FAIL", "G2 submission.json valid", err)
    else:
        try:
            ref = json.load(open(os.path.join(B["dir"], "submission.json"), encoding="utf-8"))
        except Exception:
            ref = None
        badt = [t for t, o in sub.items() if not isinstance(o, list) or not o or not all(
            isinstance(x, dict) and valid_grid(x.get("attempt_1")) and valid_grid(x.get("attempt_2")) for x in o)]
        n = sum(len(o) for o in sub.values() if isinstance(o, list))
        total = int(rl.group(2)) if rl else None
        same = ref is None or {t: len(o) for t, o in ref.items()} == {t: len(o) if isinstance(o, list) else -1
                                                                      for t, o in sub.items()}
        add("PASS" if not badt and same and (total is None or n == total) else "FAIL", "G2 submission.json valid: every "
            "output has attempt_1 and attempt_2 grids; task ids and outputs per task as version 7's",
            f"{len(sub)} tasks, {n} outputs (routing line: {total}); {len(badt)} tasks with an invalid entry {badt[:4]}; "
            f"shape {'==' if same else '!='} baseline's" + ("" if ref is not None else " (no baseline submission.json)"))
    # G3 routed count as version 7's commit (same NVARC dumps -> same routed set; the order never changes it)
    bl = ROUTING.search(B["text"])
    r1 = re.search(r"route order (\w+): (\d+) routed outputs", text)
    if not rl or not bl:
        add("FAIL", "G3 routed count == version 7 commit's", f"routing line: this run {bool(rl)}, baseline {bool(bl)}")
    else:
        x, y = tuple(map(int, rl.groups())), tuple(map(int, bl.groups()))
        add("PASS" if x == y else "WARN" if x[:2] == y[:2] else "FAIL", "G3 routed count == version 7 commit's (X of Y "
            "outputs; a different no-candidate count Z or dump count W alone WARNs: NVARC changed, not the routing)",
            f"this run X, Y, Z, W = {x}, version 7 {y}" + (f"; '{r1.group(0)}' (before --max-outputs)" if r1 else ""))
    # G4 garbage: an empty stage-2 in the records, '!' x 32 in the timing file (qwen_records.jsonl has no text)
    empty = [r.get("key") for r in recs if ("stage2" in r and not r["stage2"])
             or (r.get("mode") in ("forced", "continued", "swept") and "stage2" not in r)]
    T, _, files = read_timing(d)
    bang = [t.get("key") for t in T if t.get("type") == "garbage"]
    have = any(t.get("type") == "start" for t in T)  # write_timing writes it first: without it the file is not whole
    det = f"{len(empty)} empty stage-2 {empty[:6]}; " + (
        f"{len(bang)} traces with '!' x 32 {bang[:6]}" if have else "'!' x 32 not checkable: " +
        ("timing file without its start line" if files else "no timing file (a run before v7.3)"))
    add("FAIL" if empty or bang else "PASS" if have else "WARN", "G4 garbage 0 ('!' x 32 or an empty stage-2)", det)
    sw = [l.strip() for l in text.splitlines() if "sweep timed out" in l]
    add("PASS" if not sw else "FAIL", "G5 no 'sweep timed out'", " | ".join(sw)[:300])
    # G6 branch T: no prefix caching, no new server flag -> vLLM's non-default args as version 7's commit
    ra, ba = R["F"].get("args", {}), B["F"].get("args", {})
    skip = {"reasoning_config"} if is_tb else set()
    diff = {k: (ra.get(k), ba.get(k)) for k in sorted(set(ra) | set(ba)) if ra.get(k) != ba.get(k) and k not in skip}
    add("PASS" if ra and not diff else "WARN", "G6 vLLM non-default args == version 7 commit's (no prefix caching, "
        "no new server flag" + ("; reasoning_config: TB7" if is_tb else "") + ")",
        f"differences (this run, version 7): {diff}"[:400] if ra else "no 'non-default args' line")
    if expect_order:
        got = r1.group(1) if r1 else "v7"
        add("PASS" if got == expect_order else "FAIL", f"G7 route order {expect_order} (the build's ROUTE_ORDER reached "
            "qwen_phase)", f"this run: {got} ({'route order line' if r1 else 'no route order line'})")
    return a1, out


def plain_restart_2a(d, log, R):
    """2a for a TB run whose TB server did not come up (TB3 FAILs, the run is version 7's): the plain server's own start,
    'GPU memory used before the plain restart' -> 'server up', what the noTB build of the TB_ONLY branch runs; the time
    from the first start (2a as version 7 reads it) includes the dead TB server's attempt"""
    nb, _ = ro.read_notebook_log(d, log)
    t_gm = next((t for t, x in nb if "GPU memory used before the plain restart" in x), None)
    t_up = next((t for t, x in nb if "server up" in x and t_gm is not None and t >= t_gm), None)
    first = R.get("server_up_s")
    if t_gm is None or t_up is None:
        return ("FAIL", "2a server up within 10 min", f"TB server fallback at start without a 'GPU memory used before the "
                f"plain restart' -> 'server up' pair; from the first start {first if first is None else round(first)} s")
    su = t_up - t_gm
    return ("PASS" if su <= 600 else "FAIL", "2a server up within 10 min (the TB server did not come up: the plain "
            "restart's own start, TB3)", f"{su:.0f} s ({first if first is None else round(first)} s from the first start)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("commit_dir")
    ap.add_argument("--baseline", default=os.path.join(W23, "v4b_v7_commit"))
    ap.add_argument("--log", default=None)
    ap.add_argument("--mode", "--harness", dest="mode", choices=["off", "R", "A"], default=None, help="the commit's "
                    "qwen_phase --harness (default: auto-detected from the log, detect_mode); off: a v7.x commit, "
                    "version 7's criteria + G-C; R / A: the harness R checks")
    ap.add_argument("--expect-route-order", choices=["v7", "r1"], default=None, help="off mode: G7 FAILs unless the run "
                    "used this route order")
    ap.add_argument("--inline-commit", action="store_true", help="v7.3 TB: the TB lines are mandatory (TB0 FAILs when "
                    "the log has no 'inline commit:' line); without it they appear only for an --inline-commit run")
    a = ap.parse_args(argv)
    R, B = ro.analyse(a.commit_dir, a.log), ro.analyse(a.baseline)
    srv_log = os.path.join(a.commit_dir, "vllm_server.log")
    if not R["F"].get("args") and os.path.exists(srv_log):  # a TB server: ReasoningConfig(...) defeats literal_eval
        R["F"]["args"] = server_args(srv_log)
        if R["F"]["args"]:
            R["nseq"] = int(R["F"]["args"].get("max_num_seqs", 24))
            R["probe"], R["adm"], R["plat"], R["wave"], R["i0"] = ro.segment(R["W"], R["nseq"])
    tb = tb_used(R["text"]) or a.inline_commit
    R["all_recs"] = R["recs"]
    R["recs"] = [r for r in R["recs"] if r.get("type") != "chain"]  # v7 criteria on the direct records
    mode, why = (a.mode, "--mode") if a.mode else detect_mode(R)
    if mode == "off":
        hz = [l.strip() for l in R["text"].splitlines() if re.search(r"\bharness (R|A|sweep|final|phase)\b|SANDBOX_CHECK", l)]
        n_ch = len(R["all_recs"]) - len(R["recs"])
        a1, gc = off_verdicts(R, B, a.commit_dir, a.expect_route_order, tb)
        V = [a1 if v[1].startswith("1a ") else v for v in ro.verdicts(R, B, 0)] + gc + [
            ("PASS" if not hz and not n_ch else "FAIL", "H0 harness off: no chain record, no harness / SANDBOX_CHECK line",
             f"{n_ch} chain records; {' | '.join(hz)[:300]}")]
    else:
        V = [v for v in ro.verdicts(R, B, 0) if not v[1].startswith("3 ")] + harness_verdicts(R)
    if tb and TB_FALLBACK0 in R["text"]:
        V = [plain_restart_2a(a.commit_dir, a.log, R) if v[1].startswith("2a ") else v for v in V]
    V += timing_verdicts(a.commit_dir, R, B)
    if tb:  # v7.3 TB, last: absent for a run without --inline-commit, so version 7's readout is unchanged
        V += tb_verdicts(R["text"], R["recs"], R["F"].get("args", {}), expect=a.inline_commit)
    print(f"v8 commit dir {a.commit_dir} (log {R['nb']}), baseline {a.baseline}; mode {mode} ({why}); "
          f"{len(R['W'])} stats windows, {len(R['recs'])} direct + {len(R['all_recs']) - len(R['recs'])} chain records")
    for s, n, d in V:
        print(f"{s:4}  {n}" + (f" :: {d}" if d else ""))
    nf = sum(1 for s, _, _ in V if s == "FAIL")
    print(f"=> {'PASS' if not nf else 'FAIL'}: {nf} failed, {sum(1 for s, _, _ in V if s == 'WARN')} warnings")
    return V


if __name__ == "__main__":
    V = main()
    sys.exit(1 if any(s == "FAIL" for s, _, _ in V) else 0)
