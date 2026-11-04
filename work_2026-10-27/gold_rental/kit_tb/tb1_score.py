#!/usr/bin/env python3
"""G-TB1 readout (FORGE_PLAN section 3, pre-registered), from tb1_bench.py's --out-dir.
  python tb1_score.py /workspace/bench_tb1          python tb1_score.py --selftest
PASS needs all of:
  1. B and D: the phrase is exact at the budget in >= 47 of 48 forced outputs (forced = the first '</think>' is at or
     after the budget position; an output that never closes thinking counts as forced and not exact), i.e. at most
     one forced output per arm is not exact, and all 48 outputs completed;
  2. '</think>' missing in 0 outputs of the TB arms (B, C, D);
  3. 0 engine errors: no client error, no server ERROR / Traceback line, server alive at the end, no arm timeout,
     every arm's server came up (C may be skipped for time; then it is reported, not counted);
  4. B pure-decode tok/s >= 0.97 x A: trimmed median of the 10 s server-log rows with prompt throughput 0, waiting
     0 and running >= 20, rows from the first minute of generation dropped, and the SPIKE_PRE (6) rows before any
     row with prompt throughput > SPIKE_TOK_S (3,000) dropped too: the logger books a prefill when it completes, so
     the rows just before a spike show 0 prompt tok/s but carry the hidden prefill's depressed decode. Arm A has a
     re-prefill burst after every forced stage 1, so without the cut A's rate is biased down and the gate toward TB
     (the output-token tracking cost). The rows are those of the decode-only probe (tb1_bench.run_probe: the same 24
     prompts x --probe-tokens with ignore_eos in A and B, B tracked but never forced) when both A and B logged a
     probe window; otherwise the whole log. The workload alone leaves A with 0-1 such rows at the rental's rates (its
     re-prefills book prompt tokens in nearly every row), which would make the criterion unmeasurable;
  5. B parse rate >= A's minus 2: B's parsed outputs >= A's parsed outputs - 2 (same 48 prompts each);
  and D must actually have preempted (vllm:num_preemptions_total delta > 0), else D tested nothing.
Informational: C's exactness and parse rate (forced commit without the transition sentence), phrase 4-grams outside
the budget positions, correct grids, MTP acceptance, preemptions, wall time, holder restore.
"""
import json, os, re, statistics, sys, tempfile

ROW = re.compile(r"(\d\d:\d\d:\d\d) \[loggers\.py:\d+\] Engine 000: Avg prompt throughput: ([0-9.]+) tokens/s, "
                 r"Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs")
SPEC = re.compile(r"SpecDecoding metrics: Mean acceptance length: ([0-9.]+)")
SPIKE_TOK_S, SPIKE_PRE = 3000.0, 6  # completeness critic: rows hiding a prefill that is booked in the next spike row


def tsec(t):
    h, m, s = map(int, t.split(":"))
    return 3600 * h + 60 * m + s


def log_rows(path, skip_s=60, window=None):
    """-> (rows (prompt tok/s, gen tok/s, running, waiting) kept for the pure-decode rate, MTP acceptance lengths,
    rows dropped by the spike cut). A row is kept when it is >= skip_s after the first row with generation and is
    not one of the SPIKE_PRE rows before a row with prompt throughput > SPIKE_TOK_S. window = ("HH:MM:SS",
    "HH:MM:SS"): only the rows logged inside it (the probe) are read, the first-minute skip counted from its first
    generation row."""
    rows, spec, t0 = [], [], None
    if not os.path.exists(path):
        return rows, spec, 0
    if window:
        lo, hi = tsec(window[0]), tsec(window[1])
        hi += 86400 if hi < lo else 0  # midnight inside the window
    allr = []
    for line in open(path, errors="replace"):
        m = ROW.search(line)
        if m:
            t = tsec(m.group(1))
            if window:
                t += 86400 if t < lo and hi >= 86400 else 0
                if not lo <= t <= hi:
                    continue
            allr.append((t, float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5))))
            continue
        m = SPEC.search(line)
        if m:
            spec.append(float(m.group(1)))
    cut = set()
    for j, r in enumerate(allr):
        if r[1] > SPIKE_TOK_S:
            cut.update(range(max(0, j - SPIKE_PRE), j))
    n_cut = 0
    for i, (t, pt, gt, run, wait) in enumerate(allr):
        if t0 is None and gt > 0:
            t0 = t
        if t0 is None or t - t0 < skip_s:
            continue
        if i in cut:
            n_cut += 1
            continue
        rows.append((pt, gt, run, wait))
    return rows, spec, n_cut


def pure_decode_rate(rows, min_running=20):
    pd = [r[1] for r in rows if r[0] == 0.0 and r[3] == 0 and r[2] >= min_running and r[1] > 0]
    if len(pd) < 6:
        return None, len(pd)
    m = statistics.median(pd)
    return statistics.median([x for x in pd if x >= 0.5 * m]), len(pd)


def load(d):
    recs, arms = {}, {}
    rp = os.path.join(d, "tb1_records.jsonl")  # absent when no arm produced an output (HOLDER_NOT_V0271, all down)
    for line in open(rp) if os.path.exists(rp) else []:
        if line.strip():
            r = json.loads(line)
            recs.setdefault(r["arm"], []).append(r)
    for line in open(os.path.join(d, "tb1_arms.jsonl")):
        if line.strip():
            r = json.loads(line)
            arms[r["arm"]] = r
    return recs, arms


def main(d):
    recs, arms = load(d)
    fails, notes = [], []
    print(f"== G-TB1 readout: {d}")
    stats = {}
    for arm in ("A", "B", "D", "C"):
        s, R = arms.get(arm), recs.get(arm, [])
        if s is None or s.get("skipped"):
            print(f"  {arm}: {'SKIPPED ' + json.dumps(s) if s else 'not run'}")
            if arm != "C":
                fails.append(f"arm {arm} not run")
            continue
        ok = [r for r in R if "error" not in r]
        forced = [r for r in ok if r.get("mode") in ("forced", "no_end")] if arm != "A" else \
            [r for r in ok if r.get("mode") == "forced"]
        st = {"n": len(ok), "errors": len(R) - len(ok), "forced": len(forced),
              "exact": sum(1 for r in forced if r.get("exact")), "no_end": sum(1 for r in ok if r.get("mode") == "no_end"),
              "parsed": sum(1 for r in ok if r.get("parsed")), "correct": sum(1 for r in ok if r.get("correct")),
              "stray4": sum(1 for r in ok if r.get("stray4")), "garbage": sum(1 for r in ok if r.get("garbage")),
              "natural": sum(1 for r in ok if r.get("mode") == "natural"),
              "forced_parsed": sum(1 for r in forced if r.get("parsed"))}
        rows, spec, st["spike_cut"] = log_rows(os.path.join(d, f"server_{arm}.log"))
        st["pure"], st["pure_rows"] = pure_decode_rate(rows)
        st["probe"], st["probe_rows"] = None, 0
        if s.get("probe_t0") and s.get("probe_t1"):
            prow, _, _ = log_rows(os.path.join(d, f"server_{arm}.log"), window=(s["probe_t0"], s["probe_t1"]))
            st["probe"], st["probe_rows"] = pure_decode_rate(prow)
        st["acc"] = statistics.mean(spec[len(spec) // 5:]) if spec else None
        stats[arm] = st
        eng = (s.get("engine_error_lines") or 0) + (0 if s.get("alive", False) else 1) + (1 if s.get("timeout") else 0) \
            + (1 if s.get("server_failed") else 0) + (s.get("probe_errors") or 0) + (1 if s.get("probe_timeout") else 0)
        st["engine"] = eng + st["errors"]
        print(f"  {arm}: outputs {st['n']}/48  natural {st['natural']}  forced {st['forced']}"
              + (f"  exact at budget {st['exact']}/{st['forced']}" if arm != "A" else "")
              + f"  '</think>' missing {st['no_end']}  parsed {st['parsed']} (forced {st['forced_parsed']}/{st['forced']})"
              f"  correct {st['correct']}  stray phrase 4-grams {st['stray4']}  garbage {st['garbage']}")
        print(f"     engine errors {st['engine']} (client {st['errors']}, log lines {s.get('engine_error_lines')}, alive "
              f"{s.get('alive')}, timeout {s.get('timeout')})  wall {s.get('wall_s')} s  gen {s.get('gen_tok_s')} tok/s  "
              f"preemptions {s.get('preemptions')}  KV {s.get('kv_tokens_line')} ({s.get('conc')}x)  blocks "
              f"{s.get('n_blocks') or '-'}  pure-decode {st['pure'] and round(st['pure'], 1)} tok/s "
              f"({st['pure_rows']} rows; {st['spike_cut']} rows cut before prefill spikes)  MTP acc len "
              f"{st['acc'] and round(st['acc'], 2)}"
              + (f"  probe {s['probe_t0']}-{s['probe_t1']}: pure-decode {st['probe'] and round(st['probe'], 1)} tok/s "
                 f"({st['probe_rows']} rows), {s.get('probe_outputs')} outputs, errors {s.get('probe_errors')}"
                 if s.get("probe_t0") else ""))
    p = arms.get("_patch", {})
    print(f"  holder: stock at start {p.get('stock_at_start')}, installed {p.get('installed')}, restored "
          f"{p.get('restored')}")
    if p and not p.get("restored"):
        notes.append("the venv holder was NOT restored to v0.27.1: restore it before any other run")
    # 1
    for arm in ("B", "D"):
        st = stats.get(arm)
        if st and (st["n"] < 48 or st["forced"] - st["exact"] > 1):
            fails.append(f"1: {arm} phrase exact {st['exact']}/{st['forced']} forced, outputs {st['n']}/48")
    # 2
    for arm in ("B", "C", "D"):
        if arm in stats and stats[arm]["no_end"]:
            fails.append(f"2: {arm} '</think>' missing in {stats[arm]['no_end']}")
    # 3
    for arm, st in stats.items():
        if st["engine"]:
            fails.append(f"3: {arm} engine errors {st['engine']}")
    # 4
    a, b = stats.get("A"), stats.get("B")
    if a and b:
        k = "probe" if arms["A"].get("probe_t0") and arms["B"].get("probe_t0") else "pure"
        src = "probe window" if k == "probe" else "whole log"
        if a[k] is None or b[k] is None:
            fails.append(f"4: pure-decode rate not measurable ({src}: rows A {a[k + '_rows']}, B {b[k + '_rows']})")
        else:
            ratio = b[k] / a[k]
            print(f"  B / A pure-decode tok/s = {ratio:.3f} ({src}; gate >= 0.97)")
            if ratio < 0.97:
                fails.append(f"4: B/A pure-decode {ratio:.3f} < 0.97 ({src})")
        # 5
        print(f"  parsed: A {a['parsed']}  B {b['parsed']} (gate B >= A - 2)")
        if b["parsed"] < a["parsed"] - 2:
            fails.append(f"5: B parsed {b['parsed']} < A {a['parsed']} - 2")
    d_s = arms.get("D") or {}
    if "D" in stats and not (d_s.get("preemptions") or 0) > 0:
        fails.append("D did not preempt (num_preemptions_total delta 0): lower --d-blocks and rerun D")
    if "C" in stats:
        c = stats["C"]
        print(f"  C ('</think>' only): exact {c['exact']}/{c['forced']}, forced parsed {c['forced_parsed']}/{c['forced']}"
              f" vs B {stats['B']['forced_parsed'] if 'B' in stats else '-'}/{stats['B']['forced'] if 'B' in stats else '-'}"
              " (informational)")
    for arm, st in stats.items():
        if st["stray4"]:
            notes.append(f"{arm}: {st['stray4']} outputs with phrase 4-grams outside the budget positions")
    for n in notes:
        print("  NOTE:", n)
    for f in fails:
        print("  FAIL", f)
    print("VERDICT:", "G-TB1 PASS" if not fails else "G-TB1 FAIL")
    return not fails


def selftest():
    """synthetic out-dirs: one that must pass, then single-criterion breaks that must each fail"""
    def rec(arm, i, **kw):
        r = {"arm": arm, "key": f"t{i:02d}_0", "mode": "forced", "parsed": i % 4 != 0, "correct": False, "stray4": 0,
             "garbage": False}
        if arm != "A":
            r.update(exact=True, n_ids=6000, tp=1, p0=4095)
        r.update(kw)
        return r

    def write(d, recs, arms, rates):
        with open(os.path.join(d, "tb1_records.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(d, "tb1_arms.jsonl"), "w") as f:
            for a in arms:
                f.write(json.dumps(a) + "\n")
        spikes = rates.pop("_spikes", ())
        probe = rates.pop("_probe", {})  # arm -> rate of a 40-row decode-only probe logged before the workload rows
        busy = rates.pop("_busy", ())  # arms whose workload rows all book prompt tokens (no pure-decode row)
        for arm, rate in rates.items():
            with open(os.path.join(d, f"server_{arm}.log"), "w") as f:
                def row(k, pt, gen):
                    f.write(f"(APIServer pid=1) INFO 10-27 12:{k // 6:02d}:{(k % 6) * 10:02d} [loggers.py:310] Engine 000: "
                            f"Avg prompt throughput: {pt} tokens/s, Avg generation throughput: {gen} tokens/s, "
                            f"Running: 24 reqs, Waiting: 0 reqs, GPU KV cache usage: 50.0%, Prefix cache hit rate: 0.0%\n")
                k0 = 40 if arm in probe else 0
                for k in range(k0):
                    row(k, 0.0, probe[arm] + (k % 3))
                for k in range(80):
                    pt, gen = (900.0 if k % 7 == 0 or arm in busy else 0.0), rate + (k % 3)
                    if arm in spikes:  # every 10th row books a re-prefill; the 6 rows before it decode at 0.9x
                        pt = 5000.0 if k % 10 == 9 else 0.0
                        gen = (0.9 * rate if 3 <= k % 10 <= 8 else rate) + (k % 3)
                    row(k0 + k, pt, gen)

    def base():
        recs = [rec(arm, i) for arm in "ABDC" for i in range(48)]
        arms = [{"arm": arm, "alive": True, "engine_error_lines": 0, "timeout": False, "preemptions": 9 if arm == "D" else 0,
                 "wall_s": 400, "gen_tok_s": 900} for arm in "ABDC"] + [{"arm": "_patch", "stock_at_start": True,
                                                                         "installed": True, "restored": True}]
        return recs, arms, {"A": 1000.0, "B": 985.0, "D": 900.0, "C": 985.0}

    # records: A = r[0:48], B = r[48:96], D = r[96:144], C = r[144:192]; arms: a[0] A, a[1] B, a[2] D, a[3] C
    def not_exact(*idx):
        return lambda r, a, t: [r[i].update(exact=False) for i in idx]

    def skip_c(r, a, t):
        a[3] = {"arm": "C", "skipped": True}
        r[:] = [x for x in r if x["arm"] != "C"]

    def probe(rate_a, rate_b, busy=()):  # A and B log a probe window (rows 0-39 = 12:00:00-12:06:30) first
        def mut(r, a, t):
            for i in (0, 1):
                a[i].update(probe_t0="12:00:00", probe_t1="12:06:30", probe_outputs=24, probe_errors=0)
            t.update(_probe={"A": rate_a, "B": rate_b}, _busy=busy)
        return mut

    cases = [("clean run", lambda r, a, t: None, True),
             ("B: 2 forced not exact", not_exact(48 + 3, 48 + 9), False),
             ("B: 1 forced not exact (allowed)", not_exact(48 + 3), True),
             ("D: '</think>' missing once", lambda r, a, t: r[96 + 5].update(mode="no_end", exact=False), False),
             ("C: client error", lambda r, a, t: r[144 + 1].update(error="x"), False),
             ("B: engine ERROR line", lambda r, a, t: a[1].update(engine_error_lines=1), False),
             ("B pure decode 0.96 x A", lambda r, a, t: t.update(B=960.0), False),
             ("A hidden prefills, B 0.96 x A", lambda r, a, t: t.update(B=960.0, _spikes=("A",)), False),
             ("A hidden prefills, B 0.98 x A", lambda r, a, t: t.update(B=980.0, _spikes=("A",)), True),
             ("B parsed A - 3", lambda r, a, t: [r[48 + i].update(parsed=False) for i in (1, 2, 3)], False),
             ("D no preemption", lambda r, a, t: a[2].update(preemptions=0), False),
             ("C skipped (allowed)", skip_c, True),
             ("no probe, A workload unmeasurable", lambda r, a, t: t.update(_busy=("A",)), False),
             ("probe, A workload unmeasurable", probe(1000.0, 985.0, busy=("A",)), True),
             ("probe B 0.96 x A (workload 0.985)", probe(1000.0, 960.0), False),
             ("probe: B request error", lambda r, a, t: (probe(1000.0, 985.0)(r, a, t), a[1].update(probe_errors=1)),
              False)]
    out = []
    for name, mut, want in cases:
        r, a, t = base()
        mut(r, a, t)
        with tempfile.TemporaryDirectory() as d:
            write(d, r, a, t)
            sys.stdout, saved = open(os.devnull, "w"), sys.stdout
            try:
                got = main(d)
            finally:
                sys.stdout.close()
                sys.stdout = saved
        out.append(got == want)
        print(f"  selftest {name:32s}: verdict {'PASS' if got else 'FAIL'} (expected {'PASS' if want else 'FAIL'}) "
              f"{'ok' if got == want else 'WRONG'}")
    print("SELFTEST", "OK" if all(out) else "BROKEN")
    return all(out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(0 if selftest() else 1)
    elif len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print(__doc__)
