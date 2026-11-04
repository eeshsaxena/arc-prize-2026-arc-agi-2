#!/usr/bin/env python3
"""G-TB2 readout (FORGE_PLAN section 3, pre-registered; EXP-TB = build_kernel.py), from the kernel's exptb/ dir:
  python tb2_readout.py <dir with bench_tb.jsonl + bench_tb_records.jsonl [+ patch_state.json]>
  python tb2_readout.py --selftest
PASS needs all of:
  1. TB outputs/h >= 1.15 x OFF AND >= 1.15 x OFF_2 (bench_tb.jsonl window counts);
  2. phrase exact at the budget in >= 99% of TB's forced records (forced = the first '</think>' at or after the
     budget position, on token ids; a record that never closes thinking counts as forced and not exact);
  3. no phrase 4-gram outside the budget positions in any TB record (cross-row contamination);
  4. 0 errors (every arm) and 0 garbage ('!' x 32, or a forced commit with an empty answer) in TB;
  5. forced-commit parse rate within 2 of OFF, read as 2 forced records at TB's count (the G-TB1 wording "A's minus
     2" counts outputs): TB's unparsed forced records <= (1 - OFF rate) x n_TB + 2, OFF rate pooled over OFF and
     OFF_2. One-sided: a better TB parse rate passes. The percentage-point difference is printed beside it.
Also required for a valid readout: all three arms present, >= 20 forced TB records. A TB_THINK arm (WITH_C=1) is
reported, never gated. The completed records include the warm-up (exactness and parse rates use them all); outputs/h
uses the window only.
"""
import json, os, sys, tempfile


def load(d):
    S, R = {}, {}
    for line in open(os.path.join(d, "bench_tb.jsonl")):
        if line.strip():
            r = json.loads(line)
            S[r["tag"]] = r
    rp = os.path.join(d, "bench_tb_records.jsonl")
    if os.path.exists(rp):
        for line in open(rp):
            if line.strip():
                r = json.loads(line)
                R.setdefault(r["tag"], []).append(r)
    ps = os.path.join(d, "patch_state.json")
    return S, R, (json.load(open(ps)) if os.path.exists(ps) else {})


def arm_stats(R):
    ok = [r for r in R if "error" not in r]
    forced = [r for r in ok if r.get("mode") in ("forced", "no_end")]
    return {"records": len(R), "errors": len(R) - len(ok), "forced": len(forced),
            "exact": sum(1 for r in forced if r.get("exact")),
            "forced_parsed": sum(1 for r in forced if r.get("parsed")),
            "natural": sum(1 for r in ok if r.get("mode") == "natural"),
            "continued": sum(1 for r in ok if r.get("mode") == "continued"),
            "no_end": sum(1 for r in ok if r.get("mode") == "no_end"),
            "stray4": sum(1 for r in ok if r.get("stray4")), "garbage": sum(1 for r in ok if r.get("garbage"))}


def main(d):
    S, R, ps = load(d)
    fails, notes = [], []
    print(f"== G-TB2 readout: {d}")
    st = {t: arm_stats(R.get(t, [])) for t in S}
    for t, s in S.items():
        a = st[t]
        print(f"  {t:8s} gen {s['gen_tok_s']:7.1f} tok/s  out/h {s['outputs_per_h']:6.1f}  preempt {s['preemptions']:.0f}  "
              f"errors {s['errors']}  garbage {s['garbage']}  | records {a['records']}  natural {a['natural']}  "
              f"continued {a['continued']}  forced {a['forced']}" + (f"  exact {a['exact']}" if s["mode"] == "tb" else "")
              + f"  forced parsed {a['forced_parsed']}  no '</think>' {a['no_end']}  stray 4-grams {a['stray4']}")
    if ps:
        print(f"  holder: start v0.27.1 {ps.get('start_sha') == ps.get('upstream_sha')}, installed {ps.get('installed')}, "
              f"restored {ps.get('restored')}")
    for t in ("OFF", "TB", "OFF_2"):
        if t not in S:
            fails.append(f"arm {t} missing (server down, out of time, or patch not installed)")
    if fails:
        for f in fails:
            print("  FAIL", f)
        print("VERDICT: G-TB2 FAIL (incomplete)")
        return False
    tb, o1, o2 = S["TB"], S["OFF"], S["OFF_2"]
    # 1
    g1, g2 = tb["outputs_per_h"] / max(1e-9, o1["outputs_per_h"]) - 1, tb["outputs_per_h"] / max(1e-9, o2["outputs_per_h"]) - 1
    print(f"  1 outputs/h TB vs OFF {g1:+.1%}, vs OFF_2 {g2:+.1%} (gate >= +15% vs both); gen tok/s vs OFF "
          f"{tb['gen_tok_s'] / max(1e-9, o1['gen_tok_s']) - 1:+.1%}, vs OFF_2 {tb['gen_tok_s'] / max(1e-9, o2['gen_tok_s']) - 1:+.1%}")
    if min(g1, g2) < 0.15:
        fails.append(f"1: outputs/h gain {min(g1, g2):+.1%} < +15%")
    # 2
    a = st["TB"]
    frac = a["exact"] / max(1, a["forced"])
    print(f"  2 phrase exact at the budget {a['exact']}/{a['forced']} = {frac:.3f} (gate >= 0.99)")
    if a["forced"] < 20:
        fails.append(f"2: only {a['forced']} forced TB records (need >= 20 for a 99% readout)")
    elif frac < 0.99:
        fails.append(f"2: phrase exact {frac:.3f} < 0.99")
    # 3
    print(f"  3 TB records with phrase 4-grams outside the budget positions: {a['stray4']} (gate 0); OFF control "
          f"{st['OFF']['stray4']} + {st['OFF_2']['stray4']}")
    if a["stray4"]:
        fails.append(f"3: {a['stray4']} TB records with phrase 4-grams outside the budget positions")
    if st["OFF"]["stray4"] + st["OFF_2"]["stray4"]:
        notes.append("OFF arms also produce phrase 4-grams in model output (natural base rate): inspect before blaming TB")
    # 4
    errs = {t: max(S[t]["errors"], st[t]["errors"]) for t in S}
    print(f"  4 errors {errs} (gate 0 everywhere); TB garbage {max(tb['garbage'], a['garbage'])} (gate 0), OFF garbage "
          f"{o1['garbage']} + {o2['garbage']}")
    if any(errs.values()):
        fails.append(f"4: errors {errs}")
    if max(tb["garbage"], a["garbage"]):
        fails.append(f"4: TB garbage {max(tb['garbage'], a['garbage'])}")
    if o1["garbage"] + o2["garbage"]:
        notes.append("OFF arms (version 7's engine) produced garbage: not a TB effect, but report it")
    # 5
    off_n = st["OFF"]["forced"] + st["OFF_2"]["forced"]
    off_rate = (st["OFF"]["forced_parsed"] + st["OFF_2"]["forced_parsed"]) / max(1, off_n)
    tb_rate = a["forced_parsed"] / max(1, a["forced"])
    allowed = (1 - off_rate) * a["forced"] + 2
    unparsed = a["forced"] - a["forced_parsed"]
    print(f"  5 forced-commit parse rate TB {tb_rate:.3f} ({a['forced_parsed']}/{a['forced']}) vs OFF pooled "
          f"{off_rate:.3f} ({off_n} forced): {tb_rate - off_rate:+.1%} points; TB unparsed {unparsed} vs allowed "
          f"{allowed:.1f} (gate: OFF rate x n_TB + 2)")
    if off_n == 0:
        fails.append("5: no forced OFF records to compare with")
    elif unparsed > allowed:
        fails.append(f"5: TB unparsed forced {unparsed} > {allowed:.1f}")
    if "TB_THINK" in S:
        c = st["TB_THINK"]
        print(f"  TB_THINK ('</think>' only, not gated): out/h {S['TB_THINK']['outputs_per_h']}, exact {c['exact']}/"
              f"{c['forced']}, forced parsed {c['forced_parsed']}/{c['forced']}")
    if ps and not ps.get("restored", True):
        notes.append("holder not restored at the end of the kernel (irrelevant on Kaggle: the venv is discarded)")
    for n in notes:
        print("  NOTE:", n)
    for f in fails:
        print("  FAIL", f)
    print("VERDICT:", "G-TB2 PASS" if not fails else "G-TB2 FAIL")
    return not fails


def selftest():
    def recs(tag, n, mode, **kw):
        out = []
        for i in range(n):
            r = {"tag": tag, "key": f"k{i}_0", "mode": mode, "parsed": i % 5 != 0, "stray4": 0, "garbage": False}
            if tag.startswith("TB"):
                r.update(exact=mode == "forced", p0=12287, tp=1)
            r.update(kw)
            out.append(r)
        return out

    def summ(tag, oph, **kw):
        s = {"tag": tag, "mode": "tb" if tag.startswith("TB") else "off", "gen_tok_s": 300.0, "outputs_per_h": oph,
             "preemptions": 0, "errors": 0, "garbage": 0}
        s.update(kw)
        return s

    def base():
        S = [summ("OFF", 70.0), summ("TB", 100.0), summ("OFF_2", 68.0)]
        R = recs("OFF", 45, "forced") + recs("TB", 60, "forced") + recs("OFF_2", 44, "forced")
        return S, R

    def run(S, R):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "bench_tb.jsonl"), "w") as f:
                for s in S:
                    f.write(json.dumps(s) + "\n")
            with open(os.path.join(d, "bench_tb_records.jsonl"), "w") as f:
                for r in R:
                    f.write(json.dumps(r) + "\n")
            saved, sys.stdout = sys.stdout, open(os.devnull, "w")
            try:
                return main(d)
            finally:
                sys.stdout.close()
                sys.stdout = saved

    def tb_idx(R, k):
        return [i for i, r in enumerate(R) if r["tag"] == "TB"][k]

    cases = []

    def case(name, want):
        def deco(fn):
            cases.append((name, fn, want))
            return fn
        return deco

    @case("clean run", True)
    def _(S, R): pass

    @case("TB +14% over OFF_2", False)
    def _(S, R): S[1]["outputs_per_h"] = 0.99 * 1.15 * 68.0

    @case("1 of 60 forced not exact (98.3%)", False)
    def _(S, R): R[tb_idx(R, 3)]["exact"] = False

    @case("1 no '</think>' among 120 forced (99.2%)", True)
    def _(S, R):
        R.extend(recs("TB", 60, "forced"))
        R[tb_idx(R, 7)].update(mode="no_end", exact=False)

    @case("one stray phrase 4-gram", False)
    def _(S, R): R[tb_idx(R, 9)]["stray4"] = 1

    @case("OFF_2 one error", False)
    def _(S, R): S[2]["errors"] = 1

    @case("TB one garbage", False)
    def _(S, R): R[tb_idx(R, 2)]["garbage"] = True

    @case("TB parse 3 worse than OFF rate", False)
    def _(S, R):
        for k in (1, 2, 3):
            R[tb_idx(R, k)]["parsed"] = False

    @case("TB parse 2 worse (allowed)", True)
    def _(S, R):
        for k in (1, 2):
            R[tb_idx(R, k)]["parsed"] = False

    @case("TB parse better than OFF", True)
    def _(S, R):
        for i in [i for i, r in enumerate(R) if r["tag"] == "TB"]:
            R[i]["parsed"] = True

    @case("OFF_2 missing", False)
    def _(S, R): del S[2]

    @case("only 15 forced TB records", False)
    def _(S, R): R[:] = [r for r in R if r["tag"] != "TB"] + recs("TB", 15, "forced")

    @case("natural TB records are not counted as forced", True)
    def _(S, R): R.extend(recs("TB", 10, "natural", exact=False))

    ok = True
    for name, fn, want in cases:
        S, R = base()
        fn(S, R)
        got = run(S, R)
        ok &= got == want
        print(f"  selftest {name:42s}: {'PASS' if got else 'FAIL'} (expected {'PASS' if want else 'FAIL'}) "
              f"{'ok' if got == want else 'WRONG'}")
    print("SELFTEST", "OK" if ok else "BROKEN")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(0 if selftest() else 1)
    elif len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print(__doc__)
