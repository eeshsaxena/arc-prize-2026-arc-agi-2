#!/usr/bin/env python3
"""X1-T readout (X1T_PREREG.md): G2c traces at temperature 1.0 against the 15/48 G2c baseline (design A), or against a
same-box T 0.6 control from the same server session (design AB). The DET formula, the rho ratio and the paired
task bootstrap are exp_t_score.py's, unchanged: DET = generated + 0.17 x (prompt + re-prefill), re-prefill = prompt +
stage 1 for forced / continued commits; lb80 = the 20th percentile of rho over 4,000 task resamples (random.Random(7)).

  python x1t_score.py --traces x1t_T100.jsonl --design a  [--baseline g2c_baseline_per_output.json] [--json v.json]
  python x1t_score.py --traces x1t_T100.jsonl --design ab --control x1t_T060.jsonl [...]
  python x1t_score.py --selftest [--baseline-traces ../kit/g2c_traces.jsonl] [--expt-traces ...] [--exp-t-score ...]

Gates (pre-registered; both designs need all 48 outputs of each gating arm and no request errors in them):
  A : H >= 14/48, rho >= 1.25 and lb80 >= 1.00, all against the baseline.
  AB: H >= 14/48 and H >= H_control - 1; rho >= 1.25 and lb80 >= 1.00, both against the same-box control.
      If the control arm is incomplete (< 48 outputs) or has request errors, the readout falls back to A.
A T 1.0 arm with fewer than 48 outputs gives INCOMPLETE: no verdict, and v7 stays as it is.
"""
import argparse, json, os, random, re, subprocess, sys

W = 0.17
HERE = os.path.dirname(os.path.abspath(__file__))
H_FLOOR, RHO_GATE, LB_GATE = 14, 1.25, 1.00


def det_of(t):
    gen = (t.get("stage1_tokens") or 0) + (t.get("stage2_tokens") or 0)
    p = t.get("prompt_tokens") or 0
    rp = (p + (t.get("stage1_tokens") or 0)) if t.get("mode") in ("forced", "continued") else 0
    return gen, gen + W * (p + rp)


def load_traces(path):
    """{key: record}; the LAST record of a key wins (exp_t_score.py's rule; a resumed errored key is superseded).
    A cut last line (a copy taken mid-write by pull_x1t.sh) is skipped with a note; a bad line elsewhere raises."""
    T, n = {}, 0
    lines = [x for x in open(path) if x.strip()]
    for i, line in enumerate(lines):
        try:
            t = json.loads(line)
        except ValueError:
            if i == len(lines) - 1:
                print("  note: %s: the last line is cut (copied mid-write), skipped" % os.path.basename(path))
                continue
            raise
        T[t["key"]] = t
        n += 1
    return T, n - len(T)


def rows_from_traces(T, base):
    out = {}
    for k in base:
        if k in T:
            t = T[k]
            gen, det = det_of(t)
            out[k] = {"task": base[k]["task"], "bucket": base[k]["bucket"], "h": int(bool(t.get("correct"))),
                      "det": det, "gen": gen, "parsed": bool(t.get("parsed")), "err": "error" in t,
                      "mode": t.get("mode"), "s1": t.get("stage1_tokens") or 0, "temp": t.get("temperature")}
    return out


def rows_from_baseline(base):
    return {k: {"task": b["task"], "bucket": b["bucket"], "h": int(bool(b["correct"])), "det": b["det"],
                "gen": b["gen"], "parsed": None, "err": False, "mode": b["mode"], "s1": b["stage1"], "temp": 0.6}
            for k, b in base.items()}


def agg(ks, cand, ref):
    h, d = sum(cand[k]["h"] for k in ks), sum(cand[k]["det"] for k in ks)
    bh, bd = sum(ref[k]["h"] for k in ks), sum(ref[k]["det"] for k in ks)
    rho = (h / d) / (bh / bd) if h and d and bh and bd else (0.0 if not h else float("inf"))
    return h, d, bh, bd, rho


def lb80(ks, cand, ref, boot):
    tasks = sorted({cand[k]["task"] for k in ks})
    by = {t: [k for k in ks if cand[k]["task"] == t] for t in tasks}
    rng, vals = random.Random(7), []
    for _ in range(boot):
        pick = [k for t in (rng.choice(tasks) for _ in tasks) for k in by[t]]
        vals.append(agg(pick, cand, ref)[4])
    vals.sort()
    return vals[int(0.2 * len(vals))]


def compare(name, cand, ref, keys, boot, out, lines):
    """the exp_t_score.py block: all / code / direct lines of cand against ref on `keys`"""
    res = {}
    for part, ks in (("all", keys), ("code", [k for k in keys if cand[k]["bucket"] == "code"]),
                     ("direct", [k for k in keys if cand[k]["bucket"] == "direct"])):
        if not ks:
            continue
        h, d, bh, bd, rho = agg(ks, cand, ref)
        lb = lb80(ks, cand, ref, boot)
        res[part] = {"outputs": len(ks), "H": h, "DET": d, "ref_H": bh, "ref_DET": bd, "rho": rho, "lb80": lb}
        lines.append("  %-24s %-6s outs %2d  H %2d (ref %2d)  DET %9.0f (ref %9.0f)  rho %.2f  lb80 %.2f" % (
            name, part, len(ks), h, bh, d, bd, rho, lb))
    out[name] = res
    return res.get("all")


def describe(label, rows, keys, lines):
    s1 = [rows[k]["s1"] for k in keys]
    modes = {}
    for k in keys:
        modes[rows[k]["mode"]] = modes.get(rows[k]["mode"], 0) + 1
    unparsed = sum(rows[k]["parsed"] is False for k in keys)
    lines.append("  %-9s outs %2d  H %2d  DET %9.0f  mean stage-1 %5.0f  modes %s  unparsed %s  errors %d" % (
        label, len(keys), sum(rows[k]["h"] for k in keys), sum(rows[k]["det"] for k in keys),
        sum(s1) / max(len(s1), 1), dict(sorted(modes.items(), key=lambda x: str(x[0]))),
        unparsed if rows[keys[0]]["parsed"] is not None else "-", sum(rows[k]["err"] for k in keys)))


def score(cand_T, base, design, ctl_T=None, boot=4000, dup=(0, 0)):
    """-> (verdict dict, printable lines). cand_T / ctl_T: {key: record}; base: the baseline json's 'outputs'."""
    lines, out = [], {"design_requested": design}
    B = rows_from_baseline(base)
    C = rows_from_traces(cand_T, base)
    keys = [k for k in base if k in C]
    full = len(keys) == len(base)
    temps = sorted({C[k]["temp"] for k in keys if C[k]["temp"] is not None})
    lines.append("X1-T: T-arm %d/%d outputs (temperature %s)%s" % (
        len(keys), len(base), temps or "?", ", %d superseded duplicate records" % dup[0] if dup[0] else ""))
    if keys:
        describe("T-arm", C, keys, lines)
    describe("baseline", B, list(base), lines)
    X = None
    if ctl_T is not None:
        X = rows_from_traces(ctl_T, base)
        xkeys = [k for k in base if k in X]
        ctemps = sorted({X[k]["temp"] for k in xkeys if X[k]["temp"] is not None})
        lines.append("  control: %d/%d outputs (temperature %s)%s" % (
            len(xkeys), len(base), ctemps or "?", ", %d superseded duplicate records" % dup[1] if dup[1] else ""))
        if xkeys:
            describe("control", X, xkeys, lines)
    used = design
    if design == "ab":
        ok_ctl = X is not None and len(X) == len(base) and not any(r["err"] for r in X.values())
        if not ok_ctl:
            used = "a"
            lines.append("  design AB requested, but the control arm is incomplete or has request errors -> "
                         "pre-registered fallback to design A (T-arm against the baseline)")
    out["design_used"] = used
    if not keys:
        out["verdict"] = "INCOMPLETE"
        lines.append("X1-T VERDICT: INCOMPLETE (no T-arm outputs) -> no decision, v7 unchanged")
        return out, lines
    lines.append("  readouts (exp_t_score.py's block):")
    vs_base = compare("T-arm vs baseline", C, B, keys, boot, out, lines)
    if X is not None:
        common = [k for k in keys if k in X]
        if common:
            compare("T-arm vs same-box ctl", C, X, common, boot, out, lines)
            compare("ctl vs baseline (host)", X, B, common, boot, out, lines)
            P = {k: dict(B[k], h=(B[k]["h"] + X[k]["h"]) / 2, det=(B[k]["det"] + X[k]["det"]) / 2) for k in common}
            compare("T-arm vs pooled T0.6", C, P, common, boot, out, lines)
    if used == "ab":
        g = out["T-arm vs same-box ctl"]["all"]
        h_ctl = g["ref_H"]
        gates = [("H >= 14/48", g["H"] >= H_FLOOR, g["H"]),
                 ("H >= H_control - 1", g["H"] >= h_ctl - 1, "%d vs %d" % (g["H"], h_ctl)),
                 ("rho vs same-box control >= 1.25", g["rho"] >= RHO_GATE, g["rho"]),
                 ("lb80 vs same-box control >= 1.00", g["lb80"] >= LB_GATE, g["lb80"]),
                 ("no request errors (both arms)", not any(C[k]["err"] for k in keys)
                  and not any(r["err"] for r in X.values()),
                  sum(C[k]["err"] for k in keys) + sum(r["err"] for r in X.values()))]
    else:
        g = vs_base
        gates = [("H >= 14/48", g["H"] >= H_FLOOR, g["H"]),
                 ("rho vs baseline >= 1.25", g["rho"] >= RHO_GATE, g["rho"]),
                 ("lb80 vs baseline >= 1.00", g["lb80"] >= LB_GATE, g["lb80"]),
                 ("no request errors", not any(C[k]["err"] for k in keys), sum(C[k]["err"] for k in keys))]
    lines.append("  gates, design %s:" % used.upper())
    for n, ok, v in gates:
        lines.append("    %-3s %s = %s" % ("ok" if ok else "no", n, v))
    out["gates"] = [{"gate": n, "pass": bool(ok), "value": v} for n, ok, v in gates]
    if not full:
        out["verdict"] = "INCOMPLETE"
        lines.append("X1-T VERDICT: INCOMPLETE (T-arm %d/%d) -> no decision, v7 unchanged" % (len(keys), len(base)))
    else:
        out["verdict"] = "GO" if all(ok for _, ok, _ in gates) else "NO-GO"
        lines.append("X1-T VERDICT: %s (design %s)%s" % (
            out["verdict"], used.upper(), " -> QWEN_TEMP=1.0 rides the Saturday builds, G-C validates it"
            if out["verdict"] == "GO" else " -> v7 keeps T 0.6"))
    return out, lines


# ---------------------------------------------------------------- selftest
def selftest(a):
    fails = []

    def check(name, ok, detail=""):
        print("  %-4s %s%s" % ("ok" if ok else "FAIL", name, (": " + str(detail)) if detail else ""))
        if not ok:
            fails.append(name)

    bj = json.load(open(a.baseline))
    base = bj["outputs"]
    BT, dup = load_traces(a.baseline_traces)
    print("SELFTEST 1: the baseline's own traces as the T-arm (design A) reproduce the 15/48 baseline")
    per = []
    for k, b in base.items():
        t = BT.get(k)
        if t is None:
            per.append((k, "missing"))
            continue
        gen, det = det_of(t)
        rp = (t["prompt_tokens"] + t["stage1_tokens"]) if t["mode"] in ("forced", "continued") else 0
        if (abs(det - b["det"]) > 0.011 or gen != b["gen"] or t["mode"] != b["mode"] or t["prompt_tokens"] != b["prompt"]
                or rp != b["reprefill"] or bool(t["correct"]) != bool(b["correct"])):
            per.append((k, det, b["det"]))
    check("48 per-output rows equal the baseline json (det, gen, mode, prompt, re-prefill, correct)",
          not per and len(BT) == 48 and dup == 0, per[:3])
    v, lines = score(BT, base, "a", boot=a.boot)
    print("\n".join("    | " + x for x in lines))
    g = v["T-arm vs baseline"]["all"]
    tot = bj["totals"]["all"]
    check("H 15/48, DET 3,067,027", g["H"] == 15 == tot["correct"] and abs(g["DET"] - tot["det"]) < 0.5,
          (g["H"], g["DET"]))
    check("rho 1.00 and lb80 1.00", abs(g["rho"] - 1) < 1e-9 and abs(g["lb80"] - 1) < 1e-9, (g["rho"], g["lb80"]))
    check("code 3/25 and direct 12/23", v["T-arm vs baseline"]["code"]["H"] == 3 and
          v["T-arm vs baseline"]["direct"]["H"] == 12)
    check("verdict NO-GO (rho 1.00 < 1.25)", v["verdict"] == "NO-GO" and v["design_used"] == "a", v["verdict"])

    print("SELFTEST 2: design AB with the baseline traces as both arms")
    v, lines = score(BT, base, "ab", ctl_T=BT, boot=a.boot)
    g = v["T-arm vs same-box ctl"]["all"]
    check("design AB used, rho 1.00, lb80 1.00, NO-GO",
          v["design_used"] == "ab" and abs(g["rho"] - 1) < 1e-9 and abs(g["lb80"] - 1) < 1e-9 and v["verdict"] == "NO-GO",
          (v["design_used"], g["rho"], g["lb80"], v["verdict"]))
    short = {k: t for i, (k, t) in enumerate(BT.items()) if i < 47}
    v, lines = score(BT, base, "ab", ctl_T=short, boot=a.boot)
    check("control 47/48 -> pre-registered fallback to design A", v["design_used"] == "a", v["design_used"])
    v, _ = score(short, base, "a", boot=a.boot)
    check("T-arm 47/48 -> INCOMPLETE", v["verdict"] == "INCOMPLETE", v["verdict"])

    print("SELFTEST 3: gate logic on synthetic arms")
    wrong = [k for k in base if not base[k]["correct"]]
    tasks_used, flip = set(), []
    for k in wrong:  # 6 wrong outputs in 6 different tasks become correct: H 21, DET unchanged
        if base[k]["task"] not in tasks_used and len(flip) < 6:
            flip.append(k)
            tasks_used.add(base[k]["task"])
    up = {k: dict(t, correct=(t["correct"] or k in flip)) for k, t in BT.items()}
    v, _ = score(up, base, "a", boot=a.boot)
    g = v["T-arm vs baseline"]["all"]
    exp = "GO" if (g["H"] >= 14 and g["rho"] >= 1.25 and g["lb80"] >= 1.0) else "NO-GO"
    check("+6 solves: H 21, rho 1.40, verdict follows the gates", g["H"] == 21 and abs(g["rho"] - 1.4) < 1e-9
          and v["verdict"] == exp, (g["H"], round(g["rho"], 3), g["lb80"], v["verdict"]))
    check("+6 solves passes all gates (GO)", v["verdict"] == "GO", v["verdict"])
    right = [k for k in base if base[k]["correct"]][:2]
    cheap = {k: dict(t, correct=(t["correct"] and k not in right), stage1_tokens=t["stage1_tokens"] // 2,
                     stage2_tokens=(t.get("stage2_tokens") or 0) // 2, prompt_tokens=t["prompt_tokens"] // 2)
             for k, t in BT.items()}
    v, _ = score(cheap, base, "a", boot=a.boot)
    g = v["T-arm vs baseline"]["all"]
    check("13/48 at half the DET: rho >= 1.25 but H < 14 -> NO-GO", g["H"] == 13 and g["rho"] >= 1.25
          and v["verdict"] == "NO-GO", (g["H"], round(g["rho"], 3), v["verdict"]))
    err = dict(up)
    k0 = next(iter(err))
    err[k0] = dict(err[k0], error="RuntimeError('x')", correct=False)
    v, _ = score(err, base, "a", boot=a.boot)
    check("one request error -> NO-GO", v["verdict"] == "NO-GO", v["verdict"])
    v, _ = score(up, base, "ab", ctl_T=up, boot=a.boot)
    check("AB: T-arm = control (+6 each) -> NO-GO against the same-box control", v["verdict"] == "NO-GO", v["verdict"])
    v, _ = score(up, base, "ab", ctl_T=BT, boot=a.boot)
    g = v["T-arm vs same-box ctl"]["all"]
    check("AB: T-arm +6 against a baseline-like control -> GO", v["verdict"] == "GO" and g["ref_H"] == 15,
          (g["H"], g["ref_H"], g["rho"], g["lb80"], v["verdict"]))
    hi = {k: dict(t, correct=True) if k in flip[:5] else t for k, t in BT.items()}
    v, _ = score(up, base, "ab", ctl_T=hi, boot=a.boot)
    g = v["T-arm vs same-box ctl"]["all"]
    check("AB: a lucky control (20/48) blocks the same T-arm", v["verdict"] == "NO-GO" and g["ref_H"] == 20,
          (g["H"], g["ref_H"], round(g["rho"], 3), v["verdict"]))

    print("SELFTEST 4: parity with exp_t_score.py on the EXP-T traces")
    if a.expt_traces and os.path.exists(a.expt_traces) and os.path.exists(a.exp_t_score):
        ET, _ = load_traces(a.expt_traces)
        v, lines = score(ET, base, "a", boot=a.boot)
        mine = v["T-arm vs baseline"]
        r = subprocess.run([sys.executable, "-I", a.exp_t_score, "--traces", a.expt_traces, "--baseline", a.baseline,
                            "--boot", str(a.boot)], capture_output=True, text=True)
        ref = {}
        for line in r.stdout.splitlines():
            m = re.match(r"\s+(all|code|direct)\s+outs\s+(\d+)\s+H_T\s+(\d+) \(base\s+(\d+)\)\s+DET_T\s+(\d+) \(base\s+"
                         r"(\d+)\)\s+rho_T ([\d.]+)\s+lb80 ([\d.]+)", line)
            if m:
                ref[m.group(1)] = [int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)),
                                   float(m.group(7)), float(m.group(8))]
        ok = r.returncode == 0 and set(ref) == set(mine) and all(
            ref[p] == [mine[p]["outputs"], mine[p]["H"], mine[p]["ref_H"], int("%.0f" % mine[p]["DET"]),
                       int("%.0f" % mine[p]["ref_DET"]), float("%.2f" % mine[p]["rho"]), float("%.2f" % mine[p]["lb80"])]
            for p in ref)
        check("all / code / direct lines equal exp_t_score.py's (H, DET, rho, lb80)", ok,
              {p: (ref.get(p), mine.get(p, {}).get("rho"), mine.get(p, {}).get("lb80")) for p in ("all",)})
        g = mine["all"]
        check("EXP-T readout as booked in HANDOFF: 14/48, rho 0.98, lb80 0.80",
              g["H"] == 14 and "%.2f" % g["rho"] == "0.98" and "%.2f" % g["lb80"] == "0.80", (g["H"], g["rho"], g["lb80"]))
    else:
        print("  skip (no EXP-T traces or exp_t_score.py)")

    print("SELFTEST 5: the kit's parser + task copy re-derive every natural baseline answer")
    try:
        sys.path.insert(0, HERE)
        sys.dont_write_bytecode = True  # keep the kit directory free of __pycache__
        from qwen_phase import parse_grid
        sols = json.load(open(a.solutions))
        nat = [k for k in base if BT[k]["mode"] == "natural"]
        bad = []
        for k in nat:
            tid, idx = k.rsplit("_", 1)
            g = parse_grid(BT[k]["stage1_text"].rsplit("</think>", 1)[-1])
            if (g == sols[tid][int(idx)]) != bool(BT[k]["correct"]):
                bad.append(k)
        check("%d natural traces: parse_grid(answer) == solution equals the stored flag" % len(nat), not bad and nat, bad)
    except ImportError as e:
        print("  skip (%s)" % e)

    print("SELFTEST", "PASS" if not fails else "FAIL: " + "; ".join(fails))
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces")
    ap.add_argument("--control")
    ap.add_argument("--design", choices=["a", "ab"])
    ap.add_argument("--baseline", default=os.path.join(HERE, "g2c_baseline_per_output.json"))
    ap.add_argument("--partial", action="store_true", help="print the readout even when an arm is incomplete")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--json", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--baseline-traces", default=os.path.join(HERE, "..", "kit", "g2c_traces.jsonl"))
    ap.add_argument("--expt-traces", default=os.path.join(HERE, "..", "..", "exp_t_kaggle", "out", "expt",
                                                          "g2c_traces_T.jsonl"))
    ap.add_argument("--exp-t-score", default=os.path.join(HERE, "..", "..", "exp_t_kaggle", "exp_t_score.py"))
    ap.add_argument("--solutions", default=os.path.join(HERE, "arc-agi_evaluation2_solutions.json"))
    a = ap.parse_args()
    if a.selftest:
        return selftest(a)
    if not a.traces:
        ap.error("--traces is required (or --selftest)")
    design = a.design or ("ab" if a.control else "a")
    if design == "ab" and not a.control:
        ap.error("--design ab needs --control")
    base = json.load(open(a.baseline))["outputs"]
    T, d1 = load_traces(a.traces)
    X, d2 = load_traces(a.control) if a.control and os.path.exists(a.control) else (None, 0)
    if a.control and X is None:
        X = {}
    v, lines = score(T, base, design, ctl_T=X, boot=a.boot, dup=(d1, d2))
    if v["verdict"] == "INCOMPLETE" and not a.partial:
        lines = [x for x in lines if x.startswith("X1-T")]
        lines.insert(1, "  (an arm is incomplete; pass --partial for the full readout)")
    print("\n".join(lines))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(v, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
