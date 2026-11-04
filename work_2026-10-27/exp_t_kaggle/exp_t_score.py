"""EXP-T readout: g2c traces of a candidate model against the G2c baseline on the same 48 outputs (EXPT_PREREG.md).

  python exp_t_score.py --traces g2c_traces_T.jsonl --baseline g2c_baseline_per_output.json [--partial]
"""
import argparse, json, random, sys

W = 0.17


def det_of(t):
    gen = (t.get("stage1_tokens") or 0) + (t.get("stage2_tokens") or 0)
    p = t.get("prompt_tokens") or 0
    rp = (p + (t.get("stage1_tokens") or 0)) if t.get("mode") in ("forced", "continued") else 0
    return gen, gen + W * (p + rp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    base = json.load(open(a.baseline))["outputs"]
    T = {}
    for l in open(a.traces):
        t = json.loads(l)
        T[t["key"]] = t
    keys = [k for k in base if k in T]
    if len(keys) < len(base) and not a.partial:
        print("traces cover %d/%d outputs (pass --partial)" % (len(keys), len(base)))
    rows = {}
    for k in keys:
        t, b = T[k], base[k]
        gen, det = det_of(t)
        rows[k] = {"task": b["task"], "bucket": b["bucket"], "h": int(bool(t.get("correct"))), "det": det, "gen": gen,
                   "bh": int(bool(b["correct"])), "bdet": b["det"], "parsed": bool(t.get("parsed")),
                   "err": "error" in t, "mode": t.get("mode"), "s1": t.get("stage1_tokens") or 0}

    def agg(ks):
        h, d = sum(rows[k]["h"] for k in ks), sum(rows[k]["det"] for k in ks)
        bh, bd = sum(rows[k]["bh"] for k in ks), sum(rows[k]["bdet"] for k in ks)
        rho = (h / d) / (bh / bd) if h and d and bh and bd else (0.0 if not h else float("inf"))
        return h, d, bh, bd, rho

    def lb80(ks):
        tasks = sorted({rows[k]["task"] for k in ks})
        by = {t: [k for k in ks if rows[k]["task"] == t] for t in tasks}
        rng, vals = random.Random(7), []
        for _ in range(a.boot):
            pick = [k for t in (rng.choice(tasks) for _ in tasks) for k in by[t]]
            vals.append(agg(pick)[4])
        vals.sort()
        return vals[int(0.2 * len(vals))]

    print("EXP-T: %d/%d outputs" % (len(keys), len(base)))
    for name, ks in (("all", keys), ("code", [k for k in keys if rows[k]["bucket"] == "code"]),
                     ("direct", [k for k in keys if rows[k]["bucket"] == "direct"])):
        if not ks:
            continue
        h, d, bh, bd, rho = agg(ks)
        print("  %-6s outs %2d  H_T %2d (base %2d)  DET_T %9.0f (base %9.0f)  rho_T %.2f  lb80 %.2f" % (
            name, len(ks), h, bh, d, bd, rho, lb80(ks)))
    s1 = [rows[k]["s1"] for k in keys]
    bs1 = [base[k]["stage1"] for k in keys]
    modes = {}
    for k in keys:
        modes[rows[k]["mode"]] = modes.get(rows[k]["mode"], 0) + 1
    bmodes = {}
    for k in keys:
        bmodes[base[k]["mode"]] = bmodes.get(base[k]["mode"], 0) + 1
    unparsed = sum(not rows[k]["parsed"] for k in keys)
    print("  mean stage-1 tokens %.0f (base %.0f) = %.2fx | modes %s (base %s) | unparsed %d | errors %d" % (
        sum(s1) / max(len(s1), 1), sum(bs1) / max(len(bs1), 1), (sum(s1) / max(sum(bs1), 1)), modes, bmodes, unparsed,
        sum(rows[k]["err"] for k in keys)))
    h, d, bh, bd, rho = agg(keys)
    gates = [("H_T >= 14/48", h >= 14, h), ("rho_T >= 1.25", rho >= 1.25, round(rho, 3)),
             ("no request errors", not any(rows[k]["err"] for k in keys), sum(rows[k]["err"] for k in keys))]
    for n, ok, v in gates:
        print("  %-4s %s = %s" % ("ok" if ok else "no", n, v))
    full = len(keys) == len(base)
    print("EXP-T VERDICT:", ("GO -> build v8-T (version 7 + model swap)" if all(g[1] for g in gates) else "NO-GO")
          if full else "PARTIAL", "(unparsed %d; check against the baseline's forced commits by hand)" % unparsed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
