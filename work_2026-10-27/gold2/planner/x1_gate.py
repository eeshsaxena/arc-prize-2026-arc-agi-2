#!/usr/bin/env python3
"""X1 gate, PRE-REGISTERED 2026-10-28 (planner, GOLD2_PLAN.md section 2) before any Flash-Next token was generated.

X1 = Qwen3.8-Flash-Next EXL3 3.05 bpw (turboderp branch 3.05bpw_h5_ng5 = kibuna/qw-mirror-d) on exllamav3 1.6.5 +
tabbyAPI, one rental GPU, replaying the G2c protocol (48 NVARC-failed eval2 outputs, think cap 61,440, answer cap
4,096, forced commit on length, C24, T 0.6 / top_p 0.95 / top_k 20 / min_p 0, xhigh) against the 27B baseline
15/48 at 3,067,027 DET (gold_rental/kit/g2c_baseline_per_output.json).

  python -X utf8 x1_gate.py --traces x1_out/g2c_traces_fn.jsonl [--probe x1_out/probe.json]
  python -X utf8 x1_gate.py --selftest

probe.json (optional, from run_x1.sh): {"tps_mtp_off": float, "tps_mtp_on": float, "ready_s": float,
  "http_503": int, "worker_deaths": int}. tps_* = generated tok/s over the same elapsed window at C24.

Verdicts (fixed now, do not edit after X1 starts):
  NO DATA   fewer than 40 of 48 outputs finished, or the server never served (treat as KILL for 11-01)
  KILL      H <= 18, or DET > 1.20 x base, or rho < 1.00, or errors > 2, or unparsed > 3,
            or (probe given) MTP on/off tok/s < 1.15 or any worker death / HTTP 503 wedge
  CONTINUE  H >= 23 and rho >= 1.40 and lb80 >= 1.00 (and the probe, if given, passes)
  GREY      anything else: FN is not worth a Kaggle slot by 11-01; record the finding, spend nothing more
Missing outputs (unfinished at the hard stop) are scored as wrong at 1.2 x the baseline's DET for that key.
"""
import argparse, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.normpath(os.path.join(HERE, "..", ".."))           # work_2026-10-27
BASE = os.path.join(W27, "gold_rental", "kit", "g2c_baseline_per_output.json")
BASE_TRACES = os.path.join(W27, "gold_rental", "kit", "g2c_traces.jsonl")
W = 0.17   # DET prefill weight, identical to exp_t_score.py / g2c_baseline_per_output.json


def det_of(t):
    gen = (t.get("stage1_tokens") or 0) + (t.get("stage2_tokens") or 0)
    p = t.get("prompt_tokens") or 0
    rp = (p + (t.get("stage1_tokens") or 0)) if t.get("mode") in ("forced", "continued") else 0
    return gen + W * (p + rp)


def score(traces, base, probe=None, boot=4000):
    T = {t["key"]: t for t in traces}
    keys = list(base)
    finished = [k for k in keys if k in T]
    rows = {}
    for k in keys:
        b = base[k]
        if k in T:
            t = T[k]
            silent = (t.get("mode") == "natural" and "</think>" not in (t.get("stage1_text") or "")
                      and (t.get("stage1_tokens") or 0) < 50)
            rows[k] = dict(task=b["task"], h=int(bool(t.get("correct"))), det=det_of(t), bh=int(bool(b["correct"])),
                           bdet=b["det"], parsed=bool(t.get("parsed")), err="error" in t, silent=silent)
        else:
            rows[k] = dict(task=b["task"], h=0, det=1.2 * b["det"], bh=int(bool(b["correct"])), bdet=b["det"],
                           parsed=False, err=False, silent=False)

    def agg(ks):
        h, d = sum(rows[k]["h"] for k in ks), sum(rows[k]["det"] for k in ks)
        bh, bd = sum(rows[k]["bh"] for k in ks), sum(rows[k]["bdet"] for k in ks)
        return h, d, bh, bd, ((h / d) / (bh / bd) if d and bh and bd else 0.0)

    tasks = sorted({rows[k]["task"] for k in keys})
    by = {t: [k for k in keys if rows[k]["task"] == t] for t in tasks}
    rng, vals = random.Random(7), []
    for _ in range(boot):
        vals.append(agg([k for t in (rng.choice(tasks) for _ in tasks) for k in by[t]])[4])
    vals.sort()
    lb80 = vals[int(0.2 * len(vals))]
    h, d, bh, bd, rho = agg(keys)
    errors = sum(rows[k]["err"] for k in finished)
    unparsed = sum(not rows[k]["parsed"] for k in finished)
    silent = sum(rows[k]["silent"] for k in finished)
    out = dict(finished=len(finished), H=h, base_H=bh, DET=round(d), base_DET=round(bd), det_ratio=round(d / bd, 3),
               rho=round(rho, 3), lb80=round(lb80, 3), errors=errors, unparsed=unparsed, silent_empty=silent)
    reasons = []
    if len(finished) < 40:
        out["verdict"], out["reasons"] = "NO DATA", ["only %d/48 outputs finished" % len(finished)]
        return out
    if h <= 18:
        reasons.append("H %d <= 18" % h)
    if d > 1.20 * bd:
        reasons.append("DET ratio %.2f > 1.20" % (d / bd))
    if rho < 1.0:
        reasons.append("rho %.2f < 1.00" % rho)
    if errors > 2:
        reasons.append("errors %d > 2" % errors)
    if unparsed > 3:
        reasons.append("unparsed %d > 3" % unparsed)
    probe_ok = True
    if probe:
        r = (probe.get("tps_mtp_on") or 0) / max(probe.get("tps_mtp_off") or 1e-9, 1e-9)
        out["mtp_ratio"] = round(r, 3)
        if r < 1.15:
            reasons.append("MTP on/off %.2f < 1.15 (no-MTP P1 is 0.58-0.88x of v7: 4xL4 path dead)" % r)
            probe_ok = False
        if (probe.get("worker_deaths") or 0) > 0 or (probe.get("http_503") or 0) > 0:
            reasons.append("worker deaths %s / 503 %s" % (probe.get("worker_deaths"), probe.get("http_503")))
            probe_ok = False
    if reasons:
        out["verdict"], out["reasons"] = "KILL", reasons
    elif h >= 23 and rho >= 1.40 and lb80 >= 1.0 and probe_ok:
        out["verdict"], out["reasons"] = "CONTINUE", ["H %d >= 23, rho %.2f >= 1.40, lb80 %.2f >= 1.00" % (h, rho, lb80)]
    else:
        out["verdict"], out["reasons"] = "GREY", ["not a kill, not strong enough for a slot by 11-01"]
    if silent > 1:
        out["reasons"].append("WARN silent-empty natural records %d > 1 (in-stream error without [DONE]?)" % silent)
    return out


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def selftest():
    base = json.load(open(BASE))["outputs"]
    tr = load_jsonl(BASE_TRACES)
    cases = []
    r = score(tr, base, boot=1000); cases.append(("27B baseline traces -> KILL", r["verdict"] == "KILL" and r["H"] == 15, r))
    wrong = [t["key"] for t in tr if not t.get("correct")][:8]
    tr2 = [dict(t, correct=True, parsed=True) if t["key"] in wrong else t for t in tr]
    r = score(tr2, base, boot=1000); cases.append(("23/48 at equal tokens -> CONTINUE", r["verdict"] == "CONTINUE", r))
    tr3 = [dict(t, stage1_tokens=int((t.get("stage1_tokens") or 0) * 1.3)) for t in tr2]
    r = score(tr3, base, boot=1000); cases.append(("23/48 at 1.3x tokens -> KILL (DET)", r["verdict"] == "KILL", r))
    tr4 = [dict(t, correct=True, parsed=True) if t["key"] in wrong[:5] else t for t in tr]
    r = score(tr4, base, boot=1000); cases.append(("20/48 at equal tokens -> GREY", r["verdict"] == "GREY", r))
    r = score(tr2, base, probe={"tps_mtp_off": 500, "tps_mtp_on": 520}, boot=1000)
    cases.append(("23/48 but MTP ratio 1.04 -> KILL", r["verdict"] == "KILL", r))
    r = score(tr2[:35], base, boot=1000); cases.append(("35/48 finished -> NO DATA", r["verdict"] == "NO DATA", r))
    ok = True
    for name, passed, r in cases:
        ok &= passed
        print("%-4s %-40s %s H=%s rho=%s lb80=%s det_ratio=%s" % ("ok" if passed else "FAIL", name, r["verdict"],
                                                                 r.get("H"), r.get("rho"), r.get("lb80"), r.get("det_ratio")))
    print("SELFTEST", "ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces")
    ap.add_argument("--baseline", default=BASE)
    ap.add_argument("--probe")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    base = json.load(open(a.baseline))["outputs"]
    probe = json.load(open(a.probe)) if a.probe else None
    r = score(load_jsonl(a.traces), base, probe)
    print(json.dumps(r, indent=1))
    print("X1 VERDICT:", r["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
