#!/usr/bin/env python3
"""EXP-P readout with the FORGE_PLAN pre-registered rule (written 2026-10-27 before the result landed).

Usage:
  python expp_readout.py <expp_out_dir>          # dir holding bench_pc.jsonl and server_{OFF,ON,OFF_2}.log
  python expp_readout.py --selftest              # parse check on the EXP-F v2 / EXP-T logs (no decision)

What it reports:
  1. bench_pc.jsonl headline: ON vs OFF and OFF_2 on gen tok/s and outputs/h, cached fraction, errors, preemptions.
  2. Pure-decode step penalty p from the server logs: 10 s rows with prompt throughput 0, waiting 0, running >= 20,
     p = 1 - ON/OFF of the trimmed median gen tok/s over those rows (used only if the OFF- and OFF_2-based p agree within 0.05).
     This is the no-async + align cost that hits ALL decode time at the real caps.
  3. MTP mean acceptance length per arm (SpecDecoding rows after the first 10 min), 'Maximum concurrency' line.
  4. Real-cap projection: real = (1 - p) / (1 - s * hit) - 1 - k_align, s = re-prefill share of v7 engine time
     at the real caps (0.155 / 0.17 / 0.183 from forge/verify/tb_skeptic/reprefill_c_sens_output.txt and
     forge/outside-in/reprefill_share_output.txt), k_align = KV cost of 12 vs 9 GDN blocks per stream (0.01 / 0.05 / 0.09:
     skeptic-expp share model, central, el9/el2 sim).
Rule (FORGE_PLAN section 2, gate G-P):
  SHIP v7.2 path  : ON errors 0 AND stage2_cached_frac >= 0.90 AND ON beats BOTH OFF arms by >= +15% on gen tok/s AND
                    outputs/h AND (p measured and central projection >= +5%, i.e. p <~ 0.08)
                    OR (p not measurable AND bench gain >= +35%).
  TB TRIGGER      : errors > 0, OR cached < 0.90, OR (bench gain >= +15% but central projection < +5%).
  NO-GO (both)    : cached >= 0.90 and bench gain < +15% (the re-prefill cost model itself is wrong -> drop TB too).
"""
import json, os, re, statistics, sys

ROW = re.compile(r"(\d\d:\d\d:\d\d) \[loggers\.py:\d+\] Engine 000: Avg prompt throughput: ([0-9.]+) tokens/s, "
                 r"Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, "
                 r"GPU KV cache usage: ([0-9.]+)%")
SPEC = re.compile(r"(\d\d:\d\d:\d\d) \[metrics\.py:\d+\] SpecDecoding metrics: Mean acceptance length: ([0-9.]+)")
CONC = re.compile(r"Maximum concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x")


def tsec(t):
    h, m, s = map(int, t.split(":"))
    return 3600 * h + 60 * m + s


def parse_log(path, skip_s=600):
    rows, spec, conc = [], [], None
    t0 = None
    with open(path, errors="replace") as f:
        for line in f:
            m = ROW.search(line)
            if m:
                t = tsec(m.group(1))
                if t0 is None and float(m.group(3)) > 0:
                    t0 = t
                rows.append((t, float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)), float(m.group(6))))
                continue
            m = SPEC.search(line)
            if m:
                spec.append((tsec(m.group(1)), float(m.group(2))))
                continue
            m = CONC.search(line)
            if m:
                conc = (m.group(1), float(m.group(2)))
    if t0 is not None:
        rows = [r for r in rows if r[0] - t0 >= skip_s]
        spec = [s for s in spec if s[0] - t0 >= skip_s]
    return rows, spec, conc


def pure_decode(rows, min_running=20):
    return [r for r in rows if r[1] == 0.0 and r[4] == 0 and r[3] >= min_running and r[2] > 0]


def trimmed_median(rs):
    if not rs:
        return None
    m = statistics.median(r[2] for r in rs)
    keep = [r[2] for r in rs if r[2] >= 0.5 * m]
    return statistics.median(keep)


def penalty(off_rows, on_rows):
    """p = 1 - trimmed-median pure-decode gen tok/s (ON) / same (OFF). Identical-arm noise on EXP-F v2 is ~1-5%,
    so p is used only if the OFF and OFF_2 based estimates agree within 0.05 (checked in main)."""
    a, b = trimmed_median(off_rows), trimmed_median(on_rows)
    if a is None or b is None or len(off_rows) < 10 or len(on_rows) < 10:
        return None, 0
    return 1.0 - b / a, min(len(off_rows), len(on_rows))


def project(p, hit):
    out = {}
    for s_name, s in (("lo", 0.155), ("mid", 0.17), ("hi", 0.183)):
        for k_name, k in (("k1", 0.01), ("k5", 0.05), ("k9", 0.09)):
            out[f"{s_name}/{k_name}"] = (1 - p) / (1 - s * hit) - 1 - k
    return out


def main(d):
    recs = {}
    bp = os.path.join(d, "bench_pc.jsonl")
    if os.path.exists(bp):
        for line in open(bp):
            line = line.strip()
            if line:
                r = json.loads(line)
                recs[r["tag"]] = r
    print("== bench_pc.jsonl")
    for t, r in recs.items():
        print(f"  {t:6s} gen {r['gen_tok_s']:7.1f} tok/s  out/h {r['outputs_per_h']:6.1f}  hit {r['prefix_hit']:.3f}  "
              f"st2 cached {r['stage2_cached_frac']:.3f}  st2 {r['stage2_done']}  err {r['errors']}  preempt {r['preemptions']}  "
              f"run {r['running_mean']} wait {r['waiting_mean']}")
    logs = {t: parse_log(os.path.join(d, f"server_{t}.log")) for t in ("OFF", "ON", "OFF_2")
            if os.path.exists(os.path.join(d, f"server_{t}.log"))}
    print("== server logs (rows after the first 10 min of generation)")
    for t, (rows, spec, conc) in logs.items():
        pd = pure_decode(rows)
        acc = statistics.mean(s[1] for s in spec) if spec else float("nan")
        print(f"  {t:6s} rows {len(rows):4d} pure-decode {len(pd):4d}  med gen(pure) "
              f"{statistics.median([r[2] for r in pd]) if pd else float('nan'):7.1f}  MTP mean acc len {acc:.2f}  "
              f"max-conc {conc}")
    gains = {}
    if "ON" in recs:
        for o in ("OFF", "OFF_2"):
            if o in recs:
                gains[o] = (recs["ON"]["gen_tok_s"] / recs[o]["gen_tok_s"] - 1,
                            recs["ON"]["outputs_per_h"] / max(1e-9, recs[o]["outputs_per_h"]) - 1)
    for o, (g1, g2) in gains.items():
        print(f"  ON vs {o}: gen {g1:+.1%}  outputs/h {g2:+.1%}")
    pens = []
    if "ON" in logs:
        for o in ("OFF", "OFF_2"):
            if o in logs:
                p, n = penalty(pure_decode(logs[o][0]), pure_decode(logs["ON"][0]))
                if p is not None:
                    pens.append((p, n))
                    print(f"  pure-decode step penalty ON vs {o}: p = {p:+.3f} (rows {n})")
    if not recs or "ON" not in recs or not gains:
        print("VERDICT: incomplete (no ON arm or no OFF arm in bench_pc.jsonl)")
        return
    on = recs["ON"]
    gmin = min(min(g) for g in gains.values())
    hit = on["stage2_cached_frac"]
    p = None
    off_noise = None
    if "OFF" in logs and "OFF_2" in logs:
        off_noise, _ = penalty(pure_decode(logs["OFF"][0]), pure_decode(logs["OFF_2"][0]))
        if off_noise is not None:
            print(f"  identical-arm noise OFF_2 vs OFF: {off_noise:+.3f}")
    if pens and (len(pens) == 1 or abs(pens[0][0] - pens[1][0]) <= 0.05):
        p = sum(x * n for x, n in pens) / sum(n for _, n in pens)
        pr = project(p, min(hit, 1.0))
        print("  real-cap projection (s lo/mid/hi x k_align 1/5/9%): " +
              "  ".join(f"{k} {v:+.1%}" for k, v in pr.items()))
        central = pr["mid/k5"]
        print(f"  central projection {central:+.1%}  -> el7 points (+10% tokens = +0.28, 0.20-0.38): "
              f"{central * 2.8:+.2f} ({central * 2.0:+.2f}..{central * 3.8:+.2f})")
    if on["errors"] > 0 or hit < 0.90:
        verdict = "TB TRIGGER (v7.2 NOT shipped): errors or low cached fraction"
    elif gmin < 0.15:
        verdict = "NO-GO for v7.2 AND TB: cache hits but bench gain < +15% -> re-prefill cost model wrong"
    elif p is not None:
        verdict = ("SHIP v7.2 path (G-P pass)" if project(p, hit)["mid/k5"] >= 0.05
                   else "TB TRIGGER: bench gain ok but decode penalty too large for the real caps")
    else:
        verdict = "SHIP v7.2 path (G-P pass, bench >= +35%)" if gmin >= 0.35 else \
            "AMBIGUOUS (no pure-decode rows; bench +15..35%): do not ship v7.2 blind -> TB TRIGGER"
    conc = logs.get("ON", (None, None, None))[2]
    if conc and abs(conc[1] - 14.34) > 0.2:
        print(f"  NOTE: ON max concurrency {conc[1]}x, expected ~14.3x (align = 12 GDN blocks per stream)")
    print("VERDICT:", verdict)


def selftest():
    base = os.path.join(os.path.dirname(__file__), "..", "..")
    for path in (os.path.join(base, "exp_f_kaggle", "out2", "expf", "server_A_untuned.log"),
                 os.path.join(base, "exp_t_kaggle", "out", "expt", "vllm_server.log")):
        rows, spec, conc = parse_log(path, skip_s=0)
        pd = pure_decode(rows)
        print(os.path.basename(path), "rows", len(rows), "pure-decode", len(pd), "spec", len(spec), "conc", conc,
              "med pure gen", statistics.median([r[2] for r in pd]) if pd else None)
    a = parse_log(os.path.join(base, "exp_f_kaggle", "out2", "expf", "server_A_untuned.log"), skip_s=0)[0]
    b = parse_log(os.path.join(base, "exp_f_kaggle", "out2", "expf", "server_A_untuned_2.log"), skip_s=0)[0]
    print("penalty untuned_2 vs untuned (should be ~0):", penalty(pure_decode(a), pure_decode(b)))
    c = parse_log(os.path.join(base, "exp_f_kaggle", "out2", "expf", "server_A3_tuned.log"), skip_s=0)[0]
    print("penalty A3_tuned vs untuned (should be ~0):", penalty(pure_decode(a), pure_decode(c)))
    print("projection p=0.04 hit 0.97:", {k: round(v, 3) for k, v in project(0.04, 0.97).items()})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print(__doc__)
