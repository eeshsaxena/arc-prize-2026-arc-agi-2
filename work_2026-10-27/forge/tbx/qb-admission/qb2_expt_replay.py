"""QB2: calibration check of qb_engine against the measured Kaggle EXP-T run (no free parameter is tuned here).

Replays EXP-T exactly as it ran (work_2026-10-27/exp_t_kaggle/out/kit/g2c.py run): the 48 targets in
g2c_targets.json order through a 24-slot semaphore, each output = stage 1 (cap 61,440) then, if cut, a stage-2
request (prompt + trace + FORCE_COMMIT, answer <= 4,096) in the same slot; per-output token counts from
exp_t_kaggle/out/expt/g2c_traces_T.jsonl (prompt_tokens, stage1_tokens, stage2_tokens); pool 908 blocks (log:
1,219,399 tokens, 14.89x). Compared with the server log (vllm_server.log: Running / Waiting / KV every 10 s) and
the client log (arc-expt-thinkingcap.log: completion time of every output).
Also replays EXP-T with el2's admission assumption (first-chunk gate instead of full-sequence-must-fit) to show
which rule the measured log supports.
"""
import json, re, statistics as st, sys
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E

B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/"
keys = json.load(open(B + "kit/g2c_targets.json"))
T = {r["key"]: r for r in (json.loads(l, strict=False) for l in open(B + "expt/g2c_traces_T.jsonl", encoding="utf-8"))}
src = []
for k in keys:
    r = T[k]
    nat = r["mode"] == "natural"
    src.append((r["prompt_tokens"], r["stage1_tokens"] if nat else None, int(r.get("stage2_tokens") or 900)))

# measured: client completion times (s after 05:50:03, the first prompt), server rows
t0 = 5 * 3600 + 50 * 60 + 3
log = open(B + "arc-expt-thinkingcap.log", encoding="utf-8", errors="ignore").read()
meas = {}
for m in re.finditer(r"\[g2c\] (\d\d):(\d\d):(\d\d) (\S+) (\w+) (\d+)", log):
    h, mi, s = map(int, m.groups()[:3])
    meas[m.group(4)] = h * 3600 + mi * 60 + s - t0
PAT = re.compile(r"(\d\d):(\d\d):(\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg "
                 r"generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache "
                 r"usage: ([\d.]+)%")
rows = []
for l in open(B + "expt/vllm_server.log", encoding="utf-8", errors="ignore"):
    m = PAT.search(l)
    if m:
        h, mi, s = map(int, m.groups()[:3])
        rows.append((h * 3600 + mi * 60 + s - t0, *map(float, m.groups()[3:])))


def run(**kw):
    return E.simulate(iter(src), mode="v7", conc=24, nblocks=908, t_sweep=None, answer_cap=4096, think_cap=61440,
                      use_captime=False, timeline=True, **kw)


def report(name, res):
    fin = {}
    for o in res["finished"]:
        fin[o.idx] = o.t_done
    # outputs are created in key order, so finished order maps back through t_sub order
    sim_t = {keys[o.idx]: o.t_done for o in res["finished"]}
    d = [sim_t[k] - meas[k] for k in keys if k in meas]
    tl = res["tl"]
    def at(tt):
        return min(tl, key=lambda x: abs(x[0] - tt))
    def mrow(tt):
        return min(rows, key=lambda x: abs(x[0] - tt))
    print(f"== {name}: makespan sim {res['t'] / 60:6.1f} min vs measured {max(meas.values()) / 60:6.1f}; "
          f"per-output completion error median {st.median(d) / 60:+5.1f} min, mean |err| {st.mean(abs(x) for x in d) / 60:4.1f} min; "
          f"preemptions {res['pre']:.0f}, recompute {res['recompute'] / 1e6:.2f}M tokens, prefill {res['pf'] / 1e6:.2f}M")
    print("     min   sim R  W  KV%  gen tok/s (5-min avg)    log R  W  KV%  gen tok/s (5-min avg)")
    for mm in (5, 20, 35, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 100, 110, 120, 130, 140, 150):
        s, l = at(mm * 60), mrow(mm * 60)
        s0 = at(mm * 60 - 300)
        sg = (s[4] - s0[4]) / max(1.0, s[0] - s0[0])
        lg = st.mean(x[2] for x in rows if mm * 60 - 300 < x[0] <= mm * 60)
        print(f"   {mm:5d}   {s[1]:5d} {s[2]:2d} {100 * s[3]:5.1f}  {sg:6.0f}                  {l[3]:5.0f} {l[4]:2.0f} {l[5]:5.1f}  {lg:6.0f}")
    worst = sorted(((sim_t[k] - meas[k]) / 60, k) for k in keys)[:3] + sorted(((sim_t[k] - meas[k]) / 60, k) for k in keys)[-3:]
    print("   largest per-output errors (min):", ", ".join(f"{k} {e:+.1f}" for e, k in worst))
    return d


if __name__ == "__main__":
    print(f"EXP-T: {len(src)} outputs, {sum(1 for s in src if s[1] is None)} forced; measured {len(meas)} completions; "
          f"engine: step = {E.A0} + {E.AR}*R + {E.BKV}*KV_GB ms, prefill {E.CPF} ms/token, {E.ACC} tok/step/seq")
    base = report("qb_engine (vLLM 0.27.1 rules)", run())
    report("same engine, el2's first-chunk admission gate (full_isl=False)", run(full_isl=False))
    for name, kw in (("prefill 0.60 ms/token", dict(cpf=0.60)), ("prefill 0.85 ms/token", dict(cpf=0.85)),
                     ("acceptance 2.40", dict(acc=2.40)), ("acceptance 2.60", dict(acc=2.60))):
        r = run(**kw)
        print(f"   sensitivity {name:24s}: makespan {r['t'] / 60:6.1f} min, preemptions {r['pre']:.0f}, recompute {r['recompute'] / 1e6:.2f}M")
    print("el2 (quoted, el2_output.txt, real-cap random mix, 280 min): v7 baseline 145.8 preemptions, 2.58M recompute; "
          "the faithful engine's EXP-T preemption count above is the comparable measured-scale figure.")
