"""V3 (verify-admission-data): model-free check, on the raw EXP-T vLLM log, of which admission gate Kaggle's vLLM 0.27.1
ran: full-sequence-must-fit (qb_engine, SchedulerConfig.scheduler_reserve_full_isl = True in
work_2026-10-23/research/c4_verify/raw/v0271/vllm_config_scheduler.py line 130) or el2's first-chunk gate.

Test: a 10 s row with Waiting > 0, prompt 0 in the row and the next 8 rows (no prefill completes, so none is running
hidden either), and free blocks >= 2 + 9 (one 2,048-token chunk + 9 GDN blocks, the first-chunk gate) is a row in
which el2's rule would have admitted the head of the queue and started a prefill. Under the full-sequence gate such
rows are expected whenever the head is a long request (stage 2, ~70K = 44 + 9 blocks, or a preempted one).
Also reports the free blocks in those rows against the full-sequence need of a ~70K stage-2 request.
"""
import re, statistics as st

LOG = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"
NB = 908
LR = re.compile(r"(\d\d):(\d\d):(\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg "
                r"generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache "
                r"usage: ([\d.]+)%")
rows = []
for l in open(LOG, encoding="utf-8", errors="ignore"):
    m = LR.search(l)
    if m:
        h, mi, s = map(int, m.groups()[:3])
        rows.append((h * 3600 + mi * 60 + s, *map(float, m.groups()[3:])))
t0 = rows[0][0]
hits = []
for i in range(len(rows) - 8):
    t, P, G, R, W, KV = rows[i]
    free = NB * (1 - KV / 100)
    if W > 0 and R >= 9 and all(rows[j][1] == 0 for j in range(i, i + 9)) and free >= 11:
        hits.append((t - t0, R, W, KV, free, G))
print(f"rows {len(rows)}; rows with Waiting > 0: {sum(1 for r in rows if r[4] > 0)}")
print(f"rows where el2's first-chunk gate admits but no prefill starts or completes for >= 90 s: {len(hits)}")
if hits:
    print(f"   free blocks in those rows: median {st.median(h[4] for h in hits):.0f}, max {max(h[4] for h in hits):.0f} "
          f"(first-chunk gate needs 11; a ~70K stage-2 needs ~53); gen tok/s median {st.median(h[5] for h in hits):.0f}")
    runs, cur = [], [hits[0]]
    for h in hits[1:]:
        if h[0] - cur[-1][0] <= 10.5:
            cur.append(h)
        else:
            runs.append(cur)
            cur = [h]
    runs.append(cur)
    print(f"   contiguous stretches: {len(runs)}; longest {max(len(r) for r in runs) * 10} s; listing those >= 40 s:")
    for r in runs:
        if len(r) >= 4:
            print(f"     t {r[0][0] / 60:6.1f}-{r[-1][0] / 60:6.1f} min  R {r[0][1]:.0f}-{r[-1][1]:.0f}  W {r[0][2]:.0f}  "
                  f"KV {min(x[3] for x in r):.1f}-{max(x[3] for x in r):.1f}%  free {min(x[4] for x in r):.0f}-"
                  f"{max(x[4] for x in r):.0f} blocks  gen {st.median(x[5] for x in r):.0f} tok/s")
