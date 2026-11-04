"""verify (expp-real-cap-readout): EXP-T Kaggle server log (real caps 61,440/6,144, C=24, 908-block pool) timeline:
when do the first forced-commit re-prefills arrive after a cold start? (prompt-throughput bursts >= 3,000 tok/s
after the initial wave), KV usage and running/waiting, generation tok/s by 10-min bin. Read-only input."""
import re, datetime as dt
L = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"
rows = []
for l in open(L, encoding="utf-8", errors="replace"):
    m = re.search(r"(\d\d-\d\d \d\d:\d\d:\d\d) \[loggers.*?prompt throughput: ([\d.]+).*?generation throughput: ([\d.]+)"
                  r".*?Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%", l)
    if m:
        t = dt.datetime.strptime("2026-" + m.group(1), "%Y-%m-%d %H:%M:%S")
        rows.append((t, float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)), float(m.group(6))))
t0 = next(r[0] for r in rows if r[1] > 0)          # first prefill = client start
mins = lambda r: (r[0] - t0).total_seconds() / 60
print(f"rows {len(rows)}; client start {t0}; span {mins(rows[-1]):.0f} min")
first_wave_done = next(mins(r) for r in rows if r[3] == 24 and r[4] == 0)
print(f"all 24 admitted by {first_wave_done:.1f} min")
bursts = [(mins(r), r[1]) for r in rows if mins(r) > 10 and r[1] >= 3000]
print(f"prompt bursts >=3000 tok/s after 10 min: n {len(bursts)}; first at {bursts[0][0]:.1f} min" if bursts else "no bursts")
print("  first 8:", [(round(a, 1), round(b)) for a, b in bursts[:8]])
small = [(mins(r), r[1]) for r in rows if mins(r) > 10 and 0 < r[1] < 3000]
print(f"small prompt events (new stage-1 prompts after a natural finish) after 10 min: n {len(small)}; first at {small[0][0]:.1f} min" if small else "none")
kvb = [r for r in rows if r[4] > 0 and mins(r) > 10]
print(f"KV-bound rows (waiting>0 after 10 min): {len(kvb)} of {len(rows)} = {len(kvb) / len(rows):.0%}; first at {mins(kvb[0]):.1f} min, last at {mins(kvb[-1]):.1f}")
print("10-min bins: min  gen tok/s  prompt tok/s  KV%max  run/wait(mean)")
for b in range(0, int(mins(rows[-1])) + 1, 10):
    R = [r for r in rows if b <= mins(r) < b + 10]
    if not R: continue
    print(f"  {b:4d}  {sum(r[2] for r in R) / len(R):7.1f}  {sum(r[1] for r in R) / len(R):8.1f}  {max(r[5] for r in R):5.1f}  "
          f"{sum(r[3] for r in R) / len(R):4.1f}/{sum(r[4] for r in R) / len(R):3.1f}")
for W in (50, 60, 90, 120):
    R = [r for r in rows if mins(r) < W]
    pb = sum(r[1] for r in R if r[1] >= 3000 and mins(r) > 10) * 10
    print(f"cold window 0-{W} min: re-prefill-like burst tokens {pb / 1e3:.0f}K ({pb / 69000:.1f} x 69K commits); "
          f"gen {sum(r[2] for r in R) * 10 / 1e6:.2f}M")
