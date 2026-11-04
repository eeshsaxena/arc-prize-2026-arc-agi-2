"""engine-layout EL7: startup minutes (cold vs warm compile cache, from our Kaggle logs) and the tokens -> public-LB
conversion used for every lever. Read-only inputs; numbers copied from the cited files are re-derived where possible."""
import re, datetime as dt
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
def span(path):
    L = open(B + path, errors="ignore").read().splitlines()
    ts = lambda l: dt.datetime.strptime("2026-" + re.search(r"\d\d-\d\d \d\d:\d\d:\d\d", l).group(0), "%Y-%m-%d %H:%M:%S")
    first = next(l for l in L if re.search(r"\d\d-\d\d \d\d:\d\d:\d\d", l))
    up = next((l for l in L if "Starting vLLM server" in l), None)
    eng = next((re.search(r"took ([0-9.]+) s \(compilation: ([0-9.]+) s\)", l) for l in L if "init engine" in l), None)
    return ((ts(up) - ts(first)).total_seconds() / 60 if up else None), eng.groups() if eng else None
cold, warm = [], []
for p in ["work_2026-10-23/v4b_v%d_commit/vllm_server.log" % v for v in (4, 5, 6, 7)] + \
         ["work_2026-10-27/exp_f_kaggle/out/expf/server_A_untuned.log", "work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log",
          "work_2026-10-27/exp_f_kaggle/out/expf/server_A3_tuned.log", "work_2026-10-27/exp_f_kaggle/out/expf/server_A_untuned_2.log"]:
    m, e = span(p)
    print(f"{p:62s} server start->ready {m if m is None else round(m, 2)} min; init engine {e}")
    if m and e:
        (warm if float(e[1]) < 20 else cold).append(m)
c, w = sum(cold) / len(cold), sum(warm) / len(warm)
print(f"cold mean {c:.2f} min (n={len(cold)}), warm-cache mean {w:.2f} min (n={len(warm)}) -> saving {c - w:.2f} min")
QWEN_MIN = 720 - 420 - 12 - 2      # T_SWITCH 420, deadline sweep 12 min before the end, ~2 min merge/writes
eng = QWEN_MIN - c
print(f"Qwen engine minutes per run ~{eng:.0f}; warm cache adds {c - w:.1f} min = {(c - w) / eng:+.1%} tokens")
# conversion: +10% Qwen tokens = 0.55M run tokens (5.5M/run) = 0.275M per half
lam = (2.3, 4.5)      # blank-tier marginal solves per 1M tokens (ENDGAME_ADDENDUM_R2 3.1, abort_cv)
pts_per_solve = 0.31  # bm conversion used in ENDGAME_ADDENDUM_R2 3.1
lo, hi = 0.275 * lam[0] * pts_per_solve, 0.275 * lam[1] * pts_per_solve
bm9 = (0.792 * 0.55 * 0.6, 0.998 * 0.55 * 0.6)   # bm9 T420 blank/unreached pts per 1M run tokens x 0.55M x 0.6 realism (q 10.67 model vs ~6.4 observed)
print(f"+10% Qwen tokens -> +{lo:.2f}..+{hi:.2f} pts (lambda route); +{bm9[0]:.2f}..+{bm9[1]:.2f} (bm9 route); central ~0.28")
for name, g_lo, g_hi in (("attention spec-3D patch", 7, 15), ("warm compile cache", 1.6, 1.8), ("NCCL env (if a variant wins)", 0, 7)):
    print(f"  {name:30s} +{g_lo}%..+{g_hi}% tokens -> +{g_lo / 10 * lo:.2f}..+{g_hi / 10 * hi:.2f} pts")
