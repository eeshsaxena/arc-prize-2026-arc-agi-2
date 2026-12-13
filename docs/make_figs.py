"""Figures for the ARC Prize 2026 solution write-up (cover, results, cap curve, throughput)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
BLUE, AMBER, SLATE = "#2563eb", "#d97706", "#94a3b8"
BG = "#ffffff"

fams = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Segoe UI", "Inter", "Helvetica Neue", "Arial") if f in fams), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT, "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "figure.facecolor": BG, "axes.facecolor": BG,
    "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False,
})


def title(fig, main, sub, y=0.95):
    fig.text(0.055, y, main, fontsize=17, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.055, y - 0.075, sub, fontsize=11, color=MUTED, ha="left", va="top")


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("wrote", p)


# ---------------------------------------------------------------- 1. cover: the 12-hour pipeline
fig = plt.figure(figsize=(12, 6.3))
title(fig, "NVARC first, Qwen3.8-27B on the outputs NVARC doubts",
      "ARC Prize 2026 (ARC-AGI-2)  ·  one offline 12-hour run on 4× NVIDIA L4  ·  166th of 3,543 on the private "
      "leaderboard", y=0.93)
ax = fig.add_axes([0.055, 0.24, 0.89, 0.5])
ax.set_xlim(0, 720)
ax.set_ylim(0, 3.2)
ax.axis("off")


def seg(x0, x1, y, h, color, label, sub=None, tc="white", size=13, weight="bold"):
    ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, h, boxstyle="round,pad=0,rounding_size=6",
                                linewidth=0, facecolor=color, mutation_aspect=0.02))
    cx = (x0 + x1) / 2
    ax.text(cx, y + h * (0.7 if sub else 0.5), label, ha="center", va="center", color=tc, fontsize=size,
            fontweight=weight)
    if sub:
        ax.text(cx, y + h * 0.33, sub, ha="center", va="center", color=tc, fontsize=10.5, linespacing=1.5)


seg(0, 418, 1.55, 1.25, BLUE, "Stage 1 · NVARC  (420 min)",
    "Qwen3-4B grid model · per-task LoRA test-time training\nDFS decoding · augmentation voting")
seg(422, 432, 1.55, 1.25, SLATE, "")
seg(436, 700, 1.55, 1.25, AMBER, "Stage 2 · Qwen3.8-27B-FP8",
    "re-solves outputs with fewer than 3 NVARC votes\n60K-token thinking, then a forced answer")
seg(704, 720, 1.55, 1.25, INK, "")
ax.text(427, 2.88, "vLLM\nstart", ha="center", va="bottom", fontsize=9, color=MUTED)
ax.text(712, 2.88, "merge", ha="center", va="bottom", fontsize=9, color=MUTED)
seg(0, 418, 1.0, 0.36, "#dbeafe", "in parallel: offline Python 3.12 + vLLM environment, model copied to local disk",
    tc=BLUE, size=10.5, weight="normal")
ax.text(0, 0.45, "0 h", ha="left", va="center", color=MUTED, fontsize=10)
ax.text(420, 0.45, "7 h", ha="center", va="center", color=MUTED, fontsize=10)
ax.text(720, 0.45, "12 h", ha="right", va="center", color=MUTED, fontsize=10)
ax.plot([0, 720], [0.68, 0.68], color=GRID, lw=1.2)
for x in (0, 420, 720):
    ax.plot([x, x], [0.62, 0.74], color=SLATE, lw=1.2)
fig.text(0.055, 0.13, "Merge rule:", fontsize=11.5, fontweight="bold", color=INK)
fig.text(0.145, 0.13, "NVARC keeps attempt 1 and Qwen fills attempt 2. Where NVARC had no candidate, Qwen's answer "
         "becomes attempt 1.", fontsize=11.5, color=INK)
fig.text(0.055, 0.07, "github.com/eeshsaxena/arc-prize-2026-arc-agi-2", fontsize=10.5, color=MUTED)
save(fig, "cover_pipeline.png")

# ---------------------------------------------------------------- 2. results: public vs private
subs = [("v2", "Sep 12", 30.14, 22.92), ("v3", "Oct 7", 28.06, 22.08), ("hybrid v3", "Oct 8", 31.53, 25.14),
        ("v5", "Oct 23", 34.44, 28.75), ("v7", "Oct 24", 34.72, 28.06), ("v7, 2nd run", "Oct 26", 34.86, 24.72),
        ("v7.3", "Oct 31", 33.19, 26.81), ("v7.3p", "Nov 1", 34.03, 25.97)]
fig = plt.figure(figsize=(12, 6.3))
title(fig, "Every entry lost between 5.7 and 10.1 points from public to private",
      "Public and private leaderboard score of each scored submission, in submission order")
ax = fig.add_axes([0.07, 0.15, 0.9, 0.62])
xs = range(len(subs))
for i, (_, _, pub, prv) in enumerate(subs):
    ax.plot([i, i], [prv, pub], color=GRID, lw=3, zorder=1, solid_capstyle="round")
ax.scatter(xs, [s[2] for s in subs], s=110, color=BLUE, zorder=3, label="Public")
ax.scatter(xs, [s[3] for s in subs], s=110, color=AMBER, zorder=3, label="Private")
for i, (_, _, pub, prv) in enumerate(subs):
    ax.text(i + 0.13, pub, f"{pub:.2f}", va="center", fontsize=9.5, color=BLUE)
    ax.text(i + 0.13, prv, f"{prv:.2f}", va="center", fontsize=9.5, color=AMBER)
fin = 4
ax.scatter([fin], [subs[fin][3]], s=330, facecolors="none", edgecolors=INK, linewidths=1.6, zorder=4)
ax.annotate("final score: 28.06\n166th of 3,543", xy=(fin, subs[fin][3]), xytext=(fin - 0.35, 20.6),
            fontsize=10, color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=1))
ax.set_xticks(list(xs))
ax.set_xticklabels([f"{n}\n{d}" for n, d, _, _ in subs], fontsize=10, color=INK)
ax.set_ylim(18, 37)
ax.set_xlim(-0.5, len(subs) - 0.3)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_ylabel("Score (% of tasks)", color=MUTED)
ax.legend(loc="upper left", frameon=False, fontsize=10.5, ncol=2)
save(fig, "results_public_private.png")

# ---------------------------------------------------------------- 3. thinking-cap curve
caps = [24, 32, 40, 48, 55, 60]
rate = [12.5, 19, 19, 25, 26, 31]
fig = plt.figure(figsize=(12, 6.3))
title(fig, "Longer thinking kept paying off, up to the context limit",
      "Qwen3.8-27B solve rate on 48 eval2 outputs NVARC failed. The same traces are replayed, cut at each cap, "
      "then forced to answer")
ax = fig.add_axes([0.07, 0.13, 0.88, 0.64])
ax.plot(caps, rate, color=BLUE, lw=2.6, marker="o", ms=8, zorder=3)
for c, r in zip(caps, rate):
    ax.text(c - (0.9 if c == 60 else 0), r + 1.3, f"{r:g}%", ha="center", fontsize=10.5, color=INK,
            backgroundcolor=BG)
ax.axvline(45, color=SLATE, lw=1, ls="--")
ax.text(45.4, 4.5, "hybrid v3 cap (45K)", fontsize=9.5, color=MUTED)
ax.axvline(60, color=AMBER, lw=1, ls="--")
ax.text(59.6, 4.5, "v5 cap (60K)", fontsize=9.5, color=AMBER, ha="right")
ax.set_xlim(21, 63)
ax.set_ylim(0, 37)
ax.set_xticks(caps)
ax.set_xticklabels([f"{c}K" for c in caps])
ax.set_xlabel("Thinking cap (tokens)", color=MUTED)
ax.set_ylabel("Outputs solved", color=MUTED)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
save(fig, "thinking_cap_curve.png")

# ---------------------------------------------------------------- 4. throughput
rows = [("Our stage 2: Qwen3.8-27B-FP8,\nstock vLLM 0.27.1 + MTP", 340, BLUE, "≈ 340"),
        ("4th place: compressed Qwen3.8-Flash-Next,\nmodified vLLM", 1100, SLATE, "1,087–1,120"),
        ("1st private: compressed Qwen3.8-Flash-Next,\nmodified SGLang", 1240, SLATE, "≈ 1,240")]
fig = plt.figure(figsize=(12, 5.2))
title(fig, "The top teams generated 3 to 4 times more tokens per second",
      "Generation throughput on Kaggle's 4× L4, as each team reported it. More tokens meant more tasks solved.",
      y=0.92)
ax = fig.add_axes([0.33, 0.12, 0.6, 0.6])
ys = list(range(len(rows)))[::-1]
for y, (lab, v, c, txt) in zip(ys, rows):
    ax.barh(y, v, color=c, height=0.55)
    ax.text(v + 20, y, txt + " tok/s", va="center", fontsize=11, color=INK)
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows], fontsize=10.5, color=INK)
ax.set_xlim(0, 1500)
ax.xaxis.set_visible(False)
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
save(fig, "throughput_comparison.png")
