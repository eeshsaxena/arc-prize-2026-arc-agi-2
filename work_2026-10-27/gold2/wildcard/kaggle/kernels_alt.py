"""Read-only: list public notebooks mentioning alternative models (with 429 backoff)."""
import subprocess, time, sys, pathlib
out = pathlib.Path(sys.argv[1])
jobs = [["--competition", "arc-prize-2026-arc-agi-2", "--search", "deepseek"],
        ["--search", "dsv4"], ["--search", "deepseek-v4-flash"], ["--search", "reap-150b"],
        ["--competition", "arc-prize-2026-arc-agi-2", "--search", "glm"]]
for j in jobs:
    for attempt in range(4):
        r = subprocess.run(["kaggle", "kernels", "list", "--page-size", "40", "--sort-by", "scoreDescending"] + j,
                           capture_output=True, text=True, timeout=90)
        txt = r.stdout + r.stderr
        if "429" not in txt:
            break
        time.sleep(30 * (attempt + 1))
    name = "_".join(x.strip("-").replace("-", "") for x in j[1::2])[:60]
    (out / f"kernels_{name}.txt").write_text(txt, encoding="utf-8")
    print("==", j); print("\n".join(l for l in txt.splitlines()[:25] if "outdated" not in l))
    time.sleep(8)
