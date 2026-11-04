"""Read-only: kaggle models list --search for alternative open models (with backoff on 429)."""
import subprocess, time, sys, pathlib
out = pathlib.Path(sys.argv[1])
qs = ["deepseek-v4", "glm-5.3", "dots3", "inkling", "muse-spark"]
for q in qs:
    for attempt in range(4):
        r = subprocess.run(["kaggle", "models", "list", "--search", q, "--page-size", "20"], capture_output=True, text=True, timeout=90)
        txt = r.stdout + r.stderr
        if "429" not in txt:
            break
        time.sleep(30 * (attempt + 1))
    (out / f"models_{q.replace('.', '_')}.txt").write_text(txt, encoding="utf-8")
    print("==", q); print("\n".join(txt.splitlines()[:14]))
    time.sleep(10)
