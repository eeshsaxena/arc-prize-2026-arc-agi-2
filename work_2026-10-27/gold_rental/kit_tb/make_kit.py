"""Stage the G-TB1 rental kit in this directory, so /workspace/kit_tb on the box is a plain copy of it:
  - bench_tb.py, thinking_budget_state_patched.py   <- work_2026-10-27/forge/outside-in/
  - qwen_phase.py                                     <- work_2026-10-27/v7_snapshot/ (version 7's prompt and commit)
  - ev2_ch.json, ev2_sol.json                         <- work_2026-10-27/gold_rental/kit/
  - g2c_keys.json  = the 48 output keys of gold_rental/kit/g2c_traces.jsonl (the 6.5 MB traces are not needed)
  - MANIFEST.sha256 over every kit file (run_tb1.sh checks it with sha256sum -c before anything runs)
  python make_kit.py
"""
import hashlib, json, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.normpath(os.path.join(HERE, "..", ".."))
COPY = {"bench_tb.py": os.path.join(W27, "forge", "outside-in", "bench_tb.py"),
        "thinking_budget_state_patched.py": os.path.join(W27, "forge", "outside-in", "thinking_budget_state_patched.py"),
        "qwen_phase.py": os.path.join(W27, "v7_snapshot", "qwen_phase.py"),
        "ev2_ch.json": os.path.join(W27, "gold_rental", "kit", "ev2_ch.json"),
        "ev2_sol.json": os.path.join(W27, "gold_rental", "kit", "ev2_sol.json")}
for name, src in COPY.items():
    shutil.copyfile(src, os.path.join(HERE, name))
keys = [json.loads(line)["key"] for line in open(os.path.join(W27, "gold_rental", "kit", "g2c_traces.jsonl"))
        if line.strip()]
assert len(keys) == 48 and len(set(keys)) == 48
json.dump(keys, open(os.path.join(HERE, "g2c_keys.json"), "w"))
KIT = ["run_tb1.sh", "tb1_bench.py", "tb1_score.py", "g2c_keys.json"] + list(COPY)
with open(os.path.join(HERE, "MANIFEST.sha256"), "w", newline="\n") as f:
    for name in KIT:
        f.write(f"{hashlib.sha256(open(os.path.join(HERE, name), 'rb').read()).hexdigest()}  {name}\n")
print("kit staged:", ", ".join(KIT), "+ MANIFEST.sha256")
