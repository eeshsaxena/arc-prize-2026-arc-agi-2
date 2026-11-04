"""Convert the per-task ARC-AGI-2 JSONs into the Kaggle 'combined' layout that
the TRM dataset builder (reference/TRM/dataset/build_arc_dataset.py) expects:

    kaggle/combined/arc-agi_training2_challenges.json
    kaggle/combined/arc-agi_training2_solutions.json
    kaggle/combined/arc-agi_evaluation2_challenges.json
    kaggle/combined/arc-agi_evaluation2_solutions.json

challenges: {task_id: {"train": [{input, output}], "test": [{input}]}}
solutions:  {task_id: [output_grid, ...]}   (one per test example)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data-arc-agi-2" / "data"
DST = ROOT / "kaggle" / "combined"
DST.mkdir(parents=True, exist_ok=True)

MAP = {"training": "training2", "evaluation": "evaluation2"}

for src_split, subset in MAP.items():
    challenges, solutions = {}, {}
    for p in sorted((SRC / src_split).glob("*.json")):
        d = json.loads(p.read_text())
        tid = p.stem
        challenges[tid] = {
            "train": d["train"],
            "test": [{"input": t["input"]} for t in d["test"]],
        }
        solutions[tid] = [t["output"] for t in d["test"]]
    (DST / f"arc-agi_{subset}_challenges.json").write_text(json.dumps(challenges))
    (DST / f"arc-agi_{subset}_solutions.json").write_text(json.dumps(solutions))
    print(f"{subset}: {len(challenges)} tasks -> {DST}")
