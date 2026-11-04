"""Run the current solver set over a split and print the honest score.

Usage:
    python run_baseline.py            # evaluation split (120 public eval tasks)
    python run_baseline.py training   # 1000 training tasks
"""
import sys
from arc import load_split, evaluate, list_solvers

split = sys.argv[1] if len(sys.argv) > 1 else "evaluation"
tasks = load_split(split)
print(f"loaded {len(tasks)} tasks from '{split}'")
print(f"registered solvers: {len(list_solvers())}")
evaluate(tasks, per_task_budget_s=30.0)
