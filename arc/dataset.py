"""Load ARC-AGI-2 tasks from the official public data layout."""
from __future__ import annotations
import json
from pathlib import Path
from dataclasses import dataclass
from .grid import to_grid, Grid

DATA_ROOT = Path(__file__).resolve().parent.parent / "data-arc-agi-2" / "data"


@dataclass
class Task:
    task_id: str
    train: list[tuple[Grid, Grid]]      # (input, output) pairs
    test: list[tuple[Grid, Grid | None]]  # (input, output-or-None)

    @property
    def n_test(self) -> int:
        return len(self.test)


def load_task(path: Path) -> Task:
    d = json.loads(Path(path).read_text())
    train = [(to_grid(p["input"]), to_grid(p["output"])) for p in d["train"]]
    test = [(to_grid(p["input"]), to_grid(p["output"]) if "output" in p else None)
            for p in d["test"]]
    return Task(task_id=Path(path).stem, train=train, test=test)


def load_split(split: str = "evaluation", root: Path = DATA_ROOT) -> list[Task]:
    folder = root / split
    return [load_task(p) for p in sorted(folder.glob("*.json"))]
