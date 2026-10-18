"""Carry run folders between sessions without corrupting them.

Two copies of one run (say, outputs of two Kaggle sessions) must never be
merged: that can pair an older log with a newer checkpoint, and the run
then resumes past rows that are gone for good. Each run is copied whole,
and only when the incoming copy is further along.
"""
from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path


def _is_run_dir(path: Path) -> bool:
    parts = path.name.split("__")
    return path.is_dir() and len(parts) == 3 and parts[2].startswith("seed")


def run_progress(run_dir: Path) -> float:
    """How far a run got: infinity once finished, else the step its
    checkpoint holds, else the last step its log reached."""
    run_dir = Path(run_dir)
    if (run_dir / "DONE").exists():
        return math.inf
    progress_file = run_dir / "progress.txt"
    if progress_file.exists():
        return int(progress_file.read_text().strip())
    log = run_dir / "log.csv"
    if log.exists():
        with open(log, newline="") as f:
            steps = [int(r["step"]) for r in csv.DictReader(f)]
        if steps:
            return steps[-1]
    return 0


def restore_runs(src: Path, dst: Path) -> dict[str, int]:
    """Copy each run folder in `src` into `dst` when it is further along
    than the copy already there. Returns how many were copied and kept."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    counts = {"copied": 0, "kept": 0}
    for run_dir in sorted(p for p in src.iterdir() if _is_run_dir(p)):
        target = dst / run_dir.name
        if target.exists() and run_progress(target) >= run_progress(run_dir):
            counts["kept"] += 1
            continue
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(run_dir, target)
        counts["copied"] += 1
    return counts
