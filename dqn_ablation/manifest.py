"""The 42-run grid and its completion state.

State lives in the filesystem rather than a database: a run is done when its
DONE marker exists. That survives a session being killed, and it means a new
Kaggle session can work out what is left without coordination.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from .config import CONFIGS
from .train import run_id

GAMES: tuple[str, ...] = ("breakout", "space_invaders")
SEEDS: tuple[int, ...] = (1, 2, 3)


class RunSpec(NamedTuple):
    config_name: str
    game: str
    seed: int


def all_runs() -> list[RunSpec]:
    # Seed-major so that an interrupted sweep still has every config covered
    # at seed 1, which is enough for a preliminary figure.
    return [
        RunSpec(name, game, seed)
        for seed in SEEDS
        for game in GAMES
        for name in CONFIGS
    ]


def is_done(outdir: Path, spec: RunSpec) -> bool:
    marker = Path(outdir) / run_id(spec.config_name, spec.game, spec.seed) / "DONE"
    return marker.exists()


def pending_runs(outdir: Path) -> list[RunSpec]:
    return [spec for spec in all_runs() if not is_done(outdir, spec)]


def summarize(outdir: Path) -> dict[str, int]:
    runs = all_runs()
    done = sum(1 for spec in runs if is_done(outdir, spec))
    return {"total": len(runs), "done": done, "pending": len(runs) - done}
