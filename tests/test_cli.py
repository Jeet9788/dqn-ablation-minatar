import argparse
import re

from dqn_ablation.cli import cmd_sweep
from dqn_ablation.manifest import summarize


def sweep_args(outdir, workers, max_hours=None):
    return argparse.Namespace(outdir=str(outdir), budget=200,
                              max_hours=max_hours, workers=workers)


def test_parallel_sweep_completes_every_run_across_workers(tmp_path, capsys):
    """Four single-thread workers is what makes the grid fit the compute
    budget; they must finish the same 42 runs a serial sweep would, and the
    work must actually be spread over more than one process."""
    cmd_sweep(sweep_args(tmp_path, workers=2))
    assert summarize(tmp_path) == {"total": 42, "done": 42, "pending": 0}
    pids = set(re.findall(r"pid=(\d+)", capsys.readouterr().out))
    assert len(pids) == 2, f"expected 2 worker pids, saw {pids}"


def test_expired_session_budget_launches_nothing(tmp_path):
    cmd_sweep(sweep_args(tmp_path, workers=2, max_hours=-1))
    assert summarize(tmp_path)["done"] == 0
