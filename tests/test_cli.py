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


def test_report_writes_every_figure_and_table(tmp_path):
    import csv
    from dqn_ablation.cli import cmd_report
    from dqn_ablation.config import CONFIGS
    from dqn_ablation.train import CSV_COLUMNS, run_id
    runs = tmp_path / "runs"
    for name in CONFIGS:
        for game in ("breakout", "space_invaders"):
            for seed in (1, 2):
                d = runs / run_id(name, game, seed)
                d.mkdir(parents=True)
                with open(d / "log.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                    w.writeheader()
                    for i in range(1, 6):
                        w.writerow({"step": i * 100, "eval_return": i + seed,
                                    "loss": 0.1, "epsilon": 0.1, "elapsed_seconds": i})
                (d / "DONE").write_text("ok\n")
    figs = tmp_path / "figures"
    cmd_report(argparse.Namespace(outdir=str(runs), figdir=str(figs)))
    for name in ("curves_breakout.png", "curves_space_invaders.png",
                 "deltas.png", "results.md"):
        assert (figs / name).stat().st_size > 0, name
