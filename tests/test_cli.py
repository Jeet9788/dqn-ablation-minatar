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


def test_sweep_restricted_to_one_seed_runs_only_that_seed(tmp_path):
    """Splitting the grid across machines (laptop seed 1, Kaggle seeds 2-3)
    needs each machine to touch only its own runs."""
    from dqn_ablation.manifest import all_runs, is_done
    args = sweep_args(tmp_path, workers=1)
    args.seeds = [1]
    cmd_sweep(args)
    done = [s for s in all_runs() if is_done(tmp_path, s)]
    assert len(done) == 14
    assert {s.seed for s in done} == {1}


def test_one_crashing_run_does_not_stop_the_rest(tmp_path, capsys):
    """A run that raises (here: a corrupt checkpoint) is reported and the
    sweep carries on with every other run, then exits non-zero so the
    failure is not missed."""
    import pytest
    from dqn_ablation.manifest import all_runs, is_done
    from dqn_ablation.train import run_id
    bad = tmp_path / run_id("base", "breakout", 1)
    bad.mkdir(parents=True)
    (bad / "checkpoint.pt").write_bytes(b"not a checkpoint")
    args = sweep_args(tmp_path, workers=1)
    args.seeds = [1]
    with pytest.raises(SystemExit) as exc:
        cmd_sweep(args)
    assert exc.value.code == 1
    done = [s for s in all_runs() if is_done(tmp_path, s)]
    assert len(done) == 13
    assert "FAILED base breakout seed1" in capsys.readouterr().out
