import torch

from dqn_ablation.config import CONFIGS, AblationConfig
from dqn_ablation.restore import restore_runs, run_progress
from dqn_ablation.train import run_id, train

NAME = run_id("base", "breakout", 1)


def make_run(root, *, done=False, progress=None, csv_steps=(), extra=None):
    d = root / NAME
    d.mkdir(parents=True, exist_ok=True)
    lines = ["step,eval_return,loss,epsilon,elapsed_seconds"]
    lines += [f"{s},1.0,0.1,0.5,1.0" for s in csv_steps]
    (d / "log.csv").write_text("\n".join(lines) + "\n")
    if progress is not None:
        (d / "progress.txt").write_text(f"{progress}\n")
    if done:
        (d / "DONE").write_text("ok\n")
    if extra:
        (d / extra).write_text("x")
    return d


def test_progress_ranks_done_above_any_step(tmp_path):
    assert run_progress(make_run(tmp_path / "a", done=True, csv_steps=[10])) > \
        run_progress(make_run(tmp_path / "b", progress=490_000))


def test_progress_prefers_checkpoint_step_over_last_logged_step(tmp_path):
    d = make_run(tmp_path, progress=73_000, csv_steps=[60_000, 70_000])
    assert run_progress(d) == 73_000


def test_progress_falls_back_to_last_logged_step(tmp_path):
    assert run_progress(make_run(tmp_path, csv_steps=[10_000, 20_000])) == 20_000


def test_new_run_is_copied(tmp_path):
    make_run(tmp_path / "src", progress=50_000)
    counts = restore_runs(tmp_path / "src", tmp_path / "dst")
    assert (tmp_path / "dst" / NAME / "progress.txt").exists()
    assert counts == {"copied": 1, "kept": 0}


def test_older_copy_never_replaces_a_newer_one(tmp_path):
    make_run(tmp_path / "src", progress=40_000, csv_steps=[40_000])
    make_run(tmp_path / "dst", progress=100_000, csv_steps=[100_000])
    counts = restore_runs(tmp_path / "src", tmp_path / "dst")
    assert (tmp_path / "dst" / NAME / "progress.txt").read_text().strip() == "100000"
    assert counts == {"copied": 0, "kept": 1}


def test_newer_copy_replaces_the_folder_whole_without_merging(tmp_path):
    """Final review, Important #4: merging two copies of one run can pair an
    old log with a newer checkpoint and lose rows for good."""
    make_run(tmp_path / "src", progress=100_000, csv_steps=[100_000])
    make_run(tmp_path / "dst", progress=40_000, csv_steps=[40_000], extra="stale.bin")
    restore_runs(tmp_path / "src", tmp_path / "dst")
    d = tmp_path / "dst" / NAME
    assert (d / "progress.txt").read_text().strip() == "100000"
    assert not (d / "stale.bin").exists()


def test_finished_run_is_never_overwritten(tmp_path):
    make_run(tmp_path / "src", progress=499_000)
    make_run(tmp_path / "dst", done=True, csv_steps=[500_000])
    restore_runs(tmp_path / "src", tmp_path / "dst")
    assert (tmp_path / "dst" / NAME / "DONE").exists()


def test_folders_that_are_not_runs_are_ignored(tmp_path):
    (tmp_path / "src" / "figures").mkdir(parents=True)
    (tmp_path / "src" / "notes.txt").write_text("hi")
    assert restore_runs(tmp_path / "src", tmp_path / "dst") == {"copied": 0, "kept": 0}


def test_training_records_its_checkpoint_step(tmp_path):
    cfg = AblationConfig(name="base", buffer_capacity=2_000, learn_start=100,
                         target_sync=50, eval_every=250, eval_episodes=1,
                         checkpoint_every=500, eps_decay_steps=500)
    train(cfg, "breakout", 1, budget=1000, outdir=tmp_path,
          device=torch.device("cpu"), session_limit=370)
    assert run_progress(tmp_path / NAME) == 370
