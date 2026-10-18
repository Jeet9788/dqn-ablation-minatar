from dqn_ablation.config import CONFIGS
from dqn_ablation.manifest import GAMES, SEEDS, all_runs, pending_runs, summarize
from dqn_ablation.train import run_id


def test_forty_two_runs():
    assert len(all_runs()) == 42


def test_runs_are_unique():
    runs = all_runs()
    assert len({(r.config_name, r.game, r.seed) for r in runs}) == 42


def test_covers_every_config_game_seed_combination():
    runs = {(r.config_name, r.game, r.seed) for r in all_runs()}
    for name in CONFIGS:
        for game in GAMES:
            for seed in SEEDS:
                assert (name, game, seed) in runs


def test_ordering_is_seed_major():
    """A partial sweep should finish all configs at seed 1 before touching
    seed 2, so an incomplete grid still has full coverage at one seed."""
    runs = all_runs()
    assert all(r.seed == 1 for r in runs[:14])
    assert all(r.seed == 2 for r in runs[14:28])


def test_all_runs_pending_when_outdir_empty(tmp_path):
    assert len(pending_runs(tmp_path)) == 42


def test_all_runs_pending_when_outdir_missing(tmp_path):
    assert len(pending_runs(tmp_path / "does_not_exist")) == 42


def test_done_marker_removes_run_from_pending(tmp_path):
    target = all_runs()[0]
    d = tmp_path / run_id(target.config_name, target.game, target.seed)
    d.mkdir(parents=True)
    (d / "DONE").write_text("ok\n")
    pending = pending_runs(tmp_path)
    assert len(pending) == 41
    assert target not in pending


def test_summarize_counts(tmp_path):
    target = all_runs()[0]
    d = tmp_path / run_id(target.config_name, target.game, target.seed)
    d.mkdir(parents=True)
    (d / "DONE").write_text("ok\n")
    assert summarize(tmp_path) == {"total": 42, "done": 1, "pending": 41}


def test_checkpoint_without_done_marker_stays_pending(tmp_path):
    """A half-finished run must be resumed, not skipped."""
    target = all_runs()[0]
    d = tmp_path / run_id(target.config_name, target.game, target.seed)
    d.mkdir(parents=True)
    (d / "checkpoint.pt").write_bytes(b"x")
    assert target in pending_runs(tmp_path)
