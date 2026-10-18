import csv

import numpy as np
import torch
from dqn_ablation.agent import DQNAgent
from dqn_ablation.config import CONFIGS, AblationConfig
from dqn_ablation.envs import MinAtarEnv
from dqn_ablation.evaluate import evaluate
from dqn_ablation.train import run_id, train

DEVICE = torch.device("cpu")


def tiny(name="base", **kw):
    """A config small enough to train in seconds."""
    base = CONFIGS[name]
    return AblationConfig(
        name=base.name, double=base.double, dueling=base.dueling,
        per=base.per, nstep=base.nstep, noisy=base.noisy,
        buffer_capacity=2_000, learn_start=100, target_sync=50,
        eval_every=250, eval_episodes=2, checkpoint_every=500,
        eps_decay_steps=500, **kw,
    )


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_run_id_format():
    assert run_id("base", "breakout", 1) == "base__breakout__seed1"


# --- evaluate --------------------------------------------------------------

def test_evaluate_restores_training_mode():
    env = MinAtarEnv("breakout", seed=1)
    agent = DQNAgent(CONFIGS["noisy"], env.obs_shape, env.num_actions,
                     DEVICE, np.random.default_rng(0))
    agent.online.train()
    evaluate(agent, "breakout", seed=5, episodes=1)
    assert agent.online.training is True


def test_evaluate_is_deterministic_for_noisy_agent():
    """Evaluation runs noisy layers at their mean weights, so two evaluations
    with the same seed and no learning in between must agree."""
    env = MinAtarEnv("breakout", seed=1)
    agent = DQNAgent(CONFIGS["noisy"], env.obs_shape, env.num_actions,
                     DEVICE, np.random.default_rng(0))
    agent.online.train()
    a = evaluate(agent, "breakout", seed=5, episodes=2)
    agent.online.reset_noise()
    b = evaluate(agent, "breakout", seed=5, episodes=2)
    assert a == b


# --- train -----------------------------------------------------------------

def test_train_writes_csv_with_expected_columns(tmp_path):
    csv_path = train(tiny(), "breakout", seed=1, budget=600,
                     outdir=tmp_path, device=DEVICE)
    rows = read_csv(csv_path)
    assert rows
    assert set(rows[0]) == {"step", "eval_return", "loss", "epsilon", "elapsed_seconds"}


def test_eval_rows_appear_at_eval_interval(tmp_path):
    csv_path = train(tiny(), "breakout", seed=1, budget=1000,
                     outdir=tmp_path, device=DEVICE)
    steps = [int(r["step"]) for r in read_csv(csv_path)]
    assert steps == [250, 500, 750, 1000]


def test_session_limit_leaves_a_checkpoint_and_no_done_marker(tmp_path):
    """An interrupted run must be resumable: checkpoint present, DONE absent."""
    train(tiny(), "breakout", seed=1, budget=1000, session_limit=500,
          outdir=tmp_path, device=DEVICE)
    run_dir = tmp_path / run_id("base", "breakout", 1)
    assert (run_dir / "checkpoint.pt").exists()
    assert not (run_dir / "DONE").exists()


def test_completed_run_is_marked_done_and_checkpoint_removed(tmp_path):
    """The CSV is the deliverable; the checkpoint is scratch space. Leaving
    42 of them behind would be gigabytes of dead weight between sessions."""
    train(tiny(), "breakout", seed=1, budget=500, outdir=tmp_path, device=DEVICE)
    run_dir = tmp_path / run_id("base", "breakout", 1)
    assert (run_dir / "DONE").exists()
    assert not (run_dir / "checkpoint.pt").exists()


def test_rerunning_a_finished_run_is_a_noop(tmp_path):
    cfg = tiny()
    path = train(cfg, "breakout", seed=1, budget=500, outdir=tmp_path, device=DEVICE)
    first = read_csv(path)
    train(cfg, "breakout", seed=1, budget=500, outdir=tmp_path, device=DEVICE)
    assert read_csv(path) == first


# Review Focus item 1: resume must continue the same experiment.
def test_resume_continues_from_checkpoint_step(tmp_path):
    cfg = tiny()
    train(cfg, "breakout", seed=1, budget=1000, session_limit=500,
          outdir=tmp_path, device=DEVICE)
    path = train(cfg, "breakout", seed=1, budget=1000, outdir=tmp_path, device=DEVICE)
    steps = [int(r["step"]) for r in read_csv(path)]
    assert steps == [250, 500, 750, 1000]


def test_resume_restores_rng_and_training_state(tmp_path):
    """An uninterrupted run and a run interrupted at the halfway point must
    produce identical logs. If they diverge, resume has lost state and every
    interrupted run is silently a different experiment -- which would be
    invisible in the results and fatal to the paper."""
    cfg = tiny()
    whole = read_csv(train(cfg, "breakout", 1, budget=1000,
                           outdir=tmp_path / "whole", device=DEVICE))
    split_dir = tmp_path / "split"
    train(cfg, "breakout", 1, budget=1000, session_limit=500,
          outdir=split_dir, device=DEVICE)
    resumed = read_csv(train(cfg, "breakout", 1, budget=1000,
                             outdir=split_dir, device=DEVICE))
    assert [r["step"] for r in whole] == [r["step"] for r in resumed]
    for a, b in zip(whole, resumed):
        assert np.isclose(float(a["eval_return"]), float(b["eval_return"])), \
            f"divergence at step {a['step']}"
        assert np.isclose(float(a["loss"]), float(b["loss"]), equal_nan=True), \
            f"loss divergence at step {a['step']}"


def test_resume_matches_for_the_most_stateful_config(tmp_path):
    """The all config carries PER priorities, an n-step queue, and
    noisy-layer RNG: every piece of state a resume could drop. The split
    point 370 falls mid-episode and off every logging boundary."""
    cfg = tiny("all")
    whole = read_csv(train(cfg, "space_invaders", 2, budget=1000,
                           outdir=tmp_path / "whole", device=DEVICE))
    split_dir = tmp_path / "split"
    train(cfg, "space_invaders", 2, budget=1000, session_limit=370,
          outdir=split_dir, device=DEVICE)
    resumed = read_csv(train(cfg, "space_invaders", 2, budget=1000,
                             outdir=split_dir, device=DEVICE))
    assert [r["step"] for r in whole] == [r["step"] for r in resumed]
    for a, b in zip(whole, resumed):
        assert np.isclose(float(a["eval_return"]), float(b["eval_return"])), \
            f"divergence at step {a['step']}"
        assert np.isclose(float(a["loss"]), float(b["loss"]), equal_nan=True), \
            f"loss divergence at step {a['step']}"


def test_resume_across_many_short_sessions_matches_one_long_run(tmp_path):
    """Kaggle may interrupt a run repeatedly. Four resumes must still equal
    one uninterrupted run."""
    cfg = tiny()
    whole = read_csv(train(cfg, "breakout", 1, budget=1000,
                           outdir=tmp_path / "whole", device=DEVICE))
    chopped = tmp_path / "chopped"
    for _ in range(4):
        path = train(cfg, "breakout", 1, budget=1000, session_limit=250,
                     outdir=chopped, device=DEVICE)
    resumed = read_csv(path)
    assert len(resumed) == len(whole)
    for a, b in zip(whole, resumed):
        assert np.isclose(float(a["eval_return"]), float(b["eval_return"])), \
            f"divergence at step {a['step']}"


# Review Focus item 5: CSV must not duplicate rows after resume.
def test_resume_does_not_duplicate_csv_rows(tmp_path):
    cfg = tiny()
    train(cfg, "breakout", 1, budget=1000, session_limit=500,
          outdir=tmp_path, device=DEVICE)
    path = train(cfg, "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE)
    steps = [int(r["step"]) for r in read_csv(path)]
    assert len(steps) == len(set(steps)), f"duplicate steps: {steps}"


def test_csv_rows_past_the_checkpoint_are_dropped_on_resume(tmp_path):
    """Simulate a session killed after logging step 750 but before any
    checkpoint past 500: the stale 750 row must not survive the resume."""
    cfg = tiny()
    run_dir = tmp_path / run_id("base", "breakout", 1)
    train(cfg, "breakout", 1, budget=1000, session_limit=500,
          outdir=tmp_path, device=DEVICE)
    with open(run_dir / "log.csv", "a", newline="") as f:
        f.write("750,999.0,0.1,0.5,1.0\n")
    path = train(cfg, "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE)
    rows = read_csv(path)
    assert [int(r["step"]) for r in rows] == [250, 500, 750, 1000]
    assert float(rows[2]["eval_return"]) != 999.0


def test_epsilon_decays_and_is_logged(tmp_path):
    path = train(tiny(), "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE)
    eps = [float(r["epsilon"]) for r in read_csv(path)]
    assert eps[0] > eps[-1]
    assert eps[-1] >= CONFIGS["base"].eps_end - 1e-9


def test_noisy_config_logs_zero_epsilon(tmp_path):
    path = train(tiny("noisy"), "breakout", 1, budget=500,
                 outdir=tmp_path, device=DEVICE)
    assert all(float(r["epsilon"]) == 0.0 for r in read_csv(path))


def test_all_seven_configs_run_without_error(tmp_path):
    """Smoke test: every config must survive a short run on both games."""
    for name in CONFIGS:
        for game in ("breakout", "space_invaders"):
            path = train(tiny(name), game, seed=1, budget=300,
                         outdir=tmp_path / f"{name}_{game}", device=DEVICE)
            rows = read_csv(path)
            assert rows, f"{name} on {game} produced no rows"
            assert all(np.isfinite(float(r["eval_return"])) for r in rows)


def test_elapsed_seconds_is_monotonic(tmp_path):
    path = train(tiny(), "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE)
    elapsed = [float(r["elapsed_seconds"]) for r in read_csv(path)]
    assert elapsed == sorted(elapsed)


def test_rerun_after_kill_before_first_checkpoint_does_not_duplicate_rows(tmp_path):
    """Final review, Critical #1: a run killed after logging rows but before
    its first checkpoint restarts from step 0. Its stale rows must be dropped,
    not appended to."""
    cfg = tiny()
    run_dir = tmp_path / run_id("base", "breakout", 1)
    run_dir.mkdir(parents=True)
    (run_dir / "log.csv").write_text(
        "step,eval_return,loss,epsilon,elapsed_seconds\n"
        "250,9.0,0.1,0.5,1.0\n500,9.0,0.1,0.4,2.0\n")
    path = train(cfg, "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE)
    assert [int(r["step"]) for r in read_csv(path)] == [250, 500, 750, 1000]


def test_deadline_stops_an_in_flight_run_with_a_checkpoint(tmp_path):
    """Final review, Important #2: when the session deadline passes, a run
    already in progress must checkpoint and stop rather than be killed by
    the platform's hard cutoff."""
    import time as _time
    cfg = tiny()
    train(cfg, "breakout", 1, budget=1000, outdir=tmp_path, device=DEVICE,
          deadline=_time.time() - 1)
    run_dir = tmp_path / run_id("base", "breakout", 1)
    assert (run_dir / "checkpoint.pt").exists()
    assert not (run_dir / "DONE").exists()


def test_run_stopped_by_deadline_resumes_to_the_same_result(tmp_path):
    import time as _time
    cfg = tiny()
    whole = read_csv(train(cfg, "breakout", 1, budget=1000,
                           outdir=tmp_path / "whole", device=DEVICE))
    cut = tmp_path / "cut"
    train(cfg, "breakout", 1, budget=1000, outdir=cut, device=DEVICE,
          deadline=_time.time() - 1)
    resumed = read_csv(train(cfg, "breakout", 1, budget=1000, outdir=cut, device=DEVICE))
    assert [r["eval_return"] for r in whole] == [r["eval_return"] for r in resumed]
