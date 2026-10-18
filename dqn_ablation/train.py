"""Training loop with crash-safe checkpointing.

Kaggle and Colab terminate sessions without warning, so a run must be
resumable. The checkpoint carries the agent, the replay buffer, the n-step
queue, the live environment, and both RNG states, which is what makes a
resumed run identical to an uninterrupted one rather than merely similar.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from .agent import DQNAgent
from .config import AblationConfig
from .envs import MinAtarEnv
from .evaluate import evaluate
from .replay import NStepBuffer

CSV_COLUMNS = ["step", "eval_return", "loss", "epsilon", "elapsed_seconds"]


def run_id(config_name: str, game: str, seed: int) -> str:
    return f"{config_name}__{game}__seed{seed}"


def _epsilon(config: AblationConfig, step: int) -> float:
    if not config.uses_epsilon:
        return 0.0
    fraction = min(1.0, step / config.eps_decay_steps)
    return config.eps_start + fraction * (config.eps_end - config.eps_start)


def _truncate_csv_after(path: Path, last_step: int) -> None:
    """Drop rows logged after the checkpoint.

    A session can die between a CSV flush and the next checkpoint, leaving
    rows for steps the checkpoint never reached. Replaying those steps would
    duplicate them, so the tail is removed before resuming.
    """
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= last_step]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def train(
    config: AblationConfig,
    game: str,
    seed: int,
    budget: int,
    outdir: Path,
    device: torch.device,
    session_limit: int | None = None,
    deadline: float | None = None,
) -> Path:
    """Train one run to `budget` steps, resuming from its checkpoint if any.

    `session_limit` caps the steps done in this call; `deadline` is a
    wall-clock time (time.time()) after which the run checkpoints and
    returns. Either way the run stays resumable and gets no DONE marker.
    """
    run_dir = Path(outdir) / run_id(config.name, game, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "log.csv"
    ckpt_path = run_dir / "checkpoint.pt"
    done_path = run_dir / "DONE"

    if done_path.exists():
        return csv_path

    env = MinAtarEnv(game, seed=seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    agent = DQNAgent(config, env.obs_shape, env.num_actions, device, rng)
    buffer = agent.make_buffer()
    nstep = NStepBuffer(config.nstep, config.gamma)

    start_step = 0
    elapsed_offset = 0.0
    recent_losses: list[float] = []

    if ckpt_path.exists():
        # weights_only=False is required: the checkpoint carries the live
        # MinAtar env, the n-step queue, and RNG state, none of which are
        # tensors. That makes a checkpoint a pickle, so it is only ever safe
        # to load one this pipeline wrote. Never load a checkpoint from an
        # untrusted source, including a Kaggle Dataset someone else shared.
        # Loaded onto the CPU: the saved RNG state must stay a CPU tensor for
        # set_rng_state, and load_state_dict moves weights and optimizer state
        # to the agent's device on its own.
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        agent.load_state_dict(ckpt["agent"])
        buffer.load_state_dict(ckpt["buffer"])
        rng.bit_generator.state = ckpt["numpy_rng"]
        torch.set_rng_state(ckpt["torch_rng"])
        if ckpt.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        start_step = int(ckpt["step"])
        elapsed_offset = float(ckpt["elapsed_seconds"])
        env = ckpt["env"]
        obs = ckpt["obs"]
        nstep = ckpt["nstep"]
        recent_losses = list(ckpt["recent_losses"])
        _truncate_csv_after(csv_path, start_step)
    else:
        obs = env.reset()
        # No checkpoint means this run starts from step 0. Any rows already in
        # the log came from an attempt killed before its first checkpoint; the
        # replay is about to log those steps again.
        _truncate_csv_after(csv_path, 0)

    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()

    def save_checkpoint(step: int, elapsed: float) -> None:
        tmp_path = ckpt_path.with_suffix(".tmp")
        torch.save({
            "agent": agent.state_dict(),
            "buffer": buffer.state_dict(),
            "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            # NoisyNets draws its noise on the agent's device.
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "step": step,
            "elapsed_seconds": elapsed,
            "env": env,
            "obs": obs,
            "nstep": nstep,
            "recent_losses": recent_losses,
        }, tmp_path)
        # Write-then-rename, so a kill mid-save leaves the previous
        # checkpoint intact instead of a truncated one.
        tmp_path.replace(ckpt_path)
        # Readable without unpickling the checkpoint, so restore.py can tell
        # which of two copies of this run is further along.
        (run_dir / "progress.txt").write_text(f"{step}\n")

    started = time.monotonic()

    def elapsed_now() -> float:
        return elapsed_offset + (time.monotonic() - started)

    stop_at = budget
    if session_limit is not None:
        stop_at = min(budget, start_step + session_limit)

    last_step = start_step
    for step in range(start_step + 1, stop_at + 1):
        if deadline is not None and time.time() > deadline:
            break
        last_step = step
        epsilon = _epsilon(config, step)
        action = agent.act(obs, epsilon)
        next_obs, reward, done = env.step(action)

        ready = nstep.push(obs, action, reward, next_obs, done)
        if done:
            ready = ready + nstep.flush()
        for t in ready:
            buffer.add(t.obs, t.action, t.reward, t.next_obs, t.done)

        obs = env.reset() if done else next_obs

        if step >= config.learn_start and len(buffer) >= config.batch_size:
            if config.per:
                fraction = min(1.0, step / budget)
                buffer.set_beta(
                    config.per_beta_start
                    + fraction * (config.per_beta_end - config.per_beta_start)
                )
            batch = buffer.sample(config.batch_size)
            loss, td_errors = agent.learn(batch)
            buffer.update_priorities(batch.indices, td_errors)
            recent_losses.append(loss)

        if step % config.target_sync == 0:
            agent.sync_target()

        if step % config.eval_every == 0:
            mean_return = evaluate(agent, game, seed + 10_000, config.eval_episodes)
            mean_loss = float(np.mean(recent_losses)) if recent_losses else float("nan")
            recent_losses.clear()
            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_COLUMNS).writerow({
                    "step": step,
                    "eval_return": mean_return,
                    "loss": mean_loss,
                    "epsilon": epsilon,
                    "elapsed_seconds": round(elapsed_now(), 2),
                })

        if step % config.checkpoint_every == 0:
            save_checkpoint(step, elapsed_now())

    if last_step >= budget:
        done_path.write_text("ok\n")
        # The CSV is the deliverable; the checkpoint only existed to survive
        # interruption. Deleting it on completion keeps the whole 42-run grid
        # small enough to carry between Kaggle sessions as a Dataset.
        ckpt_path.unlink(missing_ok=True)
    else:
        save_checkpoint(last_step, elapsed_now())
    return csv_path
