"""Command-line entry point.

`sweep` is written to be run repeatedly: each invocation picks up whatever is
still pending, so a killed Kaggle session is recovered by running the same
command again.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import torch

from .config import CONFIGS, AblationConfig
from .manifest import pending_runs, summarize
from .train import train


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cmd_sweep(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    device = _device()
    print(f"device={device}  budget={args.budget}", flush=True)
    pending = pending_runs(outdir)
    print(f"{len(pending)} runs pending", flush=True)
    session_started = time.monotonic()
    for i, spec in enumerate(pending, start=1):
        # Stop launching new runs once the session budget is spent, so the
        # notebook exits cleanly instead of being killed by Kaggle's 12-hour
        # cutoff mid-run. Whatever is unfinished stays pending for next time.
        if args.max_hours and (time.monotonic() - session_started) > args.max_hours * 3600:
            print(f"session budget of {args.max_hours}h reached; stopping", flush=True)
            break
        started = time.monotonic()
        print(f"[{i}/{len(pending)}] {spec.config_name} {spec.game} seed{spec.seed}",
              flush=True)
        train(CONFIGS[spec.config_name], spec.game, spec.seed,
              args.budget, outdir, device)
        print(f"    done in {time.monotonic() - started:.0f}s", flush=True)
    print(summarize(outdir), flush=True)


def cmd_probe(args: argparse.Namespace) -> None:
    """Measure throughput so the grid can be sized from a real number.

    Runs in a throwaway directory: a probe that wrote DONE markers into a
    persistent folder would turn every later probe into a zero-second no-op.
    """
    device = _device()
    print(f"device={device}  torch_threads={torch.get_num_threads()}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("base", "all"):
            base = CONFIGS[name]
            cfg = AblationConfig(
                name=f"probe_{name}", double=base.double, dueling=base.dueling,
                per=base.per, nstep=base.nstep, noisy=base.noisy,
                learn_start=500, eval_every=args.steps, eval_episodes=3,
                checkpoint_every=args.steps, buffer_capacity=20_000,
            )
            started = time.monotonic()
            train(cfg, "breakout", 1, args.steps, Path(tmp), device)
            duration = time.monotonic() - started
            sps = args.steps / duration
            print(f"{name:>6}: {sps:7.1f} steps/sec  "
                  f"-> 500K steps = {500_000 / sps / 60:5.1f} min/run  "
                  f"-> 42 runs = {42 * 500_000 / sps / 3600:5.1f} h serial", flush=True)


def cmd_status(args: argparse.Namespace) -> None:
    print(summarize(Path(args.outdir)))


def main() -> None:
    parser = argparse.ArgumentParser(prog="dqn_ablation")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sweep", help="run all pending runs in the grid")
    p.add_argument("--outdir", default="runs")
    p.add_argument("--budget", type=int, default=500_000)
    p.add_argument("--max-hours", type=float, default=None,
                   help="stop launching new runs after this many hours")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("probe", help="measure throughput")
    p.add_argument("--steps", type=int, default=5_000)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("status", help="show grid completion")
    p.add_argument("--outdir", default="runs")
    p.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
