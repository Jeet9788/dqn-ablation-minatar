"""Command-line entry point.

`sweep` is written to be run repeatedly: each invocation picks up whatever is
still pending, so a killed Kaggle session is recovered by running the same
command again.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

import torch

from .config import CONFIGS, AblationConfig
from .manifest import pending_runs, summarize
from .train import train


def _device(name: str = "cpu") -> torch.device:
    """CPU by default: with a network this small the step loop is latency-
    bound, and the timing probe found no case for the GPU. CUDA is opt-in
    via --device cuda."""
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    return torch.device(name)


def _run_one(job: tuple) -> tuple:
    """Train one run in a worker process.

    Top-level so it pickles for multiprocessing. A worker skips its run if
    the session deadline has passed, so a sweep winding down near Kaggle's
    cutoff does not start work it cannot finish.
    """
    spec, budget, outdir, deadline, single_thread, device = job
    if single_thread:
        # Several processes share the cores; letting each spawn its own
        # intra-op thread pool just makes them fight.
        torch.set_num_threads(1)
    if deadline is not None and time.time() > deadline:
        return spec, None, os.getpid(), None
    started = time.monotonic()
    try:
        # The deadline also reaches the run in progress: it checkpoints and
        # stops instead of being killed mid-run by the platform's cutoff.
        train(CONFIGS[spec.config_name], spec.game, spec.seed,
              budget, Path(outdir), _device(device), deadline=deadline)
    except Exception as exc:  # noqa: BLE001
        # One bad run (a corrupt checkpoint, a MemoryError) must not take
        # down the other runs of an overnight sweep. It stays pending.
        return spec, None, os.getpid(), f"{type(exc).__name__}: {exc}"
    return spec, time.monotonic() - started, os.getpid(), None


def cmd_sweep(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    workers = max(1, getattr(args, "workers", 1) or 1)
    device = getattr(args, "device", "cpu")
    print(f"device={_device(device)}  budget={args.budget}  workers={workers}", flush=True)
    pending = pending_runs(outdir)
    seeds = getattr(args, "seeds", None)
    if seeds:
        # Lets two machines split the grid (e.g. laptop seed 1, Kaggle 2-3)
        # without both starting the same runs.
        pending = [spec for spec in pending if spec.seed in seeds]
    print(f"{len(pending)} runs pending" + (f" (seeds {seeds})" if seeds else ""), flush=True)

    # Once the session budget is spent, no new runs start and runs in
    # progress checkpoint and stop, so the notebook exits cleanly before
    # Kaggle's 12-hour cutoff. Unfinished runs stay pending for next time.
    deadline = None
    if args.max_hours is not None:
        deadline = time.time() + args.max_hours * 3600

    jobs = [(spec, args.budget, str(outdir), deadline, workers > 1, device)
            for spec in pending]

    failed = []

    def report(i, result):
        spec, seconds, pid, error = result
        label = f"{spec.config_name} {spec.game} seed{spec.seed}"
        if error is not None:
            failed.append(label)
            print(f"[{i}/{len(jobs)}] FAILED {label}: {error} pid={pid}", flush=True)
        elif seconds is None:
            print(f"[{i}/{len(jobs)}] skipped {label} (session budget spent) pid={pid}", flush=True)
        else:
            print(f"[{i}/{len(jobs)}] done {label} in {seconds:.0f}s pid={pid}", flush=True)

    if workers == 1:
        for i, job in enumerate(jobs, start=1):
            report(i, _run_one(job))
    else:
        # chunksize=1 hands out one run at a time, so a slow config does not
        # strand a batch of queued runs behind it in one worker.
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, result in enumerate(pool.imap_unordered(_run_one, jobs, chunksize=1), start=1):
                report(i, result)
    print(summarize(outdir), flush=True)
    if failed:
        print(f"{len(failed)} run(s) failed: {', '.join(failed)}. "
              "Fix the cause and rerun the same command to retry them.", flush=True)
        raise SystemExit(1)


def cmd_probe(args: argparse.Namespace) -> None:
    """Measure throughput so the grid can be sized from a real number.

    Runs in a throwaway directory: a probe that wrote DONE markers into a
    persistent folder would turn every later probe into a zero-second no-op.
    """
    device = _device(getattr(args, "device", "cpu"))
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


def cmd_report(args: argparse.Namespace) -> None:
    """Every figure and table in the paper, regenerated from the run CSVs."""
    from . import analyze
    from .manifest import GAMES

    runs = analyze.load_runs(Path(args.outdir))
    figdir = Path(args.figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    agg = analyze.aggregate(runs)
    for game in GAMES:
        if any(g == game for (_c, g, _s) in runs):
            analyze.plot_learning_curves(runs, game, figdir / f"curves_{game}.png")
    if any(name == "base" for (name, _g) in agg):
        analyze.plot_component_deltas(agg, figdir / "deltas.png")
    analyze.write_results_table(agg, figdir / "results.md")
    if any(name == "base" for (name, _g) in agg):
        analyze.write_stats_table(runs, figdir / "stats.md")
    print(f"{len(runs)} finished runs -> {figdir}", flush=True)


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
    p.add_argument("--workers", type=int, default=1,
                   help="parallel single-thread worker processes (use the core count)")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="only run these seeds, e.g. --seeds 1 (default: all)")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("probe", help="measure throughput")
    p.add_argument("--steps", type=int, default=5_000)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("report", help="regenerate figures and tables from finished runs")
    p.add_argument("--outdir", default="runs")
    p.add_argument("--figdir", default="figures")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("status", help="show grid completion")
    p.add_argument("--outdir", default="runs")
    p.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
