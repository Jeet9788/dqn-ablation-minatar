# DQN Component Ablation on MinAtar

CSCE 642 Deep Reinforcement Learning, Fall 2026: Jeet Patel and Yash Patil.

Rainbow (Hessel et al., 2018) ranked five DQN improvements by ablating them at
10 million frames. This project asks whether that ranking holds at a budget
students actually work with: **500,000 environment steps**. One DQN
implementation is trained in seven configurations on two MinAtar games with
three seeds each (42 runs), and each component's contribution is measured
against the vanilla baseline.

| Config | Adds to vanilla DQN |
|---|---|
| `base` | nothing: uniform replay, 1-step returns, epsilon-greedy |
| `double` | Double Q-learning |
| `dueling` | dueling value/advantage head |
| `per` | prioritized experience replay |
| `nstep` | 3-step returns |
| `noisy` | NoisyNets, replacing epsilon-greedy |
| `all` | all five |

Every configuration shares one code path and identical hyperparameters
(`dqn_ablation/config.py`); a test enforces it.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
```

(On macOS/Linux use `.venv/bin/python`.)

## Tests

```bash
python -m pytest tests/ -q -m "not slow"     # ~110 tests, a few minutes
python -m pytest tests/test_learning.py -m slow -s   # learning gate, ~15 min
```

The learning gate must pass before running the sweep: unit tests can all
pass while an agent learns nothing.

## Running experiments

```bash
python -m dqn_ablation.cli probe                      # throughput on this machine
python -m dqn_ablation.cli sweep --workers 4          # the 42-run grid
python -m dqn_ablation.cli status                     # how many runs are done
python -m dqn_ablation.cli report                     # figures/ and results.md
```

`sweep` can be stopped and restarted at any time. Finished runs are skipped,
and a half-finished run resumes from its last checkpoint (every 50,000 steps)
and continues identically to an uninterrupted run. `--max-hours H` stops
launching new runs after H hours. Use one worker per physical core; each
worker runs PyTorch single-threaded.

**On Kaggle:** `notebooks/kaggle_sweep.ipynb`. Its first cell explains how
to attach the code and carry progress between sessions.

Measured throughput and the grid-sizing decision are in
`docs/timing-probe.md`. On a quiet 4-core laptop the full grid takes about
21–23 hours.

**Running locally from a OneDrive folder:** pass `--outdir` a path outside
OneDrive (e.g. `--outdir C:/dqn_runs`), and pause OneDrive or move `.venv`
out of it. Otherwise OneDrive tries to upload every 80 MB checkpoint and
competes with training for the CPU. OneDrive syncing plus other running
applications slowed training about 5x in one of our sessions (details in
`docs/timing-probe.md`).

## Layout

```
dqn_ablation/
  config.py     the seven configurations
  envs.py       MinAtar wrapper (channels-first float observations)
  networks.py   Q-network: optional dueling head, optional noisy layers
  replay.py     uniform and prioritized replay, n-step wrapper
  agent.py      action selection, targets, update step
  evaluate.py   greedy evaluation
  train.py      training loop with checkpoint/resume and CSV logging
  manifest.py   the 42-run grid and its completion state
  analyze.py    metrics, figures, results table
  cli.py        probe / sweep / status / report
tests/          one test file per module, plus the learning gate
notebooks/      Kaggle driver
docs/           design spec, implementation plan, probe and sanity results
```

Each run writes `runs/<config>__<game>__seed<N>/log.csv` with columns
`step, eval_return, loss, epsilon, elapsed_seconds`, one row per evaluation
(10 greedy episodes every 10,000 steps).

## Security note

Checkpoints are pickles (they store the live environment and RNG state, not
just tensors). Only resume from checkpoints this pipeline wrote; never load
one someone else shared.

## AI use disclosure

Per the course policy, we used Claude (Anthropic) for code implementation,
experiment design discussion, and writing assistance. We executed every
experiment ourselves, validated the code, and verified every reference.
Every number in the report comes from a run we performed.
