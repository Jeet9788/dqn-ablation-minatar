# DQN Component Ablation on MinAtar

CSCE 642 Deep Reinforcement Learning, Fall 2026: Jeet Patel and Yash Patil.

Rainbow (Hessel et al., 2018) ranked six DQN improvements by ablating them
over 200 million Atari frames, and Obando-Ceron & Castro (2021) repeated the
study on MinAtar. This project tests five of them (all but distributional RL)
at a budget students actually work with: **500,000 environment steps**, a
tenth of MinAtar's standard 5 million (Young & Tian, 2019). One DQN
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

## Results

All 42 runs finished (93.8 CPU-hours on a 4-core laptop). The logs are in
`results/logs/`; `python -m dqn_ablation.cli report --outdir results/logs`
regenerates everything in `figures/`:

- `curves_breakout.png`, `curves_space_invaders.png`: learning curves, mean ± 1 std over 3 seeds
- `deltas.png`: each component's final-score change vs. base
- `results.md`: final score and normalized AUC per config and game
- `stats.md`: each delta with a Welch 95% CI and p-value

At three seeds no single component's effect is statistically resolved
(every 95% CI includes zero). The direction of the effects is still
informative: n-step returns are the strongest single component on both games,
matching both reference studies; prioritized replay, which Hessel et al.
found most crucial, gives no measurable gain here.

## Deliverables

`deliverables/` holds the submitted documents, built from the run logs by the
scripts in `paper/` (numbers in the text are computed, not typed):

| File | Built by |
|---|---|
| `CSCE642_LiteratureSurvey_Patel_Patil.docx` / `.pdf` | `paper/build_survey.py` |
| `CSCE642_FinalPaper_Patel_Patil.docx` / `.pdf` | `paper/build_paper.py` |
| `CSCE642_Presentation_Patel_Patil.pptx` (script in speaker notes) | `paper/build_slides.py` |
| `video_script.md` | `paper/build_slides.py` |

```bash
cd paper
PYTHONPATH=.. ../.venv/Scripts/python build_survey.py
PYTHONPATH=.. ../.venv/Scripts/python build_paper.py
PYTHONPATH=.. ../.venv/Scripts/python build_slides.py
```

These need `python-docx`, `python-pptx`, and `scipy` (`pip install python-docx python-pptx scipy`).
Every reference in `paper/common.py` was checked against arXiv, Crossref, or
the publisher's page.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
```

(On macOS/Linux use `.venv/bin/python`.)

## Tests

```bash
python -m pytest tests/ -q -m "not slow"     # 160 tests, a few minutes
python -m pytest tests/test_learning.py -m slow -s   # learning gate, ~15 min
```

The learning gate must pass before running the sweep: unit tests can all
pass while an agent learns nothing.

## Running experiments

```bash
python -m dqn_ablation.cli probe                      # throughput on this machine
python -m dqn_ablation.cli sweep --workers 4          # the 42-run grid
python -m dqn_ablation.cli status                     # how many runs are done
python -m dqn_ablation.cli report                     # figures/, results.md, stats.md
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
  restore.py    carries run folders between sessions without merging them
  analyze.py    metrics, figures, results and significance tables
  cli.py        probe / sweep / status / report
paper/          builders for the survey, paper, and slides
tests/          one test file per module, plus the learning gate
notebooks/      Kaggle driver
docs/           design spec, implementation plan, probe and sanity results
results/logs/   the 42 run logs the paper reports
figures/        generated figures and tables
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
