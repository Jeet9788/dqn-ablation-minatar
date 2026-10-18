# Timing Probe and Grid Sizing

Measured 2026-10-18 with `python -m dqn_ablation.cli probe` and a four-way
concurrent run. Breakout, 4,000–5,000 steps, learning from step 500.

## Local laptop (Intel i5-8365U, 4 cores / 8 threads, 15 W, no CUDA)

### Single process

| Configuration | torch threads | Adam | Steps/sec | 500K steps |
|---|---|---|---|---|
| base | 4 | default | 157.4 | 52.9 min |
| all | 4 | default | 56.8 | 146.7 min |
| base | 1 | default | 128.7 | 64.7 min |
| all | 1 | default | 46.8 | 178.2 min |
| base | 1 | foreach | 136.1 | 61.3 min |
| all | 1 | foreach | 51.3 | 162.4 min |
| base | 1 | fused | 157.9 | 52.8 min |
| all | 1 | fused | 60.5 | 137.7 min |

Profiling `all` showed the cost is PyTorch per-operation overhead, not the
prioritized replay sum tree (1.1 s of 65 s profiled). Plain CPU Adam updates
each parameter tensor in a Python loop, and `all` has about 18 of them.
Fused Adam is now the default for every configuration.

### Four single-thread processes at once (fused Adam)

| Configuration | Steps/sec per process |
|---|---|
| base | 87.8 |
| per | 80.2 |
| noisy | 63.6 |
| all | 42.9 |

Aggregate: about 275 steps/sec. Per-process speed drops under load because
the 15 W chip throttles, but total throughput is roughly 1.75x a single
four-thread process.

### Projection for the full grid

Estimating `double` and `dueling` at 80 and 70 steps/sec and `nstep` at
`base`'s rate, one (game, seed) group of seven 500K-step runs costs about
50,000 process-seconds. Six groups across four workers:

**About 21 hours of wall clock locally, plus roughly 5–10% for evaluation.**

## Kaggle

| Platform | Configuration | Steps/sec | Notes |
|---|---|---|---|
| Kaggle (4 vCPU + T4) | — | not yet measured | Run `probe` in the first session and fill this row |

## Decision

The plan's sizing rule: under 20 hours keep 500K; 20–35 hours keep 500K
but run seeds 1 and 2 first; over 35 hours drop to 250K.

The serial sweep the plan specified would have taken about 52 single-thread
hours, past the 35-hour threshold. The sweep now runs parallel single-thread
workers (`--workers 4`), which brings the projection to about 21–23 hours.

**Decision: keep the budget at 500,000 steps.** The manifest is already
seed-major, so seeds 1 and 2 complete across all configurations before any
seed-3 run starts. If time runs short, the paper reports two seeds and says
so. Revisit this decision if the first Kaggle probe is more than 1.5x slower
than the local numbers above.

## Later the same day: a 5x slowdown, and its cause

The learning gate (`docs/sanity-check.md`) ran at about 170 steps/sec for its
first 40K steps, then slowed to roughly 35 steps/sec. Diagnosis:

| Hypothesis | Test | Result |
|---|---|---|
| Evaluation episodes hitting the 10,000-step cap | Played 10 greedy episodes from the 50K checkpoint | Rejected: episodes last 38-82 steps; a full evaluation costs ~2 s |
| Denormal floats in Adam state | Counted subnormals; reran with `torch.set_flush_denormal(True)` | Real but minor: 26% of Adam state is subnormal; flushing gives 29 -> 32 steps/sec |
| The machine, not the code | Re-ran the morning probe with a fresh agent | Confirmed: a probe that took ~1 min in the morning did not finish in 10 min |

Cause: CPU contention. The project folder is inside OneDrive. By mid-afternoon
OneDrive had used 6,348 CPU-seconds and Explorer 5,063, syncing the 1 GB+
virtual environment, `__pycache__` files, and test checkpoints, while other
applications (a game, a video player, a browser) also ran. Load sat at 100%
with the clock at 1.6 GHz.

**What this means for running the sweep locally:**

1. Write runs outside OneDrive, e.g. `--outdir C:/dqn_runs`. Four workers each
   write an 80 MB checkpoint every 50K steps; inside a synced folder OneDrive
   tries to upload every one of them.
2. Move the virtual environment out of OneDrive, or pause OneDrive sync while
   the sweep runs.
3. Close games, video, and other heavy applications for the duration.

Under contention like this the 21-23 hour local projection does not hold. The
morning numbers are the best available measure of the code itself. **Kaggle
avoids every one of these problems and is the recommended place to run the
grid.**
