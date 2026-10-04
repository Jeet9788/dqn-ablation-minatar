# Design: Budget-Constrained Rainbow Ablation on MinAtar

**Course:** CSCE 642 Deep Reinforcement Learning (Fall 2026), Texas A&M
**Author:** Jeet Patel (solo)
**Date:** 2026-10-04
**Status:** Awaiting approval

---

## 1. Research Question

Rainbow (Hessel et al., 2018) established which DQN improvements matter by
ablating them at a 10M-frame budget. Obando-Ceron & Castro (2021) repeated
that ablation on MinAtar, also at large budget.

Practitioners training on a single free-tier GPU do not operate in that
regime; they stop at a few hundred thousand steps. Some improvements may
require large data volumes before they pay off, while others may help
immediately. If so, the published component ranking is the wrong guide for
anyone on a small budget.

**Question:** Does the relative value of each DQN improvement, measured at a
500K-step budget on MinAtar, match the ranking reported at large budget?

The low compute budget is the independent variable, not a limitation of the
study.

## 2. Experiment Design

**Environments.** MinAtar Breakout and SpaceInvaders. Breakout gives denser
reward; SpaceInvaders is sparser. Both appear in the anchor paper, so
published large-budget numbers exist for comparison.

**Configurations (7).** One-factor-at-a-time off a shared baseline:

| ID | Configuration |
|----|---------------|
| base    | Vanilla DQN (uniform replay, 1-step, epsilon-greedy) |
| double  | base + Double Q-learning |
| dueling | base + Dueling head |
| per     | base + Prioritized Experience Replay |
| nstep   | base + n-step returns (n = 3) |
| noisy   | base + NoisyNets (replaces epsilon-greedy) |
| all     | All five combined |

Distributional RL (C51) is excluded: it changes the loss and output head
rather than adding a module, making it a poor fit for one-factor ablation at
this scope.

**Budget.** 500K environment steps per run. Grid size is confirmed by a
timing probe before the full sweep (see Section 6).

**Seeds.** 3 per cell (seeds 1, 2, 3). Total: 7 x 2 x 3 = **42 runs**.

**Shared hyperparameters.** Held identical across configs so that measured
differences are attributable to the component under test. Values follow the
MinAtar DQN reference setup: discount 0.99, Adam lr 2.5e-4, batch 32, replay
capacity 100K, learning starts at 5K steps, target-network sync every 1K
steps, epsilon annealed 1.0 to 0.01 over the first 100K steps (except noisy
and all, which use NoisyNets instead).

## 3. Metrics

Each maps to a stated course learning outcome.

| Metric | Definition | Outcome addressed |
|--------|-----------|-------------------|
| Learning curve | Mean eval return vs. env steps; 10 eval episodes every 10K steps | Convergence |
| Normalized AUC | Area under the learning curve, divided by budget | Sample efficiency |
| Final score | Mean eval return over the last 10% of evaluations | Final performance |
| Seed spread | Std. dev. across the 3 seeds of final score | Stability |
| Throughput | Wall-clock seconds per 100K steps | Computational cost |

**Primary result.** Per-component delta versus base at 500K steps, placed
beside the published large-budget delta, with agreement or disagreement
stated per component.

**Secondary result.** Whether all exceeds the best single component at this
budget, i.e. whether the improvements still compose when data is scarce.

## 4. Architecture

A single configurable agent driven by component flags, rather than seven
near-duplicate implementations. This is what makes the ablation valid: every
config shares one code path, so a difference in results cannot come from a
difference in incidental implementation.

```
dqn_ablation/
  agent.py       Q-network: optional dueling head, optional noisy layers
  replay.py      Uniform and prioritized buffers behind one interface
  train.py       Training loop; checkpoint/resume; CSV logging
  config.py      The 7 configurations, as data
  evaluate.py    Greedy evaluation protocol
  manifest.py    Run queue: which of the 42 runs are done
  analyze.py     CSVs to every figure and table used in the paper
  run.ipynb      Kaggle / Colab driver notebook
  tests/
```

**Component wiring.** double and nstep alter target computation in train.py.
dueling and noisy alter network structure in agent.py. per swaps the buffer
and adds importance-sampling weights to the loss. Each is gated by one
boolean in a config dataclass.

## 5. Execution Model

Experiments run on Kaggle Notebooks (~30 GPU-hours/week, free) with Colab
free tier and local CPU as fallbacks. Estimated total: 15-20 GPU-hours,
inside one week of Kaggle quota. MinAtar's network is small enough that CPU
remains viable if no GPU is allocated.

Sessions are interrupted without warning, so:

- Checkpoint every 50K steps; a lost session costs at most 50K steps.
- CSV logs are append-only, so partial runs retain their data.
- A run manifest records per-run status; each session claims unfinished work
  automatically.
- Checkpoints and logs persist to Google Drive or Kaggle output datasets.

Per course policy, all reported numbers come from runs the author executes.

## 6. Risks and Mitigations

| Risk | Mitigation |
|------|-----------|
| Throughput slower than estimated | A 15-minute timing probe is the first runnable deliverable; grid is sized from measured steps/sec, dropping to 250K steps or one game if needed |
| Silent bug in PER or n-step | Unit tests against hand-computed values; a correctness bug here invalidates the paper without crashing |
| Session loss | Checkpoint and resume (Section 5) |
| Run grid unfinished | Ablation degrades gracefully: report the configs that completed and say so |
| 3 seeds too few for significance | Report seed spread explicitly; frame claims as directional; cite Henderson et al. on seed variance |

## 7. Testing Strategy

Correctness of the ablation machinery is the project's main technical risk,
so these tests are written before the components they cover.

- n-step return computation matches hand-computed values on a fixed toy trajectory
- PER sampling frequencies match assigned priorities over many draws
- PER importance-sampling weights are correct and bounded
- Noisy layers inject nonzero noise in training mode, and are deterministic in eval mode
- Dueling head reduces to vanilla Q-values when advantages are constant
- Replay buffer behaves correctly at wraparound
- Smoke test: all 7 configs run 1K steps without error
- Sanity gate: base beats a random policy on Breakout within 100K steps

## 8. Deliverables and Schedule

Course deadlines: proposal week 6 (past; confirm on Canvas), literature
survey week 11 (~Nov 2-6), final paper and video week 14 (~Nov 23-27).

| Weeks | Work |
|-------|------|
| Now | Proposal; timing probe; confirm grid size |
| 7-8 | Agent, buffers, tests, all 7 configs verified |
| 9-10 | Execute the 42-run grid |
| 11 | Literature survey due (at least 10 verified references) |
| 12-13 | Analysis, figures, technical paper |
| 14 | Final paper, source code, 5-minute video |

**Reference set** (all open access, all to be read and verified):
DQN (Mnih 2015), Double DQN (van Hasselt 2016), Dueling (Wang 2016),
PER (Schaul 2016), n-step / A3C (Mnih 2016), NoisyNets (Fortunato 2018),
Rainbow (Hessel 2018), Revisiting Rainbow (Obando-Ceron & Castro 2021),
MinAtar (Young & Tian 2019), Deep RL That Matters (Henderson 2018).

## 9. Out of Scope

Distributional RL (C51); full-size Atari; environments beyond the two named
games; more than 3 seeds; distributed or multi-GPU training; novel algorithm
design. The contribution is a controlled measurement, not a new method.

## 10. AI Use Disclosure

Course policy permits AI tools for the project and requires disclosure.
Claude (Anthropic) is used for code implementation, experiment design
discussion, and writing assistance. The author executes all experiments,
validates all code, verifies all references, and is accountable for every
reported number. Disclosure will appear in the README and the report.
