# Learning Sanity Gate

Run 2026-10-18 with `pytest tests/test_learning.py -m slow -s` on the local
laptop (i5-8365U, CPU only, 4 torch threads).

**Result: PASS (2/2).** Vanilla DQN learns Breakout, so the pipeline works end
to end and the sweep may run.

| Measure | Value |
|---|---|
| Random policy, mean return over 30 episodes | 0.80 |
| Base DQN, mean of the last 30% of evaluations (70K–100K) | 7.23 |
| Ratio to random | 9.0× (gate requires > 1.5×) |
| Mean of first half of evaluations | 3.18 |
| Mean of second half of evaluations | 6.12 |
| Wall-clock time | 33 min 18 s |

Learning curve (mean greedy return over 10 episodes, every 10,000 steps):

| Steps | 10K | 20K | 30K | 40K | 50K | 60K | 70K | 80K | 90K | 100K |
|---|---|---|---|---|---|---|---|---|---|---|
| Return | 1.10 | 1.90 | 3.20 | 5.60 | 4.10 | 5.30 | 3.60 | 5.50 | 7.70 | 8.50 |

**Reproducibility.** A separate process trained the same run (base, Breakout,
seed 1) earlier the same day, and its first five evaluations matched this
run's exactly (1.10, 1.90, 3.20, 5.60, 4.10). Runs are deterministic across
processes, as the resume tests also require.

**Throughput note.** The run took 33 minutes, not the ~11 the timing probe
implied. The first 40K steps ran at about 170 steps/sec; after that each 10K
block took 250–300 s. See `docs/timing-probe.md` for the diagnosis.
