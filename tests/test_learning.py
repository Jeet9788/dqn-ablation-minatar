"""Slow integration test: does the agent actually learn?

Every unit test can pass while the agent learns nothing, so this gate must
pass before the sweep runs. It trains base DQN for 100K steps once and
checks it against a random policy. Run explicitly:
    pytest tests/test_learning.py -m slow -s
"""
import numpy as np
import pytest
import torch
from dqn_ablation.analyze import final_score, load_runs
from dqn_ablation.config import CONFIGS
from dqn_ablation.envs import MinAtarEnv
from dqn_ablation.train import train

pytestmark = pytest.mark.slow


def random_policy_return(game: str, episodes: int = 30) -> float:
    env = MinAtarEnv(game, seed=123)
    rng = np.random.default_rng(0)
    totals = []
    for _ in range(episodes):
        env.reset()
        done, total = False, 0.0
        while not done:
            _obs, reward, done = env.step(int(rng.integers(env.num_actions)))
            total += reward
        totals.append(total)
    return float(np.mean(totals))


@pytest.fixture(scope="module")
def base_curve(tmp_path_factory):
    outdir = tmp_path_factory.mktemp("gate")
    train(CONFIGS["base"], "breakout", seed=1, budget=100_000,
          outdir=outdir, device=torch.device("cpu"))
    return load_runs(outdir)[("base", "breakout", 1)]


def test_base_dqn_beats_random_on_breakout(base_curve):
    baseline = random_policy_return("breakout")
    score = final_score(base_curve, tail_fraction=0.3)
    print(f"\nrandom={baseline:.2f}  dqn@100K (last 30% of evals)={score:.2f}")
    assert score > baseline * 1.5, \
        f"DQN {score:.2f} failed to clearly beat random {baseline:.2f}"


def test_learning_curve_trends_upward(base_curve):
    half = len(base_curve) // 2
    first, second = base_curve[:half, 1].mean(), base_curve[half:, 1].mean()
    print(f"\nfirst half={first:.2f}  second half={second:.2f}")
    print("curve:", " ".join(f"{s/1000:.0f}K:{r:.2f}" for s, r in base_curve))
    assert second > first
