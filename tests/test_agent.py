import numpy as np
import torch
from dqn_ablation.agent import DQNAgent
from dqn_ablation.config import CONFIGS
from dqn_ablation.replay import Batch, PrioritizedReplay, UniformReplay

OBS = (4, 10, 10)
NA = 6
DEVICE = torch.device("cpu")


def make_agent(name="base"):
    return DQNAgent(CONFIGS[name], OBS, NA, DEVICE, np.random.default_rng(0))


def make_batch(size=8, reward=1.0, done=0.0):
    return Batch(
        obs=np.zeros((size, *OBS), dtype=np.float32),
        actions=np.zeros(size, dtype=np.int64),
        rewards=np.full(size, reward, dtype=np.float32),
        next_obs=np.zeros((size, *OBS), dtype=np.float32),
        dones=np.full(size, done, dtype=np.float32),
        weights=np.ones(size, dtype=np.float32),
        indices=np.arange(size, dtype=np.int64),
    )


def test_act_returns_valid_action():
    agent = make_agent()
    action = agent.act(np.zeros(OBS, dtype=np.float32), epsilon=0.0)
    assert 0 <= action < NA


def test_epsilon_one_explores_more_than_one_action():
    agent = make_agent()
    obs = np.zeros(OBS, dtype=np.float32)
    actions = {agent.act(obs, epsilon=1.0) for _ in range(200)}
    assert len(actions) > 1


def test_epsilon_zero_is_deterministic():
    agent = make_agent()
    obs = np.zeros(OBS, dtype=np.float32)
    assert len({agent.act(obs, epsilon=0.0) for _ in range(20)}) == 1


def test_noisy_agent_ignores_epsilon():
    """NoisyNets replaces epsilon-greedy: epsilon=1 must not randomize a
    noisy agent whose noise is frozen."""
    agent = make_agent("noisy")
    agent.online.eval()
    obs = np.ones(OBS, dtype=np.float32)
    assert len({agent.act(obs, epsilon=1.0) for _ in range(50)}) == 1


def test_noisy_agent_explores_through_weight_noise_in_train_mode():
    """During training the noisy weights ARE the exploration. If act() forced
    eval mode, the noisy configs would never explore at all."""
    agent = make_agent("noisy")
    agent.online.train()
    obs = np.ones(OBS, dtype=np.float32)
    actions = set()
    for _ in range(300):
        agent.online.reset_noise()
        actions.add(agent.act(obs, epsilon=0.0))
    assert len(actions) > 1


def test_act_preserves_network_mode():
    agent = make_agent("noisy")
    obs = np.ones(OBS, dtype=np.float32)
    agent.online.train()
    agent.act(obs, epsilon=0.0)
    assert agent.online.training is True
    agent.online.eval()
    agent.act(obs, epsilon=0.0)
    assert agent.online.training is False


def test_per_config_builds_prioritized_buffer():
    assert isinstance(make_agent("per").make_buffer(), PrioritizedReplay)


def test_base_config_builds_uniform_buffer():
    buf = make_agent("base").make_buffer()
    assert isinstance(buf, UniformReplay)
    assert not isinstance(buf, PrioritizedReplay)


def test_loss_is_scalar_and_td_errors_are_per_sample():
    agent = make_agent()
    loss, td = agent.compute_loss(make_batch(8))
    assert loss.shape == ()
    assert td.shape == (8,)
    assert np.all(td >= 0)


def test_terminal_transitions_do_not_bootstrap():
    """With done=1 the target is exactly the reward, so a zero-reward
    terminal batch against a zeroed network gives zero loss."""
    agent = make_agent()
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.sync_target()
    loss, td = agent.compute_loss(make_batch(4, reward=0.0, done=1.0))
    assert np.allclose(td, 0.0, atol=1e-6)
    assert loss.item() < 1e-6


def test_terminal_ignores_large_bootstrap_value():
    agent = make_agent()
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.sync_target()
        agent.target.head[-1].bias.fill_(100.0)
    _, td = agent.compute_loss(make_batch(4, reward=2.0, done=1.0))
    assert np.allclose(td, 2.0, atol=1e-5)


def test_nonterminal_target_includes_discounted_bootstrap():
    """Zeroed network means Q = 0 everywhere, so target = reward + gamma*0,
    and the TD error equals the reward."""
    agent = make_agent()
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.sync_target()
    _, td = agent.compute_loss(make_batch(4, reward=2.0, done=0.0))
    assert np.allclose(td, 2.0, atol=1e-5)


def test_nstep_config_discounts_by_gamma_to_the_n():
    """n=3 must bootstrap with gamma**3. With a target net that outputs a
    constant c, target = r + gamma**3 * c."""
    agent = make_agent("nstep")
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
        agent.sync_target()
        agent.target.head[-1].bias.fill_(10.0)
    _, td = agent.compute_loss(make_batch(4, reward=1.0, done=0.0))
    expected = 1.0 + (0.99 ** 3) * 10.0
    assert np.allclose(td, expected, atol=1e-4)


def test_double_selects_with_online_and_evaluates_with_target():
    """Online prefers action 0, target values action 0 at 1 and action 1 at
    50. Vanilla DQN bootstraps from 50 (target's max); Double DQN must
    bootstrap from 1 (target's value of the online argmax)."""
    def rig(agent):
        with torch.no_grad():
            for p in agent.online.parameters():
                p.zero_()
            agent.sync_target()
            agent.online.head[-1].bias.copy_(torch.tensor([5.0, 0, 0, 0, 0, 0]))
            agent.target.head[-1].bias.copy_(torch.tensor([1.0, 50.0, 0, 0, 0, 0]))
        # predicted Q for action 0 = online bias[0] = 5
        return agent.compute_loss(make_batch(2, reward=0.0, done=0.0))[1]

    td_vanilla = rig(make_agent("base"))
    td_double = rig(make_agent("double"))
    assert np.allclose(td_vanilla, abs(0.99 * 50.0 - 5.0), atol=1e-4)
    assert np.allclose(td_double, abs(0.99 * 1.0 - 5.0), atol=1e-4)


def test_learn_changes_parameters():
    agent = make_agent()
    before = agent.online.head[-1].weight.detach().clone()
    agent.learn(make_batch(16, reward=5.0))
    assert not torch.allclose(before, agent.online.head[-1].weight)


def test_learn_does_not_change_target_network():
    agent = make_agent()
    before = agent.target.head[-1].weight.detach().clone()
    agent.learn(make_batch(16, reward=5.0))
    assert torch.allclose(before, agent.target.head[-1].weight)


def test_sync_target_copies_online_weights():
    agent = make_agent()
    agent.learn(make_batch(16, reward=5.0))
    agent.sync_target()
    for online, target in zip(agent.online.parameters(), agent.target.parameters()):
        assert torch.allclose(online, target)


def test_is_weights_scale_the_loss():
    """Halving every importance-sampling weight must halve the loss."""
    agent = make_agent("per")
    batch = make_batch(8, reward=3.0)
    full, _ = agent.compute_loss(batch)
    halved, _ = agent.compute_loss(batch._replace(weights=batch.weights * 0.5))
    assert np.isclose(halved.item(), full.item() * 0.5, rtol=1e-4)


def test_state_dict_roundtrip_preserves_predictions():
    a, b = make_agent(), make_agent()
    a.learn(make_batch(16, reward=5.0))
    b.load_state_dict(a.state_dict())
    obs = torch.zeros(1, *OBS)
    a.online.eval(); b.online.eval()
    with torch.no_grad():
        assert torch.allclose(a.online(obs), b.online(obs))


def test_all_seven_configs_construct_and_compute_loss():
    for name in CONFIGS:
        agent = make_agent(name)
        loss, td = agent.compute_loss(make_batch(8))
        assert np.isfinite(loss.item()), name
        assert np.all(np.isfinite(td)), name


def test_noisy_target_uses_its_own_resampled_noise():
    """Fortunato et al. bootstrap from a target network with independent
    noise. learn() resamples it; that only matters if the target is not
    frozen in eval mode."""
    agent = make_agent("noisy")
    x = torch.ones(1, *OBS)
    with torch.no_grad():
        a = agent.target(x)
        agent.target.reset_noise()
        b = agent.target(x)
    assert not torch.allclose(a, b)
    agent.sync_target()
    with torch.no_grad():
        c = agent.target(x)
        agent.target.reset_noise()
        assert not torch.allclose(c, agent.target(x))


def test_optimizer_uses_fused_adam_when_available():
    """Plain CPU Adam loops over parameter tensors in Python; the measured
    probe showed fused Adam is ~25% faster on this workload. Identical
    across configs, so it cannot bias the ablation."""
    agent = make_agent("all")
    assert agent.optimizer.defaults.get("fused") is True


def test_noisy_agent_explores_with_no_learning_steps_in_between():
    """Final review, Important #1: before learn_start nothing calls learn(),
    so act() itself must draw fresh noise, or the noisy configs fill their
    buffer with one fixed policy while epsilon configs act near-uniformly."""
    agent = make_agent("noisy")
    agent.online.train()
    obs = np.ones(OBS, dtype=np.float32)
    actions = {agent.act(obs, epsilon=0.0) for _ in range(300)}
    assert len(actions) > 1
