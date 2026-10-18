import numpy as np
import pytest
from dqn_ablation.replay import PrioritizedReplay, SumTree

OBS_SHAPE = (1, 2, 2)


def obs(i):
    return np.full(OBS_SHAPE, float(i), dtype=np.float32)


def make_buffer(capacity=16, seed=0, alpha=0.5):
    return PrioritizedReplay(capacity, OBS_SHAPE, np.random.default_rng(seed), alpha=alpha)


def fill(buf, n):
    for i in range(n):
        buf.add(obs(i), i % 3, float(i), obs(i + 1), False)


# --- SumTree -------------------------------------------------------------

def test_sumtree_total_is_sum_of_priorities():
    tree = SumTree(4)
    for i, p in enumerate([1.0, 2.0, 3.0, 4.0]):
        tree.set(i, p)
    assert np.isclose(tree.total(), 10.0)


def test_sumtree_find_returns_correct_interval():
    tree = SumTree(4)
    for i, p in enumerate([1.0, 2.0, 3.0, 4.0]):
        tree.set(i, p)
    # Cumulative boundaries: [0,1) -> 0, [1,3) -> 1, [3,6) -> 2, [6,10) -> 3
    assert tree.find(0.5) == 0
    assert tree.find(2.0) == 1
    assert tree.find(4.0) == 2
    assert tree.find(9.9) == 3


def test_sumtree_works_for_non_power_of_two_capacity():
    tree = SumTree(5)
    for i, p in enumerate([1.0, 1.0, 1.0, 1.0, 6.0]):
        tree.set(i, p)
    assert np.isclose(tree.total(), 10.0)
    assert tree.find(0.5) == 0
    assert tree.find(4.5) == 4
    assert tree.find(9.9) == 4


def test_sumtree_set_updates_total():
    tree = SumTree(4)
    tree.set(0, 5.0)
    tree.set(0, 2.0)
    assert np.isclose(tree.total(), 2.0)


def test_sumtree_max_priority():
    tree = SumTree(4)
    for i, p in enumerate([1.0, 7.0, 3.0, 2.0]):
        tree.set(i, p)
    assert np.isclose(tree.max_priority(), 7.0)


# --- Sampling distribution ----------------------------------------------

def test_sampling_follows_priorities():
    """Index 0 gets priority 9, index 1 gets priority 1 (alpha=1), so index 0
    should be drawn roughly 9x as often."""
    buf = make_buffer(capacity=2, alpha=1.0)
    buf.add(obs(0), 0, 0.0, obs(1), False)
    buf.add(obs(1), 0, 0.0, obs(2), False)
    buf.update_priorities(np.array([0, 1]), np.array([9.0, 1.0]))

    counts = np.zeros(2)
    for _ in range(400):
        for idx in buf.sample(8).indices:
            counts[idx] += 1
    ratio = counts[0] / counts[1]
    assert 6.0 < ratio < 13.0, f"ratio {ratio} not near 9"


def test_new_transitions_get_max_priority():
    """Unseen transitions must be sampled at least once, so they enter with
    the current maximum priority rather than zero."""
    buf = make_buffer(capacity=8, alpha=1.0)
    fill(buf, 4)
    buf.update_priorities(np.array([0, 1, 2, 3]), np.array([0.1, 0.1, 0.1, 0.1]))
    buf.add(obs(99), 0, 0.0, obs(100), False)
    seen = set()
    for _ in range(100):
        seen.update(buf.sample(4).indices.tolist())
    assert 4 in seen


def test_overwritten_slot_takes_new_priority_not_stale_one():
    """At wraparound a slot is reused; its priority must be the new entry's
    (current max), not whatever the evicted transition had."""
    buf = make_buffer(capacity=2, alpha=1.0)
    fill(buf, 2)
    buf.update_priorities(np.array([0, 1]), np.array([0.001, 5.0]))
    buf.add(obs(7), 0, 0.0, obs(8), False)    # overwrites slot 0
    leaf = buf.tree.get(0)
    assert np.isclose(leaf, buf.tree.max_priority())


# --- Importance sampling weights ----------------------------------------

def test_is_weights_are_positive_and_normalized_to_one_max():
    buf = make_buffer(capacity=16, alpha=1.0)
    fill(buf, 16)
    buf.update_priorities(np.arange(16), np.linspace(0.1, 5.0, 16))
    buf.set_beta(0.6)
    weights = buf.sample(16).weights
    assert np.all(weights > 0)
    assert np.isclose(weights.max(), 1.0)


def test_higher_priority_gets_lower_is_weight():
    """IS weights correct for the bias that priority sampling introduces, so
    the most-sampled transition must be down-weighted the most."""
    buf = make_buffer(capacity=2, alpha=1.0)
    buf.add(obs(0), 0, 0.0, obs(1), False)
    buf.add(obs(1), 0, 0.0, obs(2), False)
    buf.update_priorities(np.array([0, 1]), np.array([9.0, 1.0]))
    buf.set_beta(1.0)
    batch = buf.sample(64)
    w_high = batch.weights[batch.indices == 0]
    w_low = batch.weights[batch.indices == 1]
    assert w_high.max() < w_low.max()


def test_is_weight_values_match_formula():
    """beta=1, priorities 9 and 1: P = 0.9, 0.1; N=2. w = (N*P)^-1 = 1/1.8,
    1/0.2 -> normalized by max: 0.111..., 1.0."""
    buf = make_buffer(capacity=2, alpha=1.0, seed=3)
    buf.add(obs(0), 0, 0.0, obs(1), False)
    buf.add(obs(1), 0, 0.0, obs(2), False)
    buf.update_priorities(np.array([0, 1]), np.array([9.0, 1.0]))
    buf.set_beta(1.0)
    batch = buf.sample(64)
    assert np.allclose(batch.weights[batch.indices == 0], 1 / 9, rtol=1e-4)
    assert np.allclose(batch.weights[batch.indices == 1], 1.0, rtol=1e-4)


def test_beta_zero_gives_uniform_weights():
    buf = make_buffer(capacity=8, alpha=1.0)
    fill(buf, 8)
    buf.update_priorities(np.arange(8), np.linspace(0.1, 5.0, 8))
    buf.set_beta(0.0)
    assert np.allclose(buf.sample(8).weights, 1.0)


# --- Review Focus item 2: degenerate buffer states ----------------------

def test_sampling_with_single_transition_does_not_crash():
    buf = make_buffer(capacity=8)
    buf.add(obs(0), 0, 0.0, obs(1), False)
    batch = buf.sample(4)
    assert batch.obs.shape == (4, *OBS_SHAPE)
    assert np.all(batch.indices == 0)


def test_all_zero_td_errors_do_not_produce_zero_total_priority():
    """A zero-priority tree would divide by zero when sampling. The epsilon
    floor must keep every priority strictly positive."""
    buf = make_buffer(capacity=8)
    fill(buf, 8)
    buf.update_priorities(np.arange(8), np.zeros(8))
    assert buf.tree.total() > 0
    batch = buf.sample(4)              # must not raise or hang
    assert np.all(np.isfinite(batch.weights))


def test_sampling_from_empty_prioritized_buffer_raises():
    with pytest.raises(ValueError):
        make_buffer().sample(4)


def test_sampled_indices_always_within_current_size():
    buf = make_buffer(capacity=64)
    fill(buf, 5)
    for _ in range(50):
        assert np.all(buf.sample(8).indices < 5)


def test_negative_td_errors_are_handled_as_magnitudes():
    buf = make_buffer(capacity=8, alpha=1.0)
    fill(buf, 8)
    buf.update_priorities(np.arange(8), np.full(8, -4.0))
    assert buf.tree.total() > 0
    assert np.all(np.isfinite(buf.sample(4).weights))


def test_state_dict_roundtrip_preserves_priorities():
    buf = make_buffer(capacity=8, seed=5, alpha=1.0)
    fill(buf, 8)
    buf.update_priorities(np.arange(8), np.linspace(0.1, 5.0, 8))
    buf.set_beta(0.7)
    restored = make_buffer(capacity=8, seed=5, alpha=1.0)
    restored.load_state_dict(buf.state_dict())
    assert np.isclose(restored.tree.total(), buf.tree.total())
    assert restored.beta == 0.7
