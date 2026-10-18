import numpy as np
import pytest
from dqn_ablation.replay import UniformReplay

OBS_SHAPE = (1, 2, 2)


def make_buffer(capacity=10, seed=0):
    return UniformReplay(capacity, OBS_SHAPE, np.random.default_rng(seed))


def obs(i):
    return np.full(OBS_SHAPE, float(i), dtype=np.float32)


def fill(buf, n, start=0):
    for i in range(start, start + n):
        buf.add(obs(i), i % 3, float(i), obs(i + 1), False)


def test_length_tracks_additions():
    buf = make_buffer()
    assert len(buf) == 0
    fill(buf, 4)
    assert len(buf) == 4


def test_capacity_caps_length_at_wraparound():
    buf = make_buffer(capacity=5)
    fill(buf, 12)
    assert len(buf) == 5


def test_wraparound_overwrites_oldest_first():
    buf = make_buffer(capacity=3)
    fill(buf, 5)                       # obs 0..4, keeps 2, 3, 4
    kept = sorted(float(o.flat[0]) for o in buf.sample(200).obs)
    assert set(kept) == {2.0, 3.0, 4.0}


def test_sample_shapes():
    buf = make_buffer(capacity=20)
    fill(buf, 20)
    batch = buf.sample(8)
    assert batch.obs.shape == (8, *OBS_SHAPE)
    assert batch.next_obs.shape == (8, *OBS_SHAPE)
    assert batch.actions.shape == (8,)
    assert batch.rewards.shape == (8,)
    assert batch.dones.shape == (8,)
    assert batch.weights.shape == (8,)
    assert batch.indices.shape == (8,)


def test_uniform_weights_are_all_ones():
    buf = make_buffer(capacity=20)
    fill(buf, 20)
    assert np.allclose(buf.sample(8).weights, 1.0)


def test_update_priorities_is_a_noop_for_uniform():
    buf = make_buffer(capacity=20)
    fill(buf, 20)
    batch = buf.sample(4)
    buf.update_priorities(batch.indices, np.ones(4))   # must not raise


def test_transitions_stay_aligned():
    """obs i must always arrive alongside reward i and next_obs i+1."""
    buf = make_buffer(capacity=50)
    fill(buf, 50)
    batch = buf.sample(16)
    for o, r, n in zip(batch.obs, batch.rewards, batch.next_obs):
        i = float(o.flat[0])
        assert np.isclose(r, i)
        assert np.isclose(float(n.flat[0]), i + 1)


def test_state_dict_roundtrip_preserves_contents():
    buf = make_buffer(capacity=10, seed=1)
    fill(buf, 7)
    restored = make_buffer(capacity=10, seed=1)
    restored.load_state_dict(buf.state_dict())
    assert len(restored) == len(buf)
    a, b = buf.sample(5), restored.sample(5)
    assert np.allclose(a.obs, b.obs)


def test_sampling_from_empty_buffer_raises():
    with pytest.raises(ValueError):
        make_buffer().sample(4)


def test_storage_is_uint8_but_samples_are_float32():
    """uint8 storage keeps a 100K buffer at 80 MB instead of 320 MB, which
    is what makes checkpoints small enough to move between Kaggle sessions.
    The network must still receive float32."""
    buf = make_buffer(capacity=8)
    fill(buf, 8)
    assert buf._obs.dtype == np.uint8
    batch = buf.sample(4)
    assert batch.obs.dtype == np.float32
    assert batch.next_obs.dtype == np.float32


def test_binary_observations_survive_the_uint8_roundtrip():
    """MinAtar states are boolean planes, so uint8 storage must be lossless."""
    buf = make_buffer(capacity=4)
    original = np.zeros(OBS_SHAPE, dtype=np.float32)
    original[0, 0, 1] = 1.0
    original[0, 1, 0] = 1.0
    buf.add(original, 0, 0.0, original, False)
    assert np.array_equal(buf.sample(1).obs[0], original)
