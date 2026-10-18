import numpy as np
from dqn_ablation.replay import NStepBuffer

GAMMA = 0.9


def obs(i):
    return np.full((1, 2, 2), float(i), dtype=np.float32)


def test_emits_nothing_until_n_transitions_seen():
    buf = NStepBuffer(n=3, gamma=GAMMA)
    assert buf.push(obs(0), 0, 1.0, obs(1), False) == []
    assert buf.push(obs(1), 1, 1.0, obs(2), False) == []
    out = buf.push(obs(2), 2, 1.0, obs(3), False)
    assert len(out) == 1


def test_three_step_return_is_discounted_sum():
    """Hand-computed: r = 1 + 0.9*2 + 0.81*3 = 1 + 1.8 + 2.43 = 5.23"""
    buf = NStepBuffer(n=3, gamma=GAMMA)
    buf.push(obs(0), 0, 1.0, obs(1), False)
    buf.push(obs(1), 1, 2.0, obs(2), False)
    out = buf.push(obs(2), 2, 3.0, obs(3), False)
    assert len(out) == 1
    t = out[0]
    assert np.isclose(t.reward, 5.23)
    assert t.action == 0                       # action of the FIRST transition
    assert np.allclose(t.obs, obs(0))
    assert np.allclose(t.next_obs, obs(3))     # state n steps later
    assert t.done is False


def test_sliding_window_emits_one_per_step_after_warmup():
    buf = NStepBuffer(n=3, gamma=GAMMA)
    for i in range(3):
        buf.push(obs(i), i, 1.0, obs(i + 1), False)
    out = buf.push(obs(3), 3, 1.0, obs(4), False)
    assert len(out) == 1
    assert np.allclose(out[0].obs, obs(1))
    assert np.allclose(out[0].next_obs, obs(4))


def test_n_equals_one_passes_transitions_through_unchanged():
    buf = NStepBuffer(n=1, gamma=GAMMA)
    out = buf.push(obs(0), 2, 1.5, obs(1), False)
    assert len(out) == 1
    assert np.isclose(out[0].reward, 1.5)
    assert out[0].action == 2


def test_n_equals_one_terminal_transition_is_emitted_once():
    buf = NStepBuffer(n=1, gamma=GAMMA)
    out = buf.push(obs(0), 0, 1.0, obs(1), True) + buf.flush()
    assert len(out) == 1
    assert out[0].done is True


# Review Focus item 3: n-step must not bootstrap across an episode boundary.
def test_terminal_flush_emits_shorter_horizons_marked_done():
    """Episode ends after 2 transitions with n=3. Both must be emitted with
    done=True so the training loop does not bootstrap past termination."""
    buf = NStepBuffer(n=3, gamma=GAMMA)
    buf.push(obs(0), 0, 1.0, obs(1), False)
    out = buf.push(obs(1), 1, 2.0, obs(2), True)
    out = out + buf.flush()
    assert len(out) == 2
    assert all(t.done is True for t in out)
    # First: 1 + 0.9*2 = 2.8   Second: 2.0
    assert np.isclose(out[0].reward, 2.8)
    assert np.isclose(out[1].reward, 2.0)


def test_terminal_after_full_window_emits_every_pending_transition():
    """Episode of 4 steps with n=3: one transition emitted mid-episode,
    then three more at termination, so all four starting states appear."""
    buf = NStepBuffer(n=3, gamma=GAMMA)
    out = []
    for i in range(3):
        out += buf.push(obs(i), i, 1.0, obs(i + 1), False)
    out += buf.push(obs(3), 3, 1.0, obs(4), True)
    out += buf.flush()
    starts = [float(t.obs.flat[0]) for t in out]
    assert starts == [0.0, 1.0, 2.0, 3.0]
    assert out[0].done is False
    assert all(t.done is True for t in out[1:])


def test_buffer_is_empty_after_flush():
    buf = NStepBuffer(n=3, gamma=GAMMA)
    buf.push(obs(0), 0, 1.0, obs(1), True)
    buf.flush()
    assert buf.flush() == []


def test_new_episode_after_flush_does_not_mix_states():
    buf = NStepBuffer(n=3, gamma=GAMMA)
    buf.push(obs(0), 0, 5.0, obs(1), True)
    buf.flush()
    buf.push(obs(10), 0, 1.0, obs(11), False)
    buf.push(obs(11), 1, 1.0, obs(12), False)
    out = buf.push(obs(12), 2, 1.0, obs(13), False)
    assert np.allclose(out[0].obs, obs(10))    # not obs(0) from the old episode
