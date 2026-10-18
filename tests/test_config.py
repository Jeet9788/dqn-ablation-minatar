import pytest
from dqn_ablation.config import CONFIGS, AblationConfig


def test_exactly_seven_configs():
    assert set(CONFIGS) == {"base", "double", "dueling", "per", "nstep", "noisy", "all"}


def test_base_has_no_components():
    base = CONFIGS["base"]
    assert not base.double and not base.dueling and not base.per and not base.noisy
    assert base.nstep == 1


def test_each_single_config_enables_exactly_one_component():
    # Each named config differs from base in exactly one component.
    for name, flag in [("double", "double"), ("dueling", "dueling"),
                       ("per", "per"), ("noisy", "noisy")]:
        cfg = CONFIGS[name]
        enabled = [cfg.double, cfg.dueling, cfg.per, cfg.noisy]
        assert sum(enabled) == 1, f"{name} enables {sum(enabled)} components"
        assert getattr(cfg, flag) is True
        assert cfg.nstep == 1


def test_nstep_config_only_changes_n():
    cfg = CONFIGS["nstep"]
    assert cfg.nstep == 3
    assert not cfg.double and not cfg.dueling and not cfg.per and not cfg.noisy


def test_all_config_enables_everything():
    cfg = CONFIGS["all"]
    assert cfg.double and cfg.dueling and cfg.per and cfg.noisy
    assert cfg.nstep == 3


def test_shared_hyperparameters_identical_across_configs():
    # The ablation is only valid if every config shares these exactly.
    shared = ["gamma", "lr", "batch_size", "buffer_capacity", "learn_start",
              "target_sync", "eval_every", "eval_episodes"]
    reference = CONFIGS["base"]
    for name, cfg in CONFIGS.items():
        for field in shared:
            assert getattr(cfg, field) == getattr(reference, field), \
                f"{name}.{field} differs from base"


# Review Focus item 4: noisy configs must not also use epsilon-greedy.
@pytest.mark.parametrize("name", ["base", "double", "dueling", "per", "nstep"])
def test_non_noisy_configs_use_epsilon(name):
    assert CONFIGS[name].uses_epsilon is True


@pytest.mark.parametrize("name", ["noisy", "all"])
def test_noisy_configs_do_not_use_epsilon(name):
    assert CONFIGS[name].uses_epsilon is False


def test_config_is_frozen():
    with pytest.raises(Exception):
        CONFIGS["base"].gamma = 0.5
