import torch
from dqn_ablation.networks import NoisyLinear, QNetwork

OBS = (4, 10, 10)
NA = 6


def test_qnetwork_output_shape():
    net = QNetwork(OBS, NA, dueling=False, noisy=False)
    out = net(torch.zeros(8, *OBS))
    assert out.shape == (8, NA)


def test_dueling_network_output_shape():
    net = QNetwork(OBS, NA, dueling=True, noisy=False)
    out = net(torch.zeros(8, *OBS))
    assert out.shape == (8, NA)


def test_dueling_head_reduces_to_value_when_advantages_constant():
    """With A(s, .) identical for every action, Q(s, a) must equal V(s)
    for all a, because the mean-subtraction cancels the advantage."""
    net = QNetwork(OBS, NA, dueling=True, noisy=False)
    with torch.no_grad():
        net.advantage[-1].weight.zero_()
        net.advantage[-1].bias.fill_(3.0)    # constant advantage
        net.value[-1].weight.zero_()
        net.value[-1].bias.fill_(1.5)        # V(s) = 1.5
    out = net(torch.zeros(2, *OBS))
    assert torch.allclose(out, torch.full((2, NA), 1.5), atol=1e-5)


def test_noisy_linear_is_deterministic_in_eval_mode():
    layer = NoisyLinear(16, 8)
    layer.eval()
    x = torch.randn(4, 16)
    assert torch.allclose(layer(x), layer(x))


def test_noisy_linear_varies_in_train_mode_after_reset_noise():
    layer = NoisyLinear(16, 8)
    layer.train()
    x = torch.randn(4, 16)
    a = layer(x)
    layer.reset_noise()
    b = layer(x)
    assert not torch.allclose(a, b)


def test_noisy_linear_eval_equals_mean_weights():
    layer = NoisyLinear(16, 8)
    layer.eval()
    x = torch.randn(4, 16)
    expected = torch.nn.functional.linear(x, layer.weight_mu, layer.bias_mu)
    assert torch.allclose(layer(x), expected, atol=1e-6)


def test_noisy_sigma_parameters_receive_gradient():
    layer = NoisyLinear(16, 8)
    layer.train()
    layer(torch.randn(4, 16)).sum().backward()
    assert layer.weight_sigma.grad is not None
    assert layer.weight_sigma.grad.abs().sum() > 0


def test_noisy_qnetwork_reset_noise_changes_output():
    net = QNetwork(OBS, NA, noisy=True, dueling=False)
    net.train()
    x = torch.ones(2, *OBS)
    a = net(x)
    net.reset_noise()
    assert not torch.allclose(a, net(x))


def test_non_noisy_qnetwork_reset_noise_is_noop():
    net = QNetwork(OBS, NA, noisy=False, dueling=False)
    net.train()
    x = torch.zeros(2, *OBS)
    a = net(x)
    net.reset_noise()
    assert torch.allclose(a, net(x))


def test_six_channel_input_works():
    net = QNetwork((6, 10, 10), NA, dueling=True, noisy=True)
    assert net(torch.zeros(3, 6, 10, 10)).shape == (3, NA)
