import math

import torch

from model import HeatNet
from physics import as_function, heat_residual
from rod_exact import rod_exact


def random_points(n=200):
    torch.manual_seed(0)
    x = torch.rand(n, 1)
    t = torch.rand(n, 1) * 0.3
    return x, t


def test_exact_solution_has_zero_residual():
    x, t = random_points()
    r = heat_residual(rod_exact, x, t)
    assert r.abs().max() < 1e-3


def test_wrong_function_has_known_residual():
    # sin(pi x) does not change in time, so theta_t = 0
    # and r = -theta_xx = pi^2 sin(pi x)
    def f(x, t):
        return torch.sin(math.pi * x) + 0 * t

    x, t = random_points()
    r = heat_residual(f, x, t)
    expected = math.pi ** 2 * torch.sin(math.pi * x)
    assert torch.allclose(r, expected, atol=1e-3)


def test_residual_shape_for_network():
    net = HeatNet()
    x, t = random_points(50)
    r = heat_residual(as_function(net), x, t)
    assert r.shape == (50, 1)


def test_residual_can_be_used_as_loss():
    # the residual has to pass gradients back to the weights,
    # otherwise it cannot be trained on in week 2
    net = HeatNet()
    x, t = random_points(50)
    loss = (heat_residual(as_function(net), x, t) ** 2).mean()
    loss.backward()
    params = list(net.parameters())
    grads = [p.grad for p in params if p.grad is not None]
    # the last bias only shifts theta up or down, so it disappears when
    # you differentiate and gets no gradient. everything else should get one
    assert len(grads) == len(params) - 1
    assert sum(g.abs().sum() for g in grads) > 0
