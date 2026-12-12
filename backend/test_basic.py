import torch

from fit_rod import grid_error, train
from model import HeatNet
from rod_exact import rod_exact


def test_output_shape():
    net = HeatNet()
    out = net(torch.rand(10, 2))
    assert out.shape == (10, 1)


def test_works_for_blade_inputs():
    # (x, y, z, t) -> theta, needed later for the 3D blade
    net = HeatNet(in_dim=4)
    out = net(torch.rand(5, 4))
    assert out.shape == (5, 1)


def test_exact_solution_conditions():
    x = torch.linspace(0, 1, 50)
    t = torch.linspace(0, 0.3, 50)
    zero = torch.zeros(50)
    # both ends stay at 0
    assert rod_exact(zero, t).abs().max() < 1e-6
    assert rod_exact(zero + 1, t).abs().max() < 1e-6
    # at t = 0 it is sin(pi x)
    assert torch.allclose(rod_exact(x, zero), torch.sin(torch.pi * x))


def test_network_can_fit_rod():
    net = train(steps=1500)
    max_err, rel_l2 = grid_error(net)
    assert rel_l2 < 0.05
