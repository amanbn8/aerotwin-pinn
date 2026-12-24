import math

import torch

from blade_points import inside_points
from check_blade_physics import blade_data
from model import HeatNet
from physics_blade import cold_start_function, heat_residual_3d
from train_blade import T_END, at_time, blade_loss, make_function, train
from train_blade_cold import check, start_error


class One(torch.nn.Module):
    # a "network" that always answers 1, so only the ramp is left
    def forward(self, xt):
        return torch.ones(len(xt), 1) + 0 * xt[:, :1]


def small_data():
    data = blade_data(n_inside=300, n_skin=200, n_tip=40, n_root=60, t_end=T_END)
    start, kept = inside_points(100, seed=10)
    data["start"] = at_time(start, 0.0)
    return data


def test_cold_start_is_zero_at_t_0_for_any_network():
    torch.manual_seed(3)
    f = cold_start_function(HeatNet(in_dim=4), t_scale=T_END, rise=0.3)
    x, y, z = [torch.rand(20, 1) for i in range(3)]
    assert (f(x, y, z, torch.zeros(20, 1)) == 0).all()


def test_ramp_reaches_95_percent_after_three_rises():
    f = cold_start_function(One(), t_scale=T_END, rise=0.2)
    x = torch.zeros(1, 1)
    value = f(x, x, x, torch.full((1, 1), 3 * 0.2 * T_END)).item()
    assert abs(value - (1 - math.exp(-3))) < 1e-6


def test_pde_residual_goes_through_the_ramp():
    # with the network stuck at 1, theta = 1 - exp(-s / rise) everywhere, so
    # the residual is just its time derivative exp(-s / rise) / (rise * T_END)
    rise = 0.5
    f = cold_start_function(One(), t_scale=T_END, rise=rise)
    x, y, z = [torch.rand(10, 1) for i in range(3)]
    t = T_END * torch.rand(10, 1)
    r = heat_residual_3d(f, x, y, z, t)
    expected = torch.exp(-t / T_END / rise) / (rise * T_END)
    assert torch.allclose(r, expected, rtol=1e-4)


def test_start_part_of_the_loss_is_zero_with_the_ramp():
    torch.manual_seed(0)
    f = make_function(HeatNet(in_dim=4), rise=1.0)
    parts = blade_loss(f, small_data())
    assert parts[3].item() == 0
    assert parts[1].item() > 0


def test_make_function_without_rise_is_the_plain_network():
    torch.manual_seed(0)
    net = HeatNet(in_dim=4)
    x, y, z = [torch.rand(5, 1) for i in range(3)]
    t = torch.zeros(5, 1)
    assert torch.allclose(make_function(net)(x, y, z, t), net(torch.cat([x, y, z, t], dim=1)))


def test_short_training_with_the_ramp_brings_the_gas_part_down():
    # it comes down slower than without the ramp (there it drops 10 times in
    # 300 steps), so this only asks for a half
    net, history = train(steps=300, print_every=0, data=small_data(), rise=1.0)
    assert history[-1][1] < history[0][1] / 2
    assert history[-1][3] == 0


def test_check_and_start_error_shapes():
    torch.manual_seed(0)
    f = make_function(HeatNet(in_dim=4), rise=1.0)
    rows = check(f, n=200)
    assert len(rows) == 5 and len(rows[0]) == 4
    inside, skin = start_error(f, n=200)
    assert abs(inside).max() == 0 and abs(skin).max() == 0
