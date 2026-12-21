import torch

from blade_points import exact_volume, inside_points
from check_blade_physics import blade_data, bowl
from model import HeatNet
from physics_blade import as_function_3d
from train_blade import T_END, at_time, blade_loss, heat_balance, train, training_points


def small_data():
    data = blade_data(n_inside=300, n_skin=200, n_tip=40, n_root=60, t_end=T_END)
    start, kept = inside_points(100, seed=10)
    data["start"] = at_time(start, 0.0)
    return data


def test_training_points_are_inside_the_time_window():
    data = training_points()
    for name in ["inside", "gas", "root"]:
        t = data[name][3]
        assert t.min() >= 0 and t.max() <= T_END
    assert (data["start"][3] == 0).all()
    assert data["normals"].shape == (len(data["gas"][0]), 3)


def test_time_scale_only_changes_what_the_network_sees():
    torch.manual_seed(0)
    net = HeatNet(in_dim=4)
    x, y, z, t = [torch.rand(10, 1) for i in range(4)]
    a = as_function_3d(net, t_scale=0.05)(x, y, z, 0.05 * t)
    b = as_function_3d(net)(x, y, z, t)
    assert torch.allclose(a, b, atol=1e-6)


def test_loss_parts_are_positive_numbers():
    torch.manual_seed(0)
    f = as_function_3d(HeatNet(in_dim=4), t_scale=T_END)
    parts = blade_loss(f, small_data())
    assert len(parts) == 4
    for part in parts:
        assert part.dim() == 0 and part.item() >= 0


def test_heat_balance_on_a_known_function():
    # the bowl rises at 6 per unit time everywhere, so the heat building up
    # is 6 x volume, and the heat coming in through the surface must match
    rate, flow = heat_balance(bowl, 0.0, n=4000)
    assert abs(rate - 6 * exact_volume()) < 1e-4
    assert abs(flow - rate) / rate < 0.05


def test_short_training_brings_the_gas_part_down():
    net, history = train(steps=300, print_every=0, data=small_data())
    assert history[-1][1] < history[0][1] / 10
