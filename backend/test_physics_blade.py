import numpy as np
import torch

from blade_surface import side_points
from check_blade_physics import blade_data, bowl, cold, hot, sizes, waves
from model import HeatNet
from physics_blade import (BI, THETA_ROOT, as_function_3d, gas_residual, heat_residual_3d,
                           normal_slope, root_residual, to_columns)


def random_columns(n=200):
    torch.manual_seed(0)
    return [torch.rand(n, 1) for i in range(4)]


def test_exact_solutions_have_zero_residual():
    x, y, z, t = random_columns()
    assert heat_residual_3d(waves, x, y, z, t).abs().max() < 1e-5
    assert heat_residual_3d(bowl, x, y, z, t).abs().max() < 1e-5


def test_wrong_function_has_known_residual():
    # x squared does not change in time and has curvature 2 in x only
    def f(x, y, z, t):
        return x ** 2

    x, y, z, t = random_columns()
    r = heat_residual_3d(f, x, y, z, t)
    assert torch.allclose(r, torch.full_like(r, -2.0))


def test_normal_slope_of_a_straight_ramp():
    # theta = 2x + 3y - z has gradient (2, 3, -1) everywhere, so the slope
    # along the normal is just normal . (2, 3, -1)
    def ramp(x, y, z, t):
        return 2 * x + 3 * y - z

    pts, normals = side_points(300)
    x, y, z = to_columns(pts)
    n = torch.tensor(normals, dtype=torch.float32)
    dn, theta = normal_slope(ramp, x, y, z, torch.zeros_like(x), n)
    expected = n @ torch.tensor([[2.0], [3.0], [-1.0]])
    assert torch.allclose(dn, expected, atol=1e-5)


def test_blade_as_hot_as_the_gas_takes_in_no_heat():
    data = blade_data(200, 200, 50, 50)
    pde, gas, root = sizes(hot, data)
    assert pde == 0 and gas == 0
    # but it is the wrong temperature at the root
    assert abs(root - (1 - THETA_ROOT)) < 1e-6


def test_cold_blade_breaks_the_gas_condition_by_the_biot_number():
    data = blade_data(200, 200, 50, 50)
    r = gas_residual(cold, *data["gas"], data["normals"])
    assert torch.allclose(r, torch.full_like(r, -BI))


def test_root_residual_is_zero_at_the_root_temperature():
    def f(x, y, z, t):
        return torch.full_like(x, THETA_ROOT)

    x, y, z, t = random_columns(20)
    assert root_residual(f, x, y, z, t).abs().max() < 1e-7


def test_to_columns():
    cols = to_columns(np.arange(12.0).reshape(3, 4))
    assert len(cols) == 4
    assert cols[0].shape == (3, 1) and cols[0].dtype == torch.float32
    assert cols[3][:, 0].tolist() == [3.0, 7.0, 11.0]


def test_all_three_residuals_can_train_the_network():
    torch.manual_seed(0)
    net = HeatNet(in_dim=4)
    f = as_function_3d(net)
    data = blade_data(100, 100, 20, 20)
    pde = heat_residual_3d(f, *data["inside"])
    gas = gas_residual(f, *data["gas"], data["normals"])
    root = root_residual(f, *data["root"])
    assert pde.shape == (100, 1) and gas.shape == (120, 1) and root.shape == (20, 1)
    loss = (pde ** 2).mean() + (gas ** 2).mean() + (root ** 2).mean()
    loss.backward()
    # every weight should get a gradient, the last bias too this time,
    # because the gas and root conditions use theta itself
    for p in net.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0
