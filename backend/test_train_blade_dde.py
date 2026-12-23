import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import numpy as np
import torch

from check_blade_physics import bowl, waves
from physics_blade import BI, THETA_ROOT, heat_residual_3d, to_columns
from train_blade import T_END, WEIGHTS
from train_blade_dde import (N_INSIDE, N_ROOT, N_SKIN, N_START, N_TIP, as_function, blade_geometry,
                             build_model, gas_heating, on_gas, on_root, pde, scale_time, train)


def test_geometry_knows_its_surface_points_and_normals():
    geom = blade_geometry()
    assert geom.points.shape == (N_INSIDE, 3)
    assert geom.boundary_points.shape == (N_SKIN + N_TIP + N_ROOT, 3)
    some = geom.boundary_points[::50]
    assert geom.on_boundary(some).all()
    assert not geom.on_boundary(geom.points[:50]).any()
    normals = geom.boundary_normal(some)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)


def test_root_and_gas_split_the_surface_between_them():
    geom = blade_geometry()
    root = [on_root(p, True) for p in geom.boundary_points]
    gas = [on_gas(p, True) for p in geom.boundary_points]
    assert sum(root) == N_ROOT and sum(gas) == N_SKIN + N_TIP
    assert not on_root(geom.boundary_points[-1], False)
    # the root normals point straight down
    assert np.allclose(geom.boundary_normal(geom.boundary_points[-N_ROOT:]), [0, -1, 0])


def test_deepxde_pde_matches_my_own_residual():
    # the same function through both pieces of code should give the same residual
    rng = np.random.default_rng(0)
    points = rng.random((30, 4)).astype(np.float32)
    for func in [waves, bowl]:
        x = torch.tensor(points, requires_grad=True)
        theta = func(x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4])
        from_deepxde = pde(x, theta).detach()
        mine = heat_residual_3d(func, *to_columns(points)).detach()
        assert torch.allclose(from_deepxde, mine, atol=1e-4)


def test_gas_heating_is_zero_when_the_skin_is_as_hot_as_the_gas():
    theta = torch.tensor([[1.0], [0.0]])
    out = gas_heating(None, theta)
    assert out[0].item() == 0 and abs(out[1].item() - BI) < 1e-6


def test_time_scaling_only_touches_the_time_column():
    x = torch.rand(5, 4)
    out = scale_time(x)
    assert torch.equal(out[:, :3], x[:, :3])
    assert torch.allclose(out[:, 3], x[:, 3] / T_END)


def test_model_has_the_right_number_of_points_in_each_part():
    data = build_model().data
    assert data.num_bcs == [N_SKIN + N_TIP, N_ROOT, N_START]
    # all times are inside the window, and the start points are at t = 0
    assert data.train_x[:, 3].min() >= 0 and data.train_x[:, 3].max() <= T_END + 1e-6
    start = data.train_x[N_SKIN + N_TIP + N_ROOT:N_SKIN + N_TIP + N_ROOT + N_START]
    assert (start[:, 3] == 0).all()


def test_short_training_brings_the_gas_part_down():
    model, history = train(steps=300, display_every=300)
    first, last = history.loss_train[0], history.loss_train[-1]
    assert len(first) == len(WEIGHTS)
    assert last[1] < first[1] / 10
    # the network can be used like my own one
    f = as_function(model.net)
    out = f(*to_columns(np.array([[0.0, 1.0, 0.05, 0.01]])))
    assert out.shape == (1, 1)
