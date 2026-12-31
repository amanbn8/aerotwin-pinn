import math

import numpy as np
import torch

from blade_sensors import N_READINGS, SENSORS, sensor_points
from model import HeatNet
from physics_blade import BI, heat_residual_3d, to_columns
from train_blade import T_END, training_points
from train_blade_k import k_loss, sensor_data, sensor_misfit, train_k

DATA = training_points()
DATA["sensors"] = sensor_data()


def waves(c):
    # solves theta_t = c * (theta_xx + theta_yy + theta_zz) exactly
    def f(x, y, z, t):
        return torch.exp(-3 * c * t) * torch.sin(x) * torch.sin(y) * torch.sin(z)
    return f


def some_points(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return to_columns(rng.uniform(0.2, 1.2, (n, 4)))


def test_heat_equation_with_another_k():
    x, y, z, t = some_points()
    assert heat_residual_3d(waves(2.0), x, y, z, t, c=2.0).abs().max() < 1e-5
    # the same function does not fit a blade with the conductivity of the notes
    assert heat_residual_3d(waves(2.0), x, y, z, t).abs().mean() > 0.01


def test_gas_part_is_a_heat_flow_balance():
    # theta = 1 + m x: the slope out of the surface is m times the x part
    # of the normal, so the gas part can be worked out by hand for any c
    m, c = 0.3, 2.0

    def f(x, y, z, t):
        return 1 + m * x + 0 * t

    x = DATA["gas"][0]
    by_hand = ((c * m * DATA["normals"][:, 0:1] + BI * m * x) ** 2).mean().item()
    assert abs(k_loss(f, DATA, c)[1].item() - by_hand) < 1e-5 * by_hand

    # a blade that is at the gas temperature everywhere takes no heat, for any c
    def hot(x, y, z, t):
        return 1 + 0 * x + 0 * t

    for c in [0.5, 2.0]:
        parts = k_loss(hot, DATA, c)
        assert parts[0].item() < 1e-10 and parts[1].item() < 1e-10


def test_sensor_data_is_one_row_for_each_reading():
    at_sensors, measured = DATA["sensors"]
    n = N_READINGS * len(SENSORS)
    assert len(at_sensors) == 4
    assert all(column.shape == (n, 1) for column in at_sensors)
    assert measured.shape == (n, 1)
    x, y, z, t = [column[:, 0].cpu().numpy() for column in at_sensors]
    assert t.min() > 0 and t.max() < T_END + 1e-6
    # the first 20 rows are sensor 1, in one place, within a cube of where it was put
    first = np.array([x[:N_READINGS], y[:N_READINGS], z[:N_READINGS]]).T
    assert np.abs(first - first[0]).max() == 0
    assert np.abs(first[0] - sensor_points()[0]).max() < 0.011
    # theta of the readings: cold is 0, the gas is 1, the noise can go a bit over
    assert measured.min() > 0 and measured.max() < 1.05


def test_data_part_is_the_gap_to_the_readings():
    at_sensors, measured = DATA["sensors"]

    def half(x, y, z, t):
        return 0.5 + 0 * x

    parts = k_loss(half, DATA, 1.0)
    assert len(parts) == 5
    assert abs(parts[4].item() - ((0.5 - measured) ** 2).mean().item()) < 1e-6
    # start part: 0.5 everywhere at t = 0 is 0.25 away from cold, squared
    assert abs(parts[3].item() - 0.25) < 1e-6


def test_k_goes_to_the_value_the_function_was_made_with():
    # no network here: a function that is exact for c = 1.5, and only log(c)
    # is trained on the heat equation part
    x, y, z, t = some_points()
    log_c = torch.tensor(math.log(0.5), requires_grad=True)
    opt = torch.optim.Adam([log_c], lr=0.05)
    for step in range(300):
        opt.zero_grad()
        loss = (heat_residual_3d(waves(1.5), x, y, z, t, c=torch.exp(log_c)) ** 2).mean()
        loss.backward()
        opt.step()
    assert abs(math.exp(log_c.item()) - 1.5) < 0.01


def test_short_training_run():
    net, k, history = train_k(5.7, steps=30, print_every=0, data=DATA)
    assert history.shape == (30, 6)
    assert abs(history[0, 5] - 5.7) < 1e-4
    # k has moved and is still a sensible number
    assert k != 5.7 and 3 < k < 12
    assert np.isfinite(history).all()
    # the same seed gives the same run again
    again = train_k(5.7, steps=30, print_every=0, data=DATA)[1]
    assert again == k
    # another start is another run
    other = train_k(22.8, steps=30, print_every=0, data=DATA)[1]
    assert other > 12


def test_k_is_left_alone_while_it_is_held():
    net, k, history = train_k(5.7, steps=20, print_every=0, data=DATA, hold=20)
    assert abs(k - 5.7) < 1e-5
    assert np.abs(history[:, 5] - 5.7).max() < 1e-5
    # held for the first 10 steps only: k starts to move at step 10, which
    # shows in the history one step later
    net, k, history = train_k(5.7, steps=20, print_every=0, data=DATA, hold=10)
    assert np.abs(history[:11, 5] - 5.7).max() < 1e-5
    assert abs(history[11, 5] - 5.7) > 1e-4
    assert abs(k - 5.7) > 1e-3


def test_k_moves_further_with_its_own_bigger_learning_rate():
    slow = train_k(5.7, steps=20, print_every=0, data=DATA)[1]
    fast = train_k(5.7, steps=20, print_every=0, data=DATA, k_lr=1e-2)[1]
    assert abs(math.log(fast / 5.7)) > 3 * abs(math.log(slow / 5.7))


def test_misfit_of_an_untrained_network_is_large():
    torch.manual_seed(0)
    net = HeatNet(in_dim=4, hidden=48, n_layers=4)
    misfit = sensor_misfit(net, DATA)
    assert misfit.shape == (len(SENSORS),)
    assert misfit.min() > 100
