import numpy as np
import torch

from blade_points import inside_points
from blade_seeds import all_values, between_runs, loss_parts, net_path, spread
from check_blade_physics import blade_data
from train_blade import T_END, at_time, make_function, train


def small_data():
    data = blade_data(n_inside=300, n_skin=200, n_tip=40, n_root=60, t_end=T_END)
    start, kept = inside_points(100, seed=10)
    data["start"] = at_time(start, 0.0)
    return data


def flat(value):
    # a "network" that gives the same theta everywhere
    def f(x, y, z, t):
        return torch.full_like(x, value)
    return f


def weights(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def test_same_seed_starts_from_the_same_weights():
    data = small_data()
    a, history = train(steps=0, seed=1, data=data)
    b, history = train(steps=0, seed=1, data=data)
    assert torch.equal(weights(a), weights(b))


def test_another_seed_starts_somewhere_else():
    data = small_data()
    a, history = train(steps=0, seed=0, data=data)
    b, history = train(steps=0, seed=1, data=data)
    assert (weights(a) - weights(b)).abs().max() > 0.1


def test_net_path_has_the_seed_in_it():
    assert net_path(2).endswith("blade_net_seed2.pt")
    assert net_path(1) != net_path(2)


def test_spread_is_biggest_minus_smallest():
    values = np.array([[0.2, 0.5], [0.5, 0.5], [0.3, 0.1]])
    assert np.allclose(spread(values), [0.3, 0.4])


def test_all_values_has_a_row_for_each_network():
    points, kept = inside_points(50, seed=4)
    values = all_values([flat(0.2), flat(0.6), flat(0.7)], points, 0.01)
    assert values.shape == (3, 50)
    assert np.allclose(values[1], 0.6)


def test_between_runs_with_flat_functions():
    # runs at 0.2 and 0.6, reference at 0.5: the spread is 0.4 everywhere
    # and the average of the runs (0.4) is 0.1 away from the reference
    points, kept = inside_points(50, seed=4)
    ref = np.full((2, 50), 0.5)
    rows = between_runs([flat(0.2), flat(0.6)], points, ref, [0.0, 0.02])
    assert rows.shape == (2, 3)
    assert np.allclose(rows, [[0.4, 0.4, 0.1], [0.4, 0.4, 0.1]], atol=1e-6)


def test_the_same_network_three_times_has_no_spread():
    torch.manual_seed(0)
    net, history = train(steps=0, seed=5, data=small_data())
    f = make_function(net)
    points, kept = inside_points(50, seed=4)
    rows = between_runs([f, f, f], points, np.zeros((1, 50)), [0.02])
    assert rows[0, 0] == 0
    assert rows[0, 1] == 0


def test_loss_parts_gives_the_four_parts():
    data = small_data()
    net, history = train(steps=0, seed=0, data=data)
    parts = loss_parts(make_function(net), data)
    assert len(parts) == 4
    assert all(p >= 0 for p in parts)
    # an untrained network is nowhere near the root temperature or the gas rule
    assert parts[1] > 1


def test_two_seeds_both_learn_but_do_not_end_the_same():
    data = small_data()
    ends = []
    for seed in [0, 1]:
        net, history = train(steps=300, seed=seed, print_every=0, data=data)
        # the gas part comes down in both runs
        assert history[-1][1] < history[0][1] / 2
        ends.append(history[-1])
    assert ends[0] != ends[1]
