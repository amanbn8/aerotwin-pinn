import torch

from fit_rod import T_END, grid_error
from model import HeatNet
from train_pinn import make_points, pinn_loss, train


def test_points_are_in_the_right_place():
    torch.manual_seed(0)
    (x_in, t_in), (x_edge, t_edge), (x_start, t_start) = make_points(100, 20, 30)
    assert x_in.shape == (100, 1) and t_in.shape == (100, 1)
    assert x_in.min() >= 0 and x_in.max() <= 1
    assert t_in.min() >= 0 and t_in.max() <= T_END
    # edge points sit exactly on x = 0 or x = 1, half on each side
    assert ((x_edge == 0) | (x_edge == 1)).all()
    assert (x_edge == 0).sum() == 10
    # start points are all at t = 0
    assert (t_start == 0).all()
    assert x_start.shape == (30, 1)


def test_loss_parts_are_positive_numbers():
    torch.manual_seed(0)
    net = HeatNet()
    pde, bc, ic = pinn_loss(net, make_points(100, 20, 30))
    for part in [pde, bc, ic]:
        assert part.dim() == 0
        assert part.item() >= 0


def test_pinn_learns_the_rod_without_exact_values():
    net, history = train(steps=2000, print_every=0)
    # total loss should have gone down a lot
    assert sum(history[-1]) < sum(history[0]) / 100
    # and the answer should be close to the exact formula it never saw
    max_err, rel_l2 = grid_error(net)
    assert rel_l2 < 0.05


def test_learning_rate_drop_only_changes_later_steps():
    net_a, hist_a = train(steps=300, print_every=0)
    net_b, hist_b = train(steps=300, print_every=0, drop_at=100)
    # same start and same learning rate up to the drop, so the same losses
    assert hist_a[:100] == hist_b[:100]
    # after the drop the two runs should not be the same any more
    assert hist_a[-1] != hist_b[-1]


def test_spikiness_of_a_flat_curve_is_one():
    from compare_lr import spikiness
    flat = torch.ones(3000)
    assert spikiness(flat) == 1
    spiky = torch.ones(3000)
    spiky[-10] = 50
    assert spikiness(spiky) == 50


def test_equal_weights_is_the_same_as_before():
    net_a, hist_a = train(steps=50, print_every=0)
    net_b, hist_b = train(steps=50, print_every=0, weights=(1, 1, 1))
    assert hist_a == hist_b


def test_bigger_bc_and_ic_weight_pushes_those_parts_down():
    net_a, hist_a = train(steps=500, print_every=0)
    net_b, hist_b = train(steps=500, print_every=0, weights=(1, 100, 100))
    # history is stored without the weights, so the two runs can be compared
    assert hist_b[-1][1] < hist_a[-1][1]
    assert hist_b[-1][2] < hist_a[-1][2]


def test_average_of_results():
    from compare_weights import average
    avg = average([{"a": 1.0, "b": 10.0}, {"a": 3.0, "b": 20.0}])
    assert avg == {"a": 2.0, "b": 15.0}
