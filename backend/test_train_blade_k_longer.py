import numpy as np
import torch

import train_blade_k_longer as longer
from export_blade_temps import T_GAS, T_START
from train_blade import training_points
from train_blade_k import STEPS, sensor_data, train_k
from train_blade_k_hold import MISFIT_GRID, trend
from train_blade_k_longer import before_cut, k_per_1000, line_k, longer_path

DATA = training_points()
DATA["sensors"] = sensor_data()


def test_training_carries_on_from_a_given_network():
    first, k, history = train_k(5.7, steps=5, print_every=0, data=DATA)
    before = [p.detach().clone() for p in first.parameters()]
    net, k2, more = train_k(k, steps=5, print_every=0, data=DATA, net=first)
    # the same network is trained further, it is not made new
    assert net is first
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
    # and k starts where it was told to
    assert abs(more[0, 5] - k) < 1e-6


def test_longer_run_is_added_to_the_run_before(tmp_path, monkeypatch):
    monkeypatch.setattr(longer, "hold_path", lambda k_start: str(tmp_path / ("hold_%s.pt" % k_start)))
    monkeypatch.setattr(longer, "longer_path", lambda k_start: str(tmp_path / ("longer_%s.pt" % k_start)))
    net, k, history = train_k(5.7, steps=6, print_every=0, data=DATA)
    torch.save({"net": net.state_dict(), "history": history}, longer.hold_path(5.7))
    longer.train_longer(5.7, data=DATA, steps=4)
    saved = torch.load(longer.longer_path(5.7), weights_only=False)
    both = saved["history"]
    assert both.shape == (10, 6)
    assert np.abs(both[:6] - history).max() == 0
    # the second part begins at the last k of the first part
    assert abs(both[6, 5] - history[-1, 5]) < 1e-6
    assert saved["seconds"] > 0


def test_file_names():
    assert longer_path(5.7) != longer_path(22.8)
    assert longer_path(5.7).endswith("blade_k_longer_from_5.7.pt")


def made_up_run(n, slope=0.5, start=10.0):
    # k = start + slope * misfit exactly, the misfit falling from 30 K to 10 K
    misfit = np.linspace(30.0, 10.0, n)
    history = np.zeros((n, 6))
    history[:, 4] = (misfit / (T_GAS - T_START)) ** 2
    history[:, 5] = start + slope * misfit
    return history


def test_line_gives_k_for_a_misfit():
    history = made_up_run(STEPS)
    slope, at_grid = trend(history)
    assert abs(line_k(history, MISFIT_GRID) - at_grid) < 1e-9
    assert abs(line_k(history, MISFIT_GRID + 2.0) - (at_grid + 2.0 * slope)) < 1e-9
    # the misfit is a mean of the last 500 steps, so it runs a little behind
    # k. That moves the line by less than 0.1 W/m K here.
    assert abs(slope - 0.5) < 0.01
    assert abs(line_k(history, 20.0) - 20.0) < 0.1


def test_line_does_not_change_when_the_run_gets_longer():
    history = made_up_run(STEPS)
    longer_run = np.vstack([history, made_up_run(STEPS, slope=0.1)])
    assert line_k(longer_run, 12.0) == line_k(history, 12.0)


def test_before_cut_reads_the_step_before_the_last_cut():
    history = made_up_run(STEPS)
    misfit, k = before_cut(history, width=1)
    step = int(0.9 * STEPS) - 1
    assert k == history[step, 5]
    assert abs(misfit - (k - 10.0) / 0.5) < 1e-6
    # a run with 30000 more steps has its last cut 30000 steps later
    longer_run = np.vstack([history, made_up_run(STEPS, start=5.0)])
    misfit, k = before_cut(longer_run, width=1)
    assert k == longer_run[STEPS + step, 5]


def test_k_per_1000_steps():
    history = np.zeros((5001, 6))
    history[:, 5] = 20.0 - 0.002 * np.arange(5001)
    assert abs(k_per_1000(history, 0, 5000) + 2.0) < 1e-9
    assert abs(k_per_1000(history, 1000, 3000) + 2.0) < 1e-9
