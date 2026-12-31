import numpy as np

from export_blade_temps import T_GAS, T_START
from train_blade_k_hold import HOLD, K_LR, MISFIT_GRID, gap, hold_path, misfit_in_kelvin, smooth, trend


def test_smooth_is_a_running_mean():
    values = np.arange(10.0)
    out = smooth(values, width=4)
    assert len(out) == 7
    # the first entry is the mean of 0, 1, 2, 3 and the last of 6, 7, 8, 9
    assert abs(out[0] - 1.5) < 1e-12 and abs(out[-1] - 7.5) < 1e-12
    assert np.abs(smooth(np.full(50, 3.0), width=10) - 3.0).max() < 1e-12


def test_misfit_is_given_in_kelvin():
    # a data part of (5 K / 1100 K)^2 at every step is a misfit of 5 K
    history = np.zeros((40, 6))
    history[:, 4] = (5.0 / (T_GAS - T_START)) ** 2
    out = misfit_in_kelvin(history, width=10)
    assert len(out) == 31
    assert np.abs(out - 5.0).max() < 1e-9


def test_gap_is_between_the_highest_and_lowest_run():
    low = np.zeros((5, 6))
    high = np.zeros((5, 6))
    low[:, 5] = [5.7, 6.0, 9.0, 12.0, 14.0]
    high[:, 5] = [22.8, 22.8, 20.0, 15.0, 14.5]
    runs = {5.7: low, 22.8: high}
    assert abs(gap(runs, 0) - 17.1) < 1e-9
    assert abs(gap(runs, 4) - 0.5) < 1e-9


def test_trend_follows_a_straight_line_down():
    # a made up run where k = 10 + 0.5 * misfit exactly, the misfit falling
    # from 30 K to 10 K. The line must give the slope 0.5 back and reach
    # 10 + 0.5 * MISFIT_GRID
    n = 400
    misfit = np.linspace(30.0, 10.0, n)
    history = np.zeros((n, 6))
    history[:, 4] = (misfit / (T_GAS - T_START)) ** 2
    history[:, 5] = 10 + 0.5 * misfit
    slope, reached = trend(history, width=1, first=50, last=350)
    assert abs(slope - 0.5) < 1e-6
    assert abs(reached - (10 + 0.5 * MISFIT_GRID)) < 1e-6


def test_settings_and_file_names():
    assert HOLD > 0
    # k moves faster than the network once it is let go
    assert K_LR > 1e-3
    assert hold_path(5.7) != hold_path(22.8)
    assert hold_path(5.7).endswith("blade_k_hold_from_5.7.pt")
