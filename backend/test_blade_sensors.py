import csv
import math

import numpy as np

from blade_points import is_inside
from blade_reference import neighbours, solve
from blade_sensors import (K_TRUE, N_READINGS, NOISE_K, SENSORS, add_noise, change, make_grid, reading_times,
                           readings, save_csv, sensor_points, solve_for_k)
from export_blade_reference import nearest_cube
from physics_blade import BI
from train_blade import T_END

# a coarser blade than the script uses, it takes about a second. Not coarser
# than this: at the thin front edge the cubes must stay smaller than the blade
GRID = make_grid(110)


def test_sensors_are_inside_the_blade():
    points = sensor_points()
    assert points.shape == (len(SENSORS), 3)
    assert is_inside(points).all()
    centres, h = GRID[0], GRID[4]
    index, distance = nearest_cube(points, centres)
    assert distance.max() < h
    # six different cubes, no two sensors read the same one
    assert len(set(index)) == len(SENSORS)


def test_reading_times_end_with_the_run():
    times = reading_times()
    assert len(times) == N_READINGS
    assert times[0] > 0
    assert abs(times[-1] - T_END) < 1e-12


def test_same_k_gives_the_reference_solver():
    centres, nb, gas, root, h = GRID
    times = list(reading_times()[[4, 19]])
    mine = solve_for_k(nb, gas, root, h, K_TRUE, times)
    plain = solve(nb, gas, root, h, times[-1], times)
    assert np.abs(mine - plain).max() < 1e-12


def test_small_block_does_not_care_about_k():
    # a small block with a very small Bi is the same temperature all through,
    # so how well it conducts makes no difference to how fast it heats:
    # theta = 1 - exp(-rate * t) with the same rate for every k
    h, bi = 0.1, 0.01
    mask = np.ones((4, 4, 4), dtype=bool)
    nb = neighbours(mask)
    gas = (nb < 0).sum(axis=1).astype(float)
    rate = (6 / 0.4) * bi
    for k in [0.5 * K_TRUE, 2 * K_TRUE]:
        theta = solve_for_k(nb, gas, 0 * gas, h, k, [2.0], bi=bi)[0]
        assert abs(theta.mean() - (1 - math.exp(-rate * 2.0))) < 2e-3


def test_column_ends_on_the_line_for_its_own_k():
    # root at the bottom, gas on the top, after a long time. The straight
    # line it ends on depends on Bi, and Bi is smaller for a bigger k
    n, root_value = 40, 0.3
    h = 1.0 / n
    mask = np.ones((1, n, 1), dtype=bool)
    nb = neighbours(mask)
    top = np.zeros(n)
    top[-1] = 1
    bottom = np.zeros(n)
    bottom[0] = 1
    y = (np.arange(n) + 0.5) * h
    for k in [K_TRUE, 2 * K_TRUE]:
        theta = solve_for_k(nb, top, bottom, h, k, [4.0], theta_root=root_value)[0]
        bi = BI * K_TRUE / k
        exact = root_value + (1 - root_value) * bi * y / (1 + bi)
        assert np.abs(theta - exact).max() < 1e-3


def test_noise_has_the_size_asked_for():
    table = np.full((200, 6), 900.0)
    noisy = add_noise(table, seed=3)
    assert abs((noisy - table).mean()) < 0.5
    assert abs((noisy - table).std() - NOISE_K) < 0.5
    # the same seed gives the same readings again
    assert (noisy == add_noise(table, seed=3)).all()


def test_thick_part_feels_k_and_thin_edges_do_not():
    centres = GRID[0]
    index, distance = nearest_cube(sensor_points(), centres)
    times = reading_times()
    base = readings(GRID, K_TRUE, times, index)
    half = readings(GRID, 0.5 * K_TRUE, times, index)
    assert base.shape == (N_READINGS, len(SENSORS))
    # everything is between the start and the gas temperature
    assert base.min() > 300 and base.max() < 1400
    mean, biggest = change(half, base)
    # sensors 1 to 4 are in the thick part, 5 and 6 at the thin edges
    assert mean[:4].min() > 3 * NOISE_K
    assert mean[4:].max() < 2 * NOISE_K
    assert (biggest >= mean).all()


def test_saved_file_has_one_row_for_each_reading(tmp_path):
    points = sensor_points()
    seconds = np.arange(1, 4) * 2.0
    table = np.arange(18).reshape(3, 6) + 500.0
    path = tmp_path / "readings.csv"
    save_csv(path, seconds, table, points)
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 18
    assert rows[0]["sensor"] == "1" and rows[-1]["sensor"] == "6"
    assert float(rows[1]["seconds"]) == 4.0
    assert float(rows[1]["kelvin"]) == 506.0
