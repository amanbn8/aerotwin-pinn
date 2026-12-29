import os

import numpy as np

from blade_sensors import (N_READINGS, NOISE_K, SENSORS, add_noise, make_grid, reading_times, readings, save_csv,
                           sensor_points)
from export_blade_reference import nearest_cube
from export_blade_temps import SECONDS_PER_UNIT
from find_conductivity import (K_HIGH, K_LOW, N_TRIALS, find_k, load_readings, make_curve, misfit, moved_cubes,
                               repeat_with_noise, solve_trials, trial_values)

# the same coarse blade as in test_blade_sensors.py and a narrower range of
# k than the script, so the seven solves take about two seconds
GRID = make_grid(110)
POINTS = sensor_points()
INDEX = nearest_cube(POINTS, GRID[0])[0]
TIMES = reading_times()
KS = trial_values(8.0, 16.0, 7)
TABLES = solve_trials(GRID, INDEX, TIMES, KS)
CURVE = make_curve(KS, TABLES)
THICK = [0, 1, 2, 3]
THIN = [4, 5]
EVERY = [0, 1, 2, 3, 4, 5]


def test_saved_file_loads():
    here = os.path.dirname(os.path.abspath(__file__))
    seconds, table = load_readings(os.path.join(here, "sensor_readings.csv"))
    assert table.shape == (N_READINGS, len(SENSORS))
    # the times in the file are rounded to a hundredth of a second
    assert np.abs(seconds - TIMES * SECONDS_PER_UNIT).max() < 0.006
    assert table.min() > 300 and table.max() < 1400


def test_load_gives_back_what_was_saved(tmp_path):
    seconds = np.arange(1, 5) * 2.0
    table = np.arange(24).reshape(4, 6) * 7.5 + 400
    path = tmp_path / "readings.csv"
    save_csv(path, seconds, table, POINTS)
    again_seconds, again = load_readings(path)
    assert np.abs(again_seconds - seconds).max() < 1e-9
    assert np.abs(again - table).max() < 0.051


def test_trial_values_cover_the_range():
    ks = trial_values()
    assert len(ks) == N_TRIALS
    assert abs(ks[0] - K_LOW) < 1e-9 and abs(ks[-1] - K_HIGH) < 1e-9
    steps = ks[1:] / ks[:-1]
    assert np.abs(steps - steps[0]).max() < 1e-9


def test_misfit_is_in_kelvin():
    table = TABLES[3]
    assert misfit(table, table) == 0
    assert abs(misfit(table + 3.0, table) - 3.0) < 1e-9


def test_curve_goes_through_the_trials():
    for k, table in zip(KS, TABLES):
        assert np.abs(CURVE(k) - table).max() < 1e-6
    # in between it should be close to a real solve. Not exactly: the solver
    # saves a reading at the nearest time step, and on this coarse grid that
    # can be 0.02 s off, which is a few kelvin while the blade heats fastest
    direct = readings(GRID, 12.5, TIMES, INDEX)
    assert np.abs(CURVE(12.5) - direct)[:, THICK].max() < 4.0
    assert misfit(CURVE(12.5), direct) < 2.0


def test_finds_the_k_the_readings_were_made_with():
    made = readings(GRID, 12.5, TIMES, INDEX)
    k, left = find_k(CURVE, made, EVERY, 8.0, 16.0)
    assert abs(k - 12.5) < 0.02 * 12.5
    assert left < 2.0
    # the thick sensors alone are enough
    k, left = find_k(CURVE, made, THICK, 8.0, 16.0)
    assert abs(k - 12.5) < 0.02 * 12.5


def test_noise_left_over_is_the_noise_put_in():
    made = add_noise(readings(GRID, 12.5, TIMES, INDEX), seed=5)
    k, left = find_k(CURVE, made, EVERY, 8.0, 16.0)
    assert abs(k - 12.5) < 0.05 * 12.5
    assert abs(left - NOISE_K) < 1.0


def test_thin_sensors_are_less_sure_than_thick_ones():
    thick = repeat_with_noise(CURVE, 12.0, NOISE_K, THICK, repeats=40, low=8.0, high=16.0)
    thin = repeat_with_noise(CURVE, 12.0, NOISE_K, THIN, repeats=40, low=8.0, high=16.0)
    assert len(thick) == 40
    assert abs(thick.mean() - 12.0) < 0.1
    assert thick.std() < 0.03 * 12.0
    assert thin.std() > 3 * thick.std()
    # the same seed gives the same answers again
    again = repeat_with_noise(CURVE, 12.0, NOISE_K, THICK, repeats=40, low=8.0, high=16.0)
    assert (again == thick).all()


def test_moved_cubes_are_one_cube_up():
    centres, h = GRID[0], GRID[4]
    assert (moved_cubes(INDEX, centres, h, 0) == INDEX).all()
    higher = moved_cubes(INDEX, centres, h, 1)
    lower = moved_cubes(INDEX, centres, h, -1)
    assert np.abs(centres[higher] - centres[INDEX] - [0, h, 0]).max() < 1e-9
    assert np.abs(centres[lower] - centres[INDEX] + [0, h, 0]).max() < 1e-9
