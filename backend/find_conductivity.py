# Second step of the inverse problem: get the conductivity k of the blade
# back from the readings in sensor_readings.csv, as if I did not know it.
#
# I do it the simplest way I could think of. Try a value of k, solve the
# blade with the grid solver, read the six sensors and see how far the
# readings are from the saved ones (the misfit). The k with the smallest
# misfit is the answer.
#
# One solve takes a few seconds, so I do not solve again for every k. I
# solve for 13 values between 5.7 and 22.8 W/m K and join the readings with
# a smooth curve in between (a cubic spline in log k).
#
# How sure is the answer? I put new noise on the readings of the best fit,
# find k again, and do that 200 times. The spread of the 200 answers is what
# the noise alone does to k.
#
# The readings were made with the same solver I fit them with, which is
# easier than real life. So at the end I also fit with coarser grids and
# with the sensors one cube higher or lower than where I think they are.

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from blade_sensors import K_TRUE, SENSORS, make_grid, readings, sensor_points
from export_blade_reference import nearest_cube
from export_blade_temps import SECONDS_PER_UNIT

K_LOW, K_HIGH = 5.7, 22.8   # W/m K, the range I look in
N_TRIALS = 13               # values of k the blade is solved for
REPEATS = 200               # fits with new noise

# which sensors a fit uses (numbers start at 0 here)
SETS = [
    ("all six", [0, 1, 2, 3, 4, 5]),
    ("thick part (1 to 4)", [0, 1, 2, 3]),
    ("thin edges (5 and 6)", [4, 5]),
    ("sensor 1 alone", [0]),
    ("sensor 2 alone", [1]),
    ("sensor 3 alone", [2]),
    ("sensor 4 alone", [3]),
    ("sensor 5 alone", [4]),
    ("sensor 6 alone", [5]),
]


def load_readings(path):
    # the file has one row for each reading. Gives the times in seconds and
    # a table with one row for each time and one column for each sensor
    rows = list(csv.DictReader(open(path)))
    n_sensors = max(int(row["sensor"]) for row in rows)
    seconds = np.array([float(row["seconds"]) for row in rows if row["sensor"] == "1"])
    table = np.zeros((len(seconds), n_sensors))
    for j in range(n_sensors):
        table[:, j] = [float(row["kelvin"]) for row in rows if int(row["sensor"]) == j + 1]
    return seconds, table


def trial_values(low=K_LOW, high=K_HIGH, n=N_TRIALS):
    # each one the same percentage above the one before
    return np.geomspace(low, high, n)


def solve_trials(grid, index, times, ks):
    # the readings at the cubes in index for every trial k:
    # tables[i] has one row for each time and one column for each cube
    return np.array([readings(grid, k, times, index) for k in ks])


def make_curve(ks, tables):
    # a function that gives the table of readings for any k in between
    spline = CubicSpline(np.log(ks), tables, axis=0)
    return lambda k: spline(np.log(k))


def misfit(model, measured):
    # root of the mean squared difference, in kelvin
    return float(np.sqrt(((model - measured) ** 2).mean()))


def find_k(curve, measured, use, low=K_LOW, high=K_HIGH):
    # the k between low and high with the smallest misfit on the sensors in use
    def squared(log_k):
        return ((curve(np.exp(log_k))[:, use] - measured[:, use]) ** 2).mean()

    result = minimize_scalar(squared, bounds=(np.log(low), np.log(high)), method="bounded",
                             options={"xatol": 1e-6})
    return float(np.exp(result.x)), float(np.sqrt(result.fun))


def repeat_with_noise(curve, k, noise, use, repeats=REPEATS, seed=1, low=K_LOW, high=K_HIGH):
    # readings for k with new noise each time, and the k found from them
    rng = np.random.default_rng(seed)
    clean = curve(k)
    found = []
    for i in range(repeats):
        noisy = clean + rng.normal(0, noise, clean.shape)
        found.append(find_k(curve, noisy, use, low, high)[0])
    return np.array(found)


def moved_cubes(index, centres, h, steps):
    # the cubes this many cubes above the ones in index
    moved = centres[index] + np.array([0.0, steps * h, 0.0])
    return nearest_cube(moved, centres)[0]


def fit_sets(curve, measured):
    # for every set of sensors: k, the misfit left over, and the spread and
    # middle 95% of the answers when the fit is repeated with new noise
    rows = []
    for name, use in SETS:
        k, left = find_k(curve, measured, use)
        found = repeat_with_noise(curve, k, left, use)
        low, high = np.percentile(found, [2.5, 97.5])
        rows.append((name, k, left, found.std(), low, high))
    return rows


def plot_fit(seconds, measured, ks, tables, curve, rows, others, path):
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.1]})

    fine = np.geomspace(ks[0], ks[-1], 200)
    for (name, use), style in zip(SETS[:3], ["-", "--", ":"]):
        line = [misfit(curve(k)[:, use], measured[:, use]) for k in fine]
        left.plot(fine, line, "k" + style, label=name)
        dots = [misfit(table[:, use], measured[:, use]) for table in tables]
        left.plot(ks, dots, "k.", markersize=4)
    left.axvline(rows[0][1], color="C3", linewidth=1, label="best k, all six")
    left.set_xlabel("k tried (W/m K)")
    left.set_ylabel("misfit (K)")
    left.set_title("how far the solver is from the saved readings")
    left.legend(fontsize=8)

    best = curve(rows[0][1])
    for j in [0, 2, 5]:
        middle.plot(seconds, measured[:, j], "o", color="C%d" % j, markersize=3)
        middle.plot(seconds, best[:, j], "-", color="C%d" % j, label="sensor %d" % (j + 1))
    middle.set_xlabel("time (s)")
    middle.set_ylabel("temperature (K)")
    middle.set_title("saved readings (dots) and the best fit (lines)")
    middle.legend(fontsize=8)

    names = [row[0] for row in rows] + [name for name, k in others]
    for i, (name, k, rest, spread, low, high) in enumerate(rows):
        right.plot([low, high], [i, i], "-", color="C0", linewidth=3)
        right.plot(k, i, "o", color="C0")
    for i, (name, k) in enumerate(others):
        right.plot(k, len(rows) + i, "s", color="C1")
    right.axvline(K_TRUE, color="k", linestyle="--", linewidth=1)
    right.set_yticks(range(len(names)))
    right.set_yticklabels(names, fontsize=8)
    right.invert_yaxis()
    right.set_xlabel("k found (W/m K), dashed line: the k the readings were made with")
    right.set_title("the answer and its 95% range from the noise")

    fig.subplots_adjust(wspace=0.42)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n_y = int(sys.argv[1]) if len(sys.argv) > 1 else 220

    seconds, measured = load_readings(os.path.join(here, "sensor_readings.csv"))
    times = seconds / SECONDS_PER_UNIT
    points = sensor_points()
    n = len(points)
    ks = trial_values()
    print("%d readings of %d sensors, %.1f to %.1f s" % (measured.size, n, seconds[0], seconds[-1]))

    grid = make_grid(n_y)
    centres, h = grid[0], grid[4]
    index = nearest_cube(points, centres)[0]
    higher = moved_cubes(index, centres, h, 1)
    lower = moved_cubes(index, centres, h, -1)
    # one solve for each k gives the readings at all three sets of cubes
    everything = solve_trials(grid, np.concatenate([index, higher, lower]), times, ks)
    tables = everything[:, :, :n]
    curve = make_curve(ks, tables)

    print("misfit for every k tried, %d layers (K)" % n_y)
    print("  k | all six | thick part | thin edges")
    for k, table in zip(ks, tables):
        print("  %.2f | %.1f | %.1f | %.1f" % (k, misfit(table, measured), misfit(table[:, :4], measured[:, :4]),
                                             misfit(table[:, 4:], measured[:, 4:])))

    rows = fit_sets(curve, measured)
    print("k found, misfit left, and what new noise does to the answer (%d repeats)" % REPEATS)
    print("  sensors | k | misfit left (K) | spread of k | middle 95%")
    for name, k, left, spread, low, high in rows:
        print("  %s | %.2f | %.2f | %.2f | %.2f to %.2f" % (name, k, left, spread, low, high))

    # the curve is only a short cut, so solve once more at the k it found
    best = rows[0][1]
    direct = readings(grid, best, times, index)
    print("solved again at k = %.2f: misfit %.2f K, biggest gap to the curve %.2f K"
          % (best, misfit(direct, measured), np.abs(direct - curve(best)).max()))

    others = []
    print("k from all six sensors when something is a little off")
    for name, start in [("one cube higher", n), ("one cube lower", 2 * n)]:
        moved = make_curve(ks, everything[:, :, start:start + n])
        k, left = find_k(moved, measured, SETS[0][1])
        others.append(("sensors %s" % name, k))
        print("  sensors %s (%.2f mm) | k = %.2f | misfit %.2f K" % (name, h * 50, k, left))
        # the sensor near the root is where the temperature changes fastest with height
        print("    sensor 1 alone | k = %.2f" % find_k(moved, measured, [0])[0])
    for layers in [165, 110]:
        coarse = make_grid(layers)
        cubes = nearest_cube(points, coarse[0])[0]
        k, left = find_k(make_curve(ks, solve_trials(coarse, cubes, times, ks)), measured, SETS[0][1])
        others.append(("grid of %d layers" % layers, k))
        print("  grid of %d layers | k = %.2f | misfit %.2f K" % (layers, k, left))

    print("the readings were made with k = %.1f" % K_TRUE)
    plot_fit(seconds, measured, ks, tables, curve, rows, others,
             os.path.join(here, "..", "docs", "figures", "blade_find_k.png"))
