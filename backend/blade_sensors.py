# First step of the inverse problem (week 3): finding the conductivity k of
# the blade from a few temperature readings.
#
# I have no real sensors, so I make the readings myself with the grid solver
# from blade_reference.py: pick a few places inside the blade, solve with a
# known k, read the temperature there every two seconds and add some noise.
#
# Before trying to get k back I want to know if the readings can tell one k
# from another at all. So this script solves the blade for five values of k
# and looks at how much each sensor's reading moves, next to the noise.
#
# The solver works in the scaled units of the notes, where k does not show
# up as a number. It is hidden in two places:
#   the time unit is L^2 / alpha and alpha = k / (rho c_p)
#   Bi = h L / k
# So for another k I do not need a new solver. With k = c * K_TRUE the same
# second is c times as far in scaled time, and Bi is c times smaller.
# (rho, c_p and the gas side h are kept the same.)

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from blade_points import SPAN, camber_line, to_blade
from blade_reference import blade_faces, blade_grid, neighbours, solve
from export_blade_reference import nearest_cube
from export_blade_temps import SECONDS_PER_UNIT, T_GAS, T_START
from physics_blade import BI, THETA_ROOT
from train_blade import T_END

K_TRUE = 11.4      # W/m K, the value in the notes
FACTORS = [0.5, 0.75, 1.0, 1.5, 2.0]   # k = factor * K_TRUE
NOISE_K = 5.0      # kelvin, spread of the noise put on every reading
N_READINGS = 20    # readings of each sensor, the last one at the end of the run

# where the sensors are: name, how far along the chord (0 front, 1 back) and
# how far up the blade (0 root, 1 tip). All sit in the middle of the
# thickness, like a thermocouple in a drilled hole.
SENSORS = [
    ("thick part, near the root", 0.3, 0.1),
    ("thick part, quarter height", 0.3, 0.25),
    ("thick part, half height", 0.3, 0.5),
    ("thick part, near the tip", 0.3, 0.9),
    ("front edge, half height", 0.05, 0.5),
    ("thin back part, half height", 0.8, 0.5),
]


def sensor_points():
    points = []
    for name, u, f in SENSORS:
        u = np.array(u)
        points.append(to_blade(u, camber_line(u), f))
    return np.array(points)


def reading_times():
    # scaled times of the readings for the k in the notes, none at t = 0
    # because everything is at the start temperature then
    return np.linspace(0, T_END, N_READINGS + 1)[1:]


def make_grid(n_y):
    centres, mask, layer, h = blade_grid(n_y)
    nb = neighbours(mask)
    gas, root = blade_faces(centres, nb, layer, n_y, h)
    return centres, nb, gas, root, h


def solve_for_k(nb, gas, root, h, k, times, bi=BI, theta_root=THETA_ROOT):
    # theta of every cube at the given times for a blade with conductivity k.
    # times and bi are the ones that belong to K_TRUE.
    c = k / K_TRUE
    times = [c * t for t in times]
    return solve(nb, gas, root, h, times[-1], times, bi=bi / c, theta_root=theta_root)


def to_kelvin(theta):
    return T_START + (T_GAS - T_START) * theta


def readings(grid, k, times, index):
    # one row for each time, one column for each sensor, in kelvin
    centres, nb, gas, root, h = grid
    theta = solve_for_k(nb, gas, root, h, k, times)
    return to_kelvin(theta[:, index])


def add_noise(table, noise=NOISE_K, seed=0):
    rng = np.random.default_rng(seed)
    return table + rng.normal(0, noise, table.shape)


def change(table, base):
    # how far the readings of every sensor are from the ones for K_TRUE:
    # the mean over the run and the biggest
    gap = np.abs(table - base)
    return gap.mean(axis=0), gap.max(axis=0)


def save_csv(path, seconds, table, points):
    with open(path, "w", newline="") as file:
        out = csv.writer(file)
        out.writerow(["sensor", "x", "y", "z", "seconds", "kelvin"])
        for j, point in enumerate(points):
            for t, value in zip(seconds, table[:, j]):
                out.writerow([j + 1, *["%.4f" % p for p in point], "%.2f" % t, "%.1f" % value])


def plot_sensors(seconds, tables, points, path):
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [0.7, 1.3, 1.3]})

    # the blade seen from the side, with the front and back edge drawn
    heights = np.linspace(0, 1, 31)
    for u in [0.0, 1.0]:
        edge = np.array([to_blade(np.array(u), camber_line(np.array(u)), f) for f in heights])
        left.plot(edge[:, 0], edge[:, 1], "k-")
    left.plot([-0.4, 0.6], [0, 0], "k-")
    for j, point in enumerate(points):
        left.plot(point[0], point[1], "o", color="C%d" % j)
        left.annotate(str(j + 1), (point[0], point[1]), textcoords="offset points", xytext=(6, -3))
    left.set_xlabel("x")
    left.set_ylabel("height")
    left.set_ylim(-0.1, SPAN + 0.1)
    left.set_aspect("equal")
    left.set_title("where the sensors are")

    styles = {0.5: ":", 1.0: "-", 2.0: "--"}
    for j in [1, 5]:
        for factor, style in styles.items():
            middle.plot(seconds, tables[factor][:, j], style, color="C%d" % j,
                        label="sensor %d, k = %.1f" % (j + 1, factor * K_TRUE))
    middle.set_xlabel("time (s)")
    middle.set_ylabel("temperature (K)")
    middle.set_title("one sensor that feels k and one that does not")
    middle.legend(fontsize=8)

    width = 0.2
    others = [factor for factor in FACTORS if factor != 1.0]
    for i, factor in enumerate(others):
        mean, biggest = change(tables[factor], tables[1.0])
        right.bar(np.arange(len(points)) + (i - 1.5) * width, mean, width, label="k x %.2f" % factor)
    right.axhline(NOISE_K, color="k", linestyle="--", label="noise (%d K)" % NOISE_K)
    right.set_xticks(np.arange(len(points)))
    right.set_xticklabels([str(j + 1) for j in range(len(points))])
    right.set_xlabel("sensor")
    right.set_ylabel("mean change of the reading (K)")
    right.set_title("how far the readings move when k changes")
    right.legend(fontsize=8)

    fig.subplots_adjust(wspace=0.25)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n_y = int(sys.argv[1]) if len(sys.argv) > 1 else 220

    grid = make_grid(n_y)
    centres, h = grid[0], grid[4]
    points = sensor_points()
    index, distance = nearest_cube(points, centres)
    times = reading_times()
    seconds = times * SECONDS_PER_UNIT

    print("%d cubes of side %.4f" % (len(centres), h))
    print("sensor | x | y | z | cube middle is this many cubes away")
    for j, (name, u, f) in enumerate(SENSORS):
        print("  %d %s | %.3f | %.3f | %.3f | %.2f" % (j + 1, name, *points[j], distance[j] / h))

    tables = {}
    for factor in FACTORS:
        tables[factor] = readings(grid, factor * K_TRUE, times, index)

    shown = [0, 1, 4, 9, 19]
    for j, (name, u, f) in enumerate(SENSORS):
        print("sensor %d, %s (K)" % (j + 1, name))
        print("  time | " + " | ".join("k = %.2f" % (factor * K_TRUE) for factor in FACTORS))
        for i in shown:
            print("  %4.1f s | " % seconds[i] + " | ".join("%.0f" % tables[factor][i, j] for factor in FACTORS))

    print("change of the readings from the ones for k = %.1f: mean over the run (biggest), in K" % K_TRUE)
    print("  sensor | " + " | ".join("k x %.2f" % factor for factor in FACTORS if factor != 1.0))
    for j in range(len(SENSORS)):
        cells = []
        for factor in FACTORS:
            if factor != 1.0:
                mean, biggest = change(tables[factor], tables[1.0])
                cells.append("%.1f (%.1f)" % (mean[j], biggest[j]))
        print("  %d | " % (j + 1) + " | ".join(cells))

    # the readings the next step will use: the k from the notes, with noise
    noisy = add_noise(tables[1.0])
    save_csv(os.path.join(here, "sensor_readings.csv"), seconds, noisy, points)
    print("noise put on the saved readings: mean %.2f K, spread %.2f K"
          % ((noisy - tables[1.0]).mean(), (noisy - tables[1.0]).std()))

    plot_sensors(seconds, tables, points, os.path.join(here, "..", "docs", "figures", "blade_sensors.png"))
