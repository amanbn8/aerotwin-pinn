# Third try at letting the PINN find the conductivity: train for longer.
#
# train_blade_k_hold.py showed that k comes down only as fast as the network
# gets better at the readings. After 30000 steps the network was still 8 to
# 9 K off and k was at 14.5 to 14.9 (the right value is 11.4). A straight
# line through k against the misfit pointed at about 11.3 for the misfit
# the grid solver reached.
#
# Here the two networks of train_blade_k_hold.py are trained for another
# 30000 steps, so 60000 in all, to see if k keeps coming down along that
# line.
#
#   python train_blade_k_longer.py        trains from every start that is missing, then compares
#   python train_blade_k_longer.py 5.7    only carries on the run that started at 5.7

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from blade_sensors import K_TRUE
from train_blade import training_points
from train_blade_k import K_STARTS, STEPS, sensor_data, sensor_misfit, train_k
from train_blade_k_hold import HOLD, K_GRID, K_LR, MISFIT_GRID, hold_path, load, misfit_in_kelvin, trend

HERE = os.path.dirname(os.path.abspath(__file__))


def longer_path(k_start):
    # not committed, like the trained networks (see .gitignore)
    return os.path.join(HERE, "blade_k_longer_from_%s.pt" % k_start)


def train_longer(k_start, data=None, steps=STEPS):
    # carries on from the network and the last k of the run with the hold.
    # The optimiser starts new, the saved file does not hold its state.
    began = time.time()
    net, before = load(hold_path(k_start))
    net, k, history = train_k(before[-1, 5], steps=steps, data=data, k_lr=K_LR, net=net)
    history = np.vstack([before, history])
    torch.save({"net": net.state_dict(), "history": history, "seconds": time.time() - began},
               longer_path(k_start))
    return k


def line_k(history, misfit):
    # the k that the straight line of trend() gives for a misfit. The line
    # is fitted to steps 6000 to 27000 only, so it does not change when a
    # run is made longer.
    slope, at_grid = trend(history)
    return at_grid + slope * (misfit - MISFIT_GRID)


def before_cut(history, width=500):
    # misfit (mean of `width` steps) and k just before the learning rate of
    # the network is cut for the last time
    step = len(history) - STEPS + int(0.9 * STEPS) - 1
    return misfit_in_kelvin(history, width)[step - width + 1], history[step, 5]


def k_per_1000(history, first, last):
    # how fast k changes between two steps, in W/m K for every 1000 steps
    return (history[last, 5] - history[first, 5]) / (last - first) * 1000


def plot_longer(runs, path, width=500):
    # runs: {k_start: history of all 60000 steps}
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4))
    for i, (k_start, history) in enumerate(runs.items()):
        left.plot(history[:, 5], color="C%d" % i, label="start at %s" % k_start)
        misfit = misfit_in_kelvin(history, width)
        k = history[width - 1:, 5]
        steps = np.arange(len(k)) + width - 1
        first = (steps > HOLD + 3000) & (steps < STEPS)
        second = steps >= STEPS + width
        right.plot(misfit[first], k[first], color="C%d" % i, linewidth=0.8, alpha=0.4)
        right.plot(misfit[second], k[second], color="C%d" % i, linewidth=1.2,
                   label="start at %s, steps 30000 to 60000" % k_start)
    left.axvline(STEPS, color="grey", linewidth=0.8)
    left.axhline(K_TRUE, color="k", linestyle="--", linewidth=1, label="k the readings were made with")
    left.set_xlabel("step (grey line: where the run before stopped)")
    left.set_ylabel("k (W/m K)")
    left.set_title("the conductivity during the training")
    left.legend(fontsize=8)

    ends = np.array([MISFIT_GRID, 30.0])
    right.plot(ends, line_k(runs[K_STARTS[0]], ends), ":", color="grey", label="line through the first 30000 steps")
    right.plot(MISFIT_GRID, K_GRID, "ks", label="grid solver")
    right.set_xlabel("misfit at the sensors (K), mean of the last %d steps (pale: first 30000 steps)" % width)
    right.set_ylabel("k (W/m K)")
    right.set_title("k against how well the readings are fitted")
    right.legend(fontsize=8)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        k_start = float(sys.argv[1])
        print("the run from k = %s is now on k = %.2f" % (k_start, train_longer(k_start)))
        sys.exit()

    data = training_points()
    data["sensors"] = sensor_data()
    runs = {}
    print("start | steps | k found | misfit at sensors 1 to 6 (K) | all six (K)")
    for k_start in K_STARTS:
        if not os.path.exists(longer_path(k_start)):
            train_longer(k_start, data=data)
        for path in [hold_path(k_start), longer_path(k_start)]:
            net, history = load(path)
            misfit = sensor_misfit(net, data)
            print("  %s | %d | %.2f | %s | %.1f" % (k_start, len(history), history[-1, 5],
                                                 " ".join("%.1f" % m for m in misfit), np.sqrt((misfit ** 2).mean())))
        runs[k_start] = history

    steps = [STEPS - 1, 35000, 40000, 45000, 50000, 55000, 2 * STEPS - 1]
    print("step | " + " | ".join("k from %s" % k_start for k_start in runs) + " | apart")
    for step in steps:
        values = [history[step, 5] for history in runs.values()]
        print("  %d | %s | %.2f" % (round(step, -3), " | ".join("%.2f" % v for v in values), max(values) - min(values)))

    print("how fast k comes down (W/m K for every 1000 steps): steps 20000 to 27000 | 35000 to 45000 | 45000 to 57000")
    for k_start, history in runs.items():
        print("  start %s: %.3f | %.3f | %.3f" % (k_start, k_per_1000(history, 20000, 27000),
                                                k_per_1000(history, 35000, 45000), k_per_1000(history, 45000, 57000)))

    print("just before the last learning rate cut: misfit (mean of 500 steps) | k | k the line gives for that misfit")
    for k_start, history in runs.items():
        misfit, k = before_cut(history)
        print("  start %s: %.1f K | %.2f | %.2f" % (k_start, misfit, k, line_k(history, misfit)))
    print("the readings were made with k = %.1f, the grid solver found %.2f with %.2f K left" % (K_TRUE, K_GRID, MISFIT_GRID))
    plot_longer(runs, os.path.join(HERE, "..", "docs", "figures", "blade_pinn_k_longer.png"))
