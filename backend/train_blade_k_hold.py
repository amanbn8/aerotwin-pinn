# Second try at letting the PINN find the conductivity.
#
# In train_blade_k.py the two runs ended on different values (14.78 and
# 17.75). k ran away in the first few thousand steps, while the network did
# not obey the heat equation yet, and each run ran away to a different
# place. Two changes here:
#   1. k is held at its starting value for the first HOLD steps, so the
#      network can learn the physics before k is allowed to move
#   2. k gets its own learning rate, which is not cut for the last tenth of
#      the steps like the one of the network
#
#   python train_blade_k_hold.py        trains from every start that is missing, then compares
#   python train_blade_k_hold.py 5.7    only trains from k = 5.7 (to run them side by side)

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from blade_sensors import K_TRUE
from export_blade_temps import T_GAS, T_START
from model import HeatNet
from train_blade import training_points
from train_blade_k import K_STARTS, STEPS, run_path, sensor_data, sensor_misfit, train_k

HOLD = 3000     # steps before k is allowed to move
K_LR = 1e-2     # learning rate of k, ten times the one of the network
K_GRID = 11.50  # what find_conductivity.py got from the same readings
MISFIT_GRID = 4.77
HERE = os.path.dirname(os.path.abspath(__file__))


def hold_path(k_start):
    # not committed, like the trained networks (see .gitignore)
    return os.path.join(HERE, "blade_k_hold_from_%s.pt" % k_start)


def smooth(values, width=500):
    # mean of the last `width` values at every step, the loss jumps too
    # much from step to step to read it otherwise
    total = np.cumsum(np.insert(values, 0, 0.0))
    return (total[width:] - total[:-width]) / width


def misfit_in_kelvin(history, width=500):
    # the data part of the loss turned into kelvin and smoothed. Entry i
    # belongs to step i + width - 1.
    return np.sqrt(smooth(history[:, 4], width)) * (T_GAS - T_START)


def gap(histories, step):
    # how far apart the runs are at one step, in W/m K
    values = [history[step, 5] for history in histories.values()]
    return max(values) - min(values)


def trend(history, width=500, first=HOLD + 3000, last=int(0.9 * STEPS)):
    # a straight line through k against the misfit, from a while after k was
    # let go until the learning rate of the network is cut. Gives the slope
    # (W/m K for every kelvin of misfit) and the k the line reaches at the
    # misfit the grid solver got down to.
    misfit = misfit_in_kelvin(history, width)[first - width + 1:last - width + 1]
    k = history[first:last, 5]
    slope, start = np.polyfit(misfit, k, 1)
    return slope, start + slope * MISFIT_GRID


def load(path):
    saved = torch.load(path, weights_only=False)
    net = HeatNet(in_dim=4, hidden=48, n_layers=4)
    net.load_state_dict(saved["net"])
    return net, saved["history"]


def plot_hold(first, held, path, width=500):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4))
    for i, k_start in enumerate(held):
        if k_start in first:
            left.plot(first[k_start][:, 5], ":", color="C%d" % i, label="first try, start at %s" % k_start)
        left.plot(held[k_start][:, 5], "-", color="C%d" % i, label="k held at first, start at %s" % k_start)
    left.axvline(HOLD, color="grey", linewidth=0.8)
    left.axhline(K_TRUE, color="k", linestyle="--", linewidth=1, label="k the readings were made with")
    left.set_xlabel("step")
    left.set_ylabel("k (W/m K)")
    left.set_title("the conductivity during the training")
    left.legend(fontsize=8)

    # k against how well the network fits the readings, after k was let go
    for i, (k_start, history) in enumerate(held.items()):
        misfit = misfit_in_kelvin(history, width)
        k = history[width - 1:, 5]
        keep = np.arange(len(k)) + width - 1 > HOLD + 3000
        right.plot(misfit[keep], k[keep], "-", color="C%d" % i, linewidth=0.8, label="start at %s" % k_start)
    right.plot(MISFIT_GRID, K_GRID, "ks", label="grid solver")
    right.set_xlabel("misfit at the sensors (K), mean of the last %d steps" % width)
    right.set_ylabel("k (W/m K)")
    right.set_title("k comes down as the network fits the readings better")
    right.legend(fontsize=8)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        k_start = float(sys.argv[1])
        net, k, history = train_k(k_start, hold=HOLD, k_lr=K_LR)
        torch.save({"net": net.state_dict(), "history": history}, hold_path(k_start))
        print("from k = %s the training ended on k = %.2f" % (k_start, k))
        sys.exit()

    data = training_points()
    data["sensors"] = sensor_data()
    held = {}
    print("k held for %d steps, then its own learning rate %g" % (HOLD, K_LR))
    print("start | k found | misfit at sensors 1 to 6 (K) | all six (K)")
    for k_start in K_STARTS:
        if not os.path.exists(hold_path(k_start)):
            net, k, history = train_k(k_start, data=data, hold=HOLD, k_lr=K_LR)
            torch.save({"net": net.state_dict(), "history": history}, hold_path(k_start))
        net, held[k_start] = load(hold_path(k_start))
        misfit = sensor_misfit(net, data)
        print("  %s | %.2f | %s | %.1f" % (k_start, held[k_start][-1, 5], " ".join("%.1f" % m for m in misfit),
                                          np.sqrt((misfit ** 2).mean())))

    # the runs of train_blade_k.py, if they are still on the disk
    first = {k_start: load(run_path(k_start))[1] for k_start in K_STARTS if os.path.exists(run_path(k_start))}

    steps = [5000, 10000, 15000, 20000, 25000, STEPS - 1]
    print("step | " + " | ".join("k from %s" % k_start for k_start in held) + " | apart | apart in the first try")
    for step in steps:
        cells = ["%.2f" % history[step, 5] for history in held.values()]
        before = "%.2f" % gap(first, step) if len(first) == len(K_STARTS) else "-"
        print("  %d | %s | %.2f | %s" % (step + 1 if step == STEPS - 1 else step, " | ".join(cells), gap(held, step), before))

    print("misfit (mean of 500 steps) and k on the way")
    for k_start, history in held.items():
        misfit = misfit_in_kelvin(history)
        print("  start %s: " % k_start + ", ".join("%.1f K -> %.2f" % (misfit[step - 499], history[step, 5])
                                                   for step in [10000, 20000, STEPS - 1]))
    print("straight line through k against the misfit, followed down to %.2f K" % MISFIT_GRID)
    for k_start, history in held.items():
        print("  start %s: %.2f W/m K for every kelvin, reaches k = %.2f" % (k_start, *trend(history)))
    print("the readings were made with k = %.1f, the grid solver found %.2f with %.2f K left" % (K_TRUE, K_GRID, MISFIT_GRID))
    plot_hold(first, held, os.path.join(HERE, "..", "docs", "figures", "blade_pinn_k_hold.png"))
