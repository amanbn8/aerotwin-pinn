# Was the blade result luck? train_blade.py was only ever run with seed 0.
# Here the same training is repeated with a few seeds and every run is
# compared with the grid solution from blade_reference.py.
#
# The seed only changes the weights the network starts with. The training
# points are the same in every run (they have their own fixed seeds), and
# so are the loss weights, the steps and the learning rate.
#
#   python blade_seeds.py        trains the seeds that are missing, then compares
#   python blade_seeds.py 2      only trains seed 2 (to run them side by side)

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from blade_reference import FRACTIONS, compare, network_at, reference
from export_blade_temps import SECONDS_PER_UNIT, load_net
from train_blade import T_END, blade_loss, make_function, train, training_points

SEEDS = [0, 1, 2]
HERE = os.path.dirname(os.path.abspath(__file__))


def net_path(seed):
    # not committed, like the other trained networks (see .gitignore)
    return os.path.join(HERE, "blade_net_seed%d.pt" % seed)


def train_seed(seed):
    net, history = train(seed=seed)
    torch.save(net.state_dict(), net_path(seed))
    return net


def load_seed(seed):
    return make_function(load_net(net_path(seed)))


def loss_parts(f, data):
    # the four loss parts on the training points, without the weights
    return [p.item() for p in blade_loss(f, data)]


def all_values(fs, points, t):
    # one row for each network, one column for each point
    return np.array([network_at(f, points, t) for f in fs])


def spread(values):
    # how far apart the runs are at each point: biggest minus smallest
    return values.max(axis=0) - values.min(axis=0)


def between_runs(fs, points, theta_ref, times):
    # one row for each time:
    #   mean spread between the runs
    #   the size 95% of the points have their spread within
    #   mean difference from the reference of the average of the runs
    rows = []
    for t, ref in zip(times, theta_ref):
        values = all_values(fs, points, t)
        gap = spread(values)
        average = values.mean(axis=0)
        rows.append([gap.mean(), np.percentile(gap, 95), np.abs(average - ref).mean()])
    return np.array(rows)


def plot_seeds(times, tables, together, path):
    seconds = np.array(times) * SECONDS_PER_UNIT
    for seed, table in tables.items():
        plt.semilogy(seconds, table[:, 1], "o-", markersize=4, label="seed %d against the grid" % seed)
    plt.semilogy(seconds, together[:, 2], "k--", label="average of the runs against the grid")
    plt.semilogy(seconds, together[:, 0], "k:", label="spread between the runs")
    plt.xlabel("time (s)")
    plt.ylabel("mean difference in theta")
    plt.title("The blade PINN trained from %d different starts" % len(tables))
    plt.legend()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        train_seed(int(sys.argv[1]))
        raise SystemExit

    for seed in SEEDS:
        if not os.path.exists(net_path(seed)):
            print("training seed", seed)
            train_seed(seed)
    fs = {seed: load_seed(seed) for seed in SEEDS}

    data = training_points()
    print("seed | pde | gas | root | start   (loss parts on the training points)")
    for seed, f in fs.items():
        print("  %d | %.2e | %.2e | %.2e | %.2e" % (seed, *loss_parts(f, data)))

    times = [frac * T_END for frac in FRACTIONS]
    centres, theta_ref, sizes = reference(220, times)

    tables = {seed: compare(f, centres, theta_ref, times) for seed, f in fs.items()}
    for seed, table in tables.items():
        print("seed", seed)
        print("  fraction | reference mean | PINN mean | mean difference | 95% within | biggest | PINN hottest")
        for frac, ref, row in zip(FRACTIONS, theta_ref, table):
            print("  %.2f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f"
                  % (frac, ref.mean(), row[0], row[1], row[2], row[3], row[4]))

    together = between_runs(list(fs.values()), centres, theta_ref, times)
    print("all the runs together")
    print("  fraction | mean spread between runs | 95% within | average of the runs against the grid")
    for frac, row in zip(FRACTIONS, together):
        print("  %.2f | %.3f | %.3f | %.3f" % (frac, row[0], row[1], row[2]))

    # the same thing over the whole run for the figure
    many = list(np.linspace(0, T_END, 21))
    centres, theta_many, sizes = reference(220, many)
    plot_seeds(many, {seed: compare(f, centres, theta_many, many) for seed, f in fs.items()},
               between_runs(list(fs.values()), centres, theta_many, many),
               os.path.join(HERE, "..", "docs", "figures", "blade_seeds.png"))
