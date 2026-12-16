# The loss curve from train_pinn.py has spikes all the way through.
# My guess was that the learning rate is too high for the later part of
# training. This trains the same PINN three times from the same start:
#   1. learning rate 1e-3 the whole time (what I had)
#   2. learning rate cut to 1e-4 at step 5000 (half way)
#   3. learning rate cut to 1e-4 at step 9000 (only the last tenth)
# and compares the loss curves and the error against the exact answer.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from fit_rod import grid_error
from train_pinn import train

DROPS = [5000, 9000]


def total_loss(history):
    return torch.tensor(history).sum(dim=1)


def spikiness(loss, last=1000):
    # biggest loss in the last steps divided by the typical (median) one
    # 1 means a smooth curve, a big number means spikes
    tail = loss[-last:]
    return (tail.max() / tail.median()).item()


def report(name, net, loss):
    max_err, rel_l2 = grid_error(net)
    print(name)
    print("  final loss:", loss[-1].item())
    print("  spikiness (last 1000 steps):", spikiness(loss))
    print("  relative L2 error:", rel_l2, "| max error:", max_err)


if __name__ == "__main__":
    net, hist = train(print_every=0)
    loss = total_loss(hist)
    report("constant learning rate", net, loss)
    plt.semilogy(loss, label="lr = 1e-3 all the way", linewidth=0.8)

    for drop_at in DROPS:
        net, hist = train(print_every=0, drop_at=drop_at)
        loss = total_loss(hist)
        report("cut to a tenth at step " + str(drop_at), net, loss)
        plt.semilogy(loss, label="lr cut to 1e-4 at step " + str(drop_at), linewidth=0.8)

    plt.xlabel("step")
    plt.ylabel("total loss")
    plt.title("PINN on the rod: effect of lowering the learning rate")
    plt.legend()

    here = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(here, "..", "docs", "figures", "rod_pinn_lr.png"), dpi=120)
    plt.close()
