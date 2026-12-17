# So far the three loss parts were just added with equal weight, and the
# pde part ended up much bigger than the bc and ic parts. This checks if
# the result changes when the parts are weighted differently:
#   total loss = w_pde * pde + w_bc * bc + w_ic * ic
# Every run uses the learning rate cut at step 9000 (from compare_lr.py),
# so the result does not depend on stopping on a spike.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from fit_rod import T_END, grid_error
from physics import as_function, heat_residual
from train_pinn import train

# (w_pde, w_bc, w_ic)
SETTINGS = [
    (1, 1, 1),
    (1, 10, 10),
    (1, 100, 100),
    (10, 1, 1),
]
SEEDS = [0, 1, 2]


def residual_on_new_points(net, n=5000):
    # mean size of the heat equation residual on points not used in training
    torch.manual_seed(123)
    x = torch.rand(n, 1)
    t = torch.rand(n, 1) * T_END
    r = heat_residual(as_function(net), x, t).detach()
    return r.abs().mean().item()


def run(weights, seed):
    net, hist = train(print_every=0, drop_at=9000, weights=weights, seed=seed)
    pde, bc, ic = hist[-1]
    max_err, rel_l2 = grid_error(net)
    return {"pde": pde, "bc": bc, "ic": ic, "rel_l2": rel_l2, "max_err": max_err,
            "residual": residual_on_new_points(net)}


def average(results):
    keys = results[0].keys()
    return {k: sum(r[k] for r in results) / len(results) for k in keys}


if __name__ == "__main__":
    names = []
    averages = []
    for weights in SETTINGS:
        results = [run(weights, seed) for seed in SEEDS]
        avg = average(results)
        name = "pde x%d, bc x%d, ic x%d" % weights
        print(name)
        print("  relative L2 error per seed:", [round(r["rel_l2"] * 100, 3) for r in results], "%")
        print("  average: rel L2 %.3f%% | max error %.4f | residual %.4f"
              % (avg["rel_l2"] * 100, avg["max_err"], avg["residual"]))
        print("  final parts: pde %.2e | bc %.2e | ic %.2e" % (avg["pde"], avg["bc"], avg["ic"]))
        names.append("%d / %d / %d" % weights)
        averages.append(avg)

    # one group of three bars per setting
    pos = torch.arange(len(SETTINGS)).float()
    for i, part in enumerate(["pde", "bc", "ic"]):
        plt.bar(pos + (i - 1) * 0.25, [a[part] for a in averages], width=0.25, label=part)
    plt.yscale("log")
    plt.xticks(pos, names)
    plt.xlabel("weights (pde / bc / ic)")
    plt.ylabel("final loss part (without the weight)")
    plt.title("PINN on the rod: loss parts for different weights")
    plt.legend()

    here = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(here, "..", "docs", "figures", "rod_pinn_weights.png"), dpi=120)
    plt.close()
