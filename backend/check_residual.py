# How well does each thing follow the heat equation?
# Computes the residual r = theta_t - theta_xx on a grid for
#   1. the exact formula (should be about 0)
#   2. a network that has not been trained
#   3. the network fitted to the exact values in fit_rod.py
# No training on the residual yet, this only measures it.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from fit_rod import T_END, train
from model import HeatNet
from physics import as_function, heat_residual
from rod_exact import rod_exact

N = 100


def residual_on_grid(f):
    xs = torch.linspace(0, 1, N)
    ts = torch.linspace(0, T_END, N)
    X, T = torch.meshgrid(xs, ts, indexing="ij")
    r = heat_residual(f, X.reshape(-1, 1), T.reshape(-1, 1))
    return r.detach().reshape(N, N)


def report(name, r):
    print(name, "| mean |r| =", r.abs().mean().item(), "| max |r| =", r.abs().max().item())


if __name__ == "__main__":
    r_exact = residual_on_grid(rod_exact)
    report("exact formula    ", r_exact)

    torch.manual_seed(0)
    r_untrained = residual_on_grid(as_function(HeatNet()))
    report("untrained network", r_untrained)

    net = train()
    r_fit = residual_on_grid(as_function(net))
    report("data-fit network ", r_fit)

    plt.imshow(r_fit.abs().T, origin="lower", extent=[0, 1, 0, T_END], aspect="auto", cmap="inferno")
    plt.colorbar(label="|r|")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("Heat equation residual of the data-fit network")

    here = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(here, "..", "docs", "figures", "rod_residual.png"), dpi=120)
    plt.close()
