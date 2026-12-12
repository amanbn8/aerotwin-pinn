# Fit the network to the exact 1D rod solution.
# No physics in the loss yet, this is only to check that the network
# is big enough to represent the solution and that training works.
# The physics loss comes in week 2.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model import HeatNet
from rod_exact import rod_exact

T_END = 0.3   # by t = 0.3 the rod has cooled to about 5% of the start


def train(steps=10000, n_points=2000, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    net = HeatNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    # random points in x in [0, 1], t in [0, T_END]
    x = torch.rand(n_points, 1)
    t = torch.rand(n_points, 1) * T_END
    target = rod_exact(x, t)
    xt = torch.cat([x, t], dim=1)

    for step in range(steps):
        opt.zero_grad()
        loss = ((net(xt) - target) ** 2).mean()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print("step", step, "loss", loss.item())
    return net


def grid_error(net, n=100):
    # compare on a regular grid the network has not seen
    xs = torch.linspace(0, 1, n)
    ts = torch.linspace(0, T_END, n)
    X, T = torch.meshgrid(xs, ts, indexing="ij")
    xt = torch.stack([X.flatten(), T.flatten()], dim=1)
    with torch.no_grad():
        pred = net(xt).reshape(n, n)
    exact = rod_exact(X, T)
    max_err = (pred - exact).abs().max().item()
    rel_l2 = (torch.norm(pred - exact) / torch.norm(exact)).item()
    return max_err, rel_l2


def make_plot(net, path):
    xs = torch.linspace(0, 1, 100).reshape(-1, 1)
    for t_val in [0.0, 0.05, 0.1, 0.2, 0.3]:
        t = torch.full_like(xs, t_val)
        with torch.no_grad():
            pred = net(torch.cat([xs, t], dim=1))
        plt.plot(xs, rod_exact(xs, t), "k-", linewidth=1)
        plt.plot(xs, pred, "--", label="t = " + str(t_val))
    plt.xlabel("x")
    plt.ylabel("theta")
    plt.title("1D rod: network (dashed) vs exact (black)")
    plt.legend()
    plt.savefig(path, dpi=120)
    plt.close()


if __name__ == "__main__":
    net = train()
    max_err, rel_l2 = grid_error(net)
    print("max error:", max_err)
    print("relative L2 error:", rel_l2)

    here = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(here, "..", "docs", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    make_plot(net, os.path.join(fig_dir, "rod_fit.png"))
