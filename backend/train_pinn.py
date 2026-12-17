# Train the network on the 1D rod using only the physics (first real PINN).
# The loss has three parts and none of them uses the exact answer:
#   1. pde  - heat equation residual at random points inside the rod
#   2. bc   - theta should be 0 at both ends (x = 0 and x = 1)
#   3. ic   - theta should be sin(pi x) at the start (t = 0)
# The exact formula is only used at the end to see how close we got.

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from fit_rod import T_END, grid_error, make_plot
from model import HeatNet
from physics import as_function, heat_residual


def make_points(n_inside=2000, n_edge=200, n_start=200):
    # points inside the rod where the heat equation is checked
    x_in = torch.rand(n_inside, 1)
    t_in = torch.rand(n_inside, 1) * T_END

    # points on the two ends, at random times
    t_edge = torch.rand(n_edge, 1) * T_END
    x_edge = torch.cat([torch.zeros(n_edge // 2, 1), torch.ones(n_edge - n_edge // 2, 1)])

    # points along the rod at t = 0
    x_start = torch.rand(n_start, 1)
    t_start = torch.zeros(n_start, 1)

    return (x_in, t_in), (x_edge, t_edge), (x_start, t_start)


def pinn_loss(net, points):
    (x_in, t_in), (x_edge, t_edge), (x_start, t_start) = points
    f = as_function(net)

    pde = (heat_residual(f, x_in, t_in) ** 2).mean()
    bc = (f(x_edge, t_edge) ** 2).mean()
    ic = ((f(x_start, t_start) - torch.sin(math.pi * x_start)) ** 2).mean()
    return pde, bc, ic


def train(steps=10000, lr=1e-3, seed=0, print_every=1000, drop_at=None, weights=(1.0, 1.0, 1.0)):
    # drop_at: step where the learning rate is cut to a tenth (None = never)
    # weights: how much the pde, bc and ic parts count in the total loss
    w_pde, w_bc, w_ic = weights
    torch.manual_seed(seed)
    net = HeatNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    points = make_points()

    history = []
    for step in range(steps):
        if step == drop_at:
            for group in opt.param_groups:
                group["lr"] = lr / 10
        opt.zero_grad()
        pde, bc, ic = pinn_loss(net, points)
        loss = w_pde * pde + w_bc * bc + w_ic * ic
        loss.backward()
        opt.step()
        # history keeps the parts without the weights so runs can be compared
        history.append([pde.item(), bc.item(), ic.item()])
        if print_every and step % print_every == 0:
            print("step", step, "pde", pde.item(), "bc", bc.item(), "ic", ic.item())
    return net, history


def plot_history(history, path):
    h = torch.tensor(history)
    plt.semilogy(h[:, 0], label="pde (heat equation)")
    plt.semilogy(h[:, 1], label="bc (ends)")
    plt.semilogy(h[:, 2], label="ic (start)")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("PINN on the rod: the three loss parts")
    plt.legend()
    plt.savefig(path, dpi=120)
    plt.close()


if __name__ == "__main__":
    net, history = train()
    max_err, rel_l2 = grid_error(net)
    print("max error vs exact:", max_err)
    print("relative L2 error vs exact:", rel_l2)

    # residual on fresh points the network was not trained on
    torch.manual_seed(1)
    x = torch.rand(5000, 1)
    t = torch.rand(5000, 1) * T_END
    r = heat_residual(as_function(net), x, t).detach()
    print("residual on new points | mean |r| =", r.abs().mean().item(), "| max |r| =", r.abs().max().item())

    here = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(here, "..", "docs", "figures")
    make_plot(net, os.path.join(fig_dir, "rod_pinn.png"))
    plot_history(history, os.path.join(fig_dir, "rod_pinn_loss.png"))
