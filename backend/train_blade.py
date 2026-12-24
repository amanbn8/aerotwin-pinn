# Train the network on the blade using only the physics.
# The loss has four parts and there is no temperature data anywhere:
#   1. pde   - heat equation in 3D at random points inside the blade
#   2. gas   - the gas heating the skin and the tip (uses the normals)
#   3. root  - the root face is held at THETA_ROOT
#   4. start - the whole blade is cold (theta = 0) at t = 0
# The learning rate is cut for the last tenth of the steps, like on the rod.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from blade_points import exact_volume, inside_points, root_points, section_area
from blade_surface import side_area, side_points, tip_area, tip_points
from check_blade_physics import blade_data
from model import HeatNet
from physics_blade import (as_function_3d, cold_start_function, gas_residual, heat_residual_3d,
                           normal_slope, root_residual, slope, to_columns, with_grad)

# The blade is thin, so it heats up fast. In scaled time it is nearly done
# by 0.05, which is about 39 seconds for a 5 cm chord.
T_END = 0.05

# how much the pde, gas, root and start parts count
WEIGHTS = (0.1, 10.0, 10.0, 10.0)


def at_time(points, t):
    # the same points, all at one time t -> columns x, y, z, t
    return to_columns(np.concatenate([points, np.full((len(points), 1), t)], axis=1))


def training_points():
    data = blade_data(n_inside=3000, n_skin=1500, n_tip=200, n_root=300, t_end=T_END)
    # points inside the blade at t = 0 for the starting condition
    start, kept = inside_points(1000, seed=10)
    data["start"] = at_time(start, 0.0)
    return data


def blade_loss(f, data):
    pde = (heat_residual_3d(f, *data["inside"]) ** 2).mean()
    gas = (gas_residual(f, *data["gas"], data["normals"]) ** 2).mean()
    root = (root_residual(f, *data["root"]) ** 2).mean()
    start = (f(*data["start"]) ** 2).mean()
    return pde, gas, root, start


def make_function(net, rise=None):
    # rise = None: the plain network, the start is one of the loss parts
    # rise = a number: the cold start is built in (see cold_start_function)
    if rise is None:
        return as_function_3d(net, t_scale=T_END)
    return cold_start_function(net, t_scale=T_END, rise=rise)


def train(steps=10000, lr=1e-3, seed=0, print_every=1000, data=None, rise=None):
    torch.manual_seed(seed)
    net = HeatNet(in_dim=4, hidden=48, n_layers=4)
    f = make_function(net, rise)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    if data is None:
        data = training_points()

    history = []
    for step in range(steps):
        if step == int(0.9 * steps):
            for group in opt.param_groups:
                group["lr"] = lr / 10
        opt.zero_grad()
        parts = blade_loss(f, data)
        loss = sum(w * p for w, p in zip(WEIGHTS, parts))
        loss.backward()
        opt.step()
        # history keeps the parts without the weights
        history.append([p.item() for p in parts])
        if print_every and step % print_every == 0:
            print("step", step, "pde %.2e | gas %.2e | root %.2e | start %.2e" % tuple(history[-1]))
    return net, history


def heat_balance(f, t, n=3000, seed=77):
    # Check that does not use the loss: the heat building up inside the blade
    # must equal the heat coming in through its surface.
    #   volume * average of d(theta)/dt  =  sum over the faces of
    #                                       area * average of d(theta)/dn
    # (this is the heat equation added up over the whole blade)
    inside, kept = inside_points(n, seed=seed)
    x, y, z, tt = with_grad(*at_time(inside, t))
    rate = exact_volume() * slope(f(x, y, z, tt), tt).mean().item()

    skin, skin_normals = side_points(n, seed=seed)
    tip, tip_normals = tip_points(n // 5, seed=seed)
    root = root_points(n // 5, seed=seed)
    root_normals = np.zeros_like(root)
    root_normals[:, 1] = -1.0

    flow = 0.0
    for pts, normals, area in [(skin, skin_normals, side_area()), (tip, tip_normals, tip_area()),
                               (root, root_normals, section_area())]:
        dn, theta = normal_slope(f, *at_time(pts, t), torch.tensor(normals, dtype=torch.float32))
        flow += area * dn.mean().item()
    return rate, flow


def report(f, n=3000, seed=77):
    # everything here is measured on new points, not the training ones
    inside, kept = inside_points(n, seed=seed)
    print("fraction of T_END | mean theta | min | max | mean |r| | heat building up | heat coming in")
    for frac in [0.0, 0.1, 0.25, 0.5, 1.0]:
        t = frac * T_END
        theta = f(*at_time(inside, t)).detach()
        r = heat_residual_3d(f, *at_time(inside, t)).detach()
        rate, flow = heat_balance(f, t, n, seed)
        print("  %.2f | %.3f | %.3f | %.3f | %.2f | %.2f | %.2f"
              % (frac, theta.mean(), theta.min(), theta.max(), r.abs().mean(), rate, flow))


def plot_history(history, path):
    h = torch.tensor(history)
    for i, name in enumerate(["pde (heat equation)", "gas (skin and tip)", "root", "start"]):
        plt.semilogy(h[:, i], label=name, linewidth=0.8)
    plt.xlabel("step")
    plt.ylabel("loss part (without the weight)")
    plt.title("PINN on the blade: the four loss parts")
    plt.legend()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_blade(f, path):
    # temperature on the skin at three times
    skin, normals = side_points(4000, seed=5)
    fig = plt.figure(figsize=(12, 5))
    for i, frac in enumerate([0.1, 0.25, 1.0]):
        theta = f(*at_time(skin, frac * T_END)).detach()[:, 0]
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        dots = ax.scatter(skin[:, 0], skin[:, 2], skin[:, 1], s=2, c=theta, cmap="inferno", vmin=0, vmax=1)
        ax.set_yticks([-0.1, 0.1])
        ax.set_box_aspect((1.0, 0.4, 2.2))
        ax.set_title("t = %.0f%% of the run" % (100 * frac))
    fig.colorbar(dots, ax=fig.axes, shrink=0.6, label="theta (0 = start, 1 = gas)")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    net, history = train()
    f = as_function_3d(net, t_scale=T_END)
    report(f)

    here = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(here, "..", "docs", "figures")
    plot_history(history, os.path.join(fig_dir, "blade_pinn_loss.png"))
    plot_blade(f, os.path.join(fig_dir, "blade_pinn.png"))
    # keep the trained network for the 3D viewer (not committed, see .gitignore)
    torch.save(net.state_dict(), os.path.join(here, "blade_net.pt"))
