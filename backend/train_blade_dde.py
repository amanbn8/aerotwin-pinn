# The same blade problem as train_blade.py, but set up with the DeepXDE
# library instead of my own training loop.
#
# What DeepXDE does for me: it picks the training points, works out the
# derivatives, builds the loss from the pde and the conditions, and runs
# the optimiser. What I still give it: the blade shape (as points, because
# it has no ready-made twisted blade), the equation and the conditions.
#
# Run with the PyTorch backend:  DDE_BACKEND=pytorch python train_blade_dde.py

import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from blade_points import inside_points, root_points
from blade_surface import side_points, tip_points
from physics_blade import BI, THETA_ROOT, as_function_3d
from train_blade import T_END, WEIGHTS, at_time, report

N_INSIDE = 3000
N_SKIN = 1500
N_TIP = 200
N_ROOT = 300
N_START = 1000


def blade_geometry():
    # DeepXDE has boxes, spheres and so on, but not this blade. It can take
    # a shape as a cloud of points: points inside, points on the surface,
    # and the outward normal at every surface point.
    inside, kept = inside_points(N_INSIDE, seed=1)
    skin, skin_normals = side_points(N_SKIN, seed=2)
    tip, tip_normals = tip_points(N_TIP, seed=3)
    root = root_points(N_ROOT, seed=4)
    root_normals = np.zeros_like(root)
    root_normals[:, 1] = -1.0  # the root face looks straight down

    surface = np.concatenate([skin, tip, root])
    normals = np.concatenate([skin_normals, tip_normals, root_normals])
    return dde.geometry.PointCloud(inside, boundary_points=surface, boundary_normals=normals)


def pde(x, theta):
    # x has the columns x, y, z, t
    theta_t = dde.grad.jacobian(theta, x, i=0, j=3)
    theta_xx = dde.grad.hessian(theta, x, i=0, j=0)
    theta_yy = dde.grad.hessian(theta, x, i=1, j=1)
    theta_zz = dde.grad.hessian(theta, x, i=2, j=2)
    return theta_t - (theta_xx + theta_yy + theta_zz)


def on_root(x, on_boundary):
    # the root face is the part of the surface at height 0
    return on_boundary and np.isclose(x[1], 0)


def on_gas(x, on_boundary):
    return on_boundary and not np.isclose(x[1], 0)


def gas_heating(x, theta):
    # DeepXDE wants the condition as d(theta)/dn = something
    return BI * (1 - theta)


def scale_time(x):
    # same trick as in train_blade.py: the network sees t / T_END
    return torch.cat([x[:, :3], x[:, 3:] / T_END], dim=1)


def build_model(seed=0):
    dde.config.set_random_seed(seed)
    space_time = dde.geometry.GeometryXTime(blade_geometry(), dde.geometry.TimeDomain(0, T_END))

    gas = dde.icbc.RobinBC(space_time, gas_heating, on_gas)
    root = dde.icbc.DirichletBC(space_time, lambda x: THETA_ROOT, on_root)
    start = dde.icbc.IC(space_time, lambda x: 0, lambda x, on_initial: on_initial)

    data = dde.data.TimePDE(space_time, pde, [gas, root, start], num_domain=N_INSIDE,
                            num_boundary=N_SKIN + N_TIP + N_ROOT, num_initial=N_START)
    net = dde.nn.FNN([4] + [48] * 4 + [1], "tanh", "Glorot normal")
    net.apply_feature_transform(scale_time)
    return dde.Model(data, net)


def train(steps=10000, lr=1e-3, seed=0, display_every=1000):
    model = build_model(seed)
    # same weights and the same learning rate cut as in my own version
    model.compile("adam", lr=lr, loss_weights=list(WEIGHTS),
                  decay=("step", int(0.9 * steps), 0.1))
    history, state = model.train(iterations=steps, display_every=display_every)
    return model, history


def as_function(net):
    # so the checks from train_blade.py can be used on the DeepXDE network
    def f(x, y, z, t):
        return net(torch.cat([x, y, z, t], dim=1))
    return f


def compare(f_dde, f_mine, n=3000, seed=77):
    # the two networks on the same new points
    inside, kept = inside_points(n, seed=seed)
    rows = []
    for frac in [0.0, 0.1, 0.25, 0.5, 1.0]:
        a = f_dde(*at_time(inside, frac * T_END)).detach()[:, 0]
        b = f_mine(*at_time(inside, frac * T_END)).detach()[:, 0]
        # .cpu() because DeepXDE moves everything to the GPU when there is one
        rows.append((frac, a.cpu().numpy(), b.cpu().numpy()))
    return rows


def plot_compare(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (frac, a, b) in zip(axes, [rows[1], rows[2], rows[4]]):
        ax.scatter(b, a, s=2)
        ax.plot([0, 1], [0, 1], color="black", linewidth=0.8)
        ax.set_xlabel("theta, my PyTorch version")
        ax.set_ylabel("theta, DeepXDE version")
        ax.set_title("t = %.0f%% of the run" % (100 * frac))
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_history(history, path):
    steps = history.steps
    parts = np.array(history.loss_train)
    for i, name in enumerate(["pde (heat equation)", "gas (skin and tip)", "root", "start"]):
        # DeepXDE stores the parts with the weights already in, so take them out
        plt.semilogy(steps, parts[:, i] / WEIGHTS[i], label=name, marker="o", markersize=3)
    plt.xlabel("step")
    plt.ylabel("loss part (without the weight)")
    plt.title("DeepXDE on the blade: the four loss parts")
    plt.legend()
    plt.savefig(path, dpi=120)
    plt.close()


if __name__ == "__main__":
    from export_blade_temps import load_net

    model, history = train()
    f_dde = as_function(model.net)
    print("DeepXDE version, on new points:")
    report(f_dde)

    here = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(here, "..", "docs", "figures")
    plot_history(history, os.path.join(fig_dir, "blade_dde_loss.png"))
    torch.save(model.net.state_dict(), os.path.join(here, "blade_net_dde.pt"))

    mine_path = os.path.join(here, "blade_net.pt")
    if os.path.exists(mine_path):
        f_mine = as_function_3d(load_net(mine_path), t_scale=T_END)
        rows = compare(f_dde, f_mine)
        print("fraction of T_END | mean DeepXDE | mean mine | mean abs difference | biggest difference")
        for frac, a, b in rows:
            print("  %.2f | %.3f | %.3f | %.3f | %.3f"
                  % (frac, a.mean(), b.mean(), np.abs(a - b).mean(), np.abs(a - b).max()))
        plot_compare(rows, os.path.join(fig_dir, "blade_dde_compare.png"))
    else:
        print("blade_net.pt is missing, run train_blade.py to compare the two versions")
