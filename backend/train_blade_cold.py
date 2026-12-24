# The blade PINN again, but with the cold start built into the network.
#
# In train_blade.py the start (theta = 0 at t = 0) is one of the loss parts,
# and the trained network gets it wrong: on the skin it is off by 0.1 on
# average at t = 0. Here the answer of the network is multiplied by a ramp
# that is 0 at t = 0 (cold_start_function in physics_blade.py), so the start
# is exact and only the pde, gas and root parts are left to learn.
#
# python train_blade_cold.py        trains with RISE and compares with the
#                                   old network (needs backend/blade_net.pt)
# python train_blade_cold.py all    trains every value in RISES, this is how
#                                   I picked RISE (takes a while)

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from blade_points import inside_points, root_points
from blade_surface import side_points
from export_blade_temps import SECONDS_PER_UNIT, mesh_vertices, temperatures
from model import HeatNet
from physics_blade import gas_residual, heat_residual_3d, root_residual
from train_blade import T_END, at_time, make_function, report, train

RISES = [0.02, 0.1, 0.3, 1.0]
RISE = 1.0   # the one that came out best, see the notes

FRACTIONS = [0.02, 0.1, 0.25, 0.5, 1.0]


def check(f, n=3000, seed=77):
    # How well the three rules hold on new points at a few times.
    # One row for each time: mean |pde residual|, mean |gas residual|,
    # mean |root residual|
    inside, kept = inside_points(n, seed=seed)
    skin, normals = side_points(n, seed=seed)
    normals = torch.tensor(normals, dtype=torch.float32)
    root = root_points(n // 5, seed=seed)
    rows = []
    for frac in FRACTIONS:
        t = frac * T_END
        pde = heat_residual_3d(f, *at_time(inside, t)).detach().abs().mean().item()
        gas = gas_residual(f, *at_time(skin, t), normals).detach().abs().mean().item()
        at_root = root_residual(f, *at_time(root, t)).detach().abs().mean().item()
        rows.append([frac, pde, gas, at_root])
    return rows


def start_error(f, n=3000, seed=77):
    # theta at t = 0 should be 0 everywhere, inside and on the skin
    inside, kept = inside_points(n, seed=seed)
    skin, normals = side_points(n, seed=seed)
    with torch.no_grad():
        # .cpu() because deepxde moves everything to the mac gpu if it was imported
        a = f(*at_time(inside, 0.0))[:, 0].cpu().numpy()
        b = f(*at_time(skin, 0.0))[:, 0].cpu().numpy()
    return a, b


def print_check(name, f):
    print(name)
    print("  fraction of T_END | pde | gas | root   (mean size of each residual)")
    for row in check(f):
        print("  %.2f | %.2f | %.3f | %.3f" % tuple(row))
    a, b = start_error(f)
    print("  theta at t = 0: inside mean |.| %.3f, biggest %.3f | skin mean |.| %.3f, biggest %.3f"
          % (np.abs(a).mean(), np.abs(a).max(), np.abs(b).mean(), np.abs(b).max()))


def print_mesh(name, f):
    # what the 3D viewer would show: coolest, mean and hottest mesh point in kelvin
    times, frames = temperatures(f, mesh_vertices())
    kelvin = 300 + 1100 * frames
    print(name, "on the viewer mesh: seconds | coolest | mean | hottest (K)")
    for i in [0, 1, 2, 5, 10, 20]:
        print("  %5.1f | %.0f | %.0f | %.0f"
              % (times[i] * SECONDS_PER_UNIT, kelvin[i].min(), kelvin[i].mean(), kelvin[i].max()))


def plot_compare(f_old, f_cold, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    a, old_skin = start_error(f_old)
    a, cold_skin = start_error(f_cold)
    bins = np.linspace(-0.2, 0.6, 41)
    left.hist(old_skin, bins=bins, label="start as a loss part", alpha=0.7)
    left.hist(cold_skin, bins=bins, label="start built in", alpha=0.7)
    left.set_xlabel("theta on the skin at t = 0 (should be 0)")
    left.set_ylabel("number of points")
    left.set_yscale("log")
    left.legend()

    old = np.array(check(f_old))
    cold = np.array(check(f_cold))
    right.semilogy(100 * old[:, 0], old[:, 1], "o-", label="start as a loss part")
    right.semilogy(100 * cold[:, 0], cold[:, 1], "s-", label="start built in")
    right.set_xlabel("time (% of the run)")
    right.set_ylabel("mean |pde residual| on new points")
    right.legend()

    fig.suptitle("Blade PINN: learning the cold start vs building it in")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def load_old(path):
    net = HeatNet(in_dim=4, hidden=48, n_layers=4)
    net.load_state_dict(torch.load(path))
    return make_function(net)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))

    if len(sys.argv) > 1 and sys.argv[1] == "all":
        for rise in RISES:
            net, history = train(print_every=0, rise=rise)
            print_check("rise = %s" % rise, make_function(net, rise))
        sys.exit()

    net, history = train(rise=RISE)
    f_cold = make_function(net, RISE)
    report(f_cold)
    print_check("start built in (rise = %s)" % RISE, f_cold)
    print_mesh("start built in", f_cold)
    torch.save(net.state_dict(), os.path.join(here, "blade_net_cold.pt"))

    old_path = os.path.join(here, "blade_net.pt")
    if os.path.exists(old_path):
        f_old = load_old(old_path)
        print_check("start as a loss part (train_blade.py)", f_old)
        print_mesh("start as a loss part", f_old)
        plot_compare(f_old, f_cold, os.path.join(here, "..", "docs", "figures", "blade_cold_start.png"))
    else:
        print("blade_net.pt is missing, run train_blade.py first to get the comparison")
