# A reference answer for the blade, worked out the ordinary way, without a
# neural network, so that the two PINNs can be compared with something.
#
# The blade is cut into small cubes of side h. Heat flows between cubes that
# touch, in from the gas through every cube face on the outside, and in from
# the root through the bottom faces. Then time is stepped forward in small
# steps (finite volumes, explicit Euler).
#
# For one cube, with everything in the scaled units of the notes:
#   d(theta)/dt = sum over neighbours (theta_nb - theta) / h^2
#               + gas faces:  w * (1 - theta) / ((1 / Bi + h / 2) * h)
#               + root face:  (theta_root - theta) * 2 / h^2
# The h / 2 is the half cube between the face and the middle of the cube.
#
# A surface made of cube faces is a staircase and has more area than the
# smooth blade. So every outside face gets a weight w = the part of the
# real normal that points along that face. Added up, that gives the real
# area back (checked in the tests and printed below).

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from blade_points import SPAN, bounding_box, camber_line, exact_volume, is_inside, section_area, to_section
from blade_surface import off_back_edge, side_area, skin_normal, tip_area
from export_blade_temps import SECONDS_PER_UNIT, load_net
from physics_blade import BI, THETA_ROOT
from train_blade import T_END, at_time, make_function
from train_blade_cold import RISE

# the six directions a cube has a neighbour in: (axis, +1 or -1)
DIRECTIONS = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]

FRACTIONS = [0.02, 0.1, 0.25, 0.5, 1.0]


def neighbours(mask):
    # mask is a 3D array, True for the cubes that are part of the shape.
    # The cubes inside are numbered 0, 1, 2, ... and for each one this gives
    # the number of its neighbour in each of the six directions, or -1 if
    # there is none (then that face is on the outside).
    number = -np.ones(np.array(mask.shape) + 2, dtype=np.int64)
    number[1:-1, 1:-1, 1:-1][mask] = np.arange(mask.sum())
    i, j, k = [c + 1 for c in np.nonzero(mask)]
    nb = np.zeros((mask.sum(), 6), dtype=np.int64)
    for d, (axis, sign) in enumerate(DIRECTIONS):
        move = [0, 0, 0]
        move[axis] = sign
        nb[:, d] = number[i + move[0], j + move[1], k + move[2]]
    return nb


def solve(nb, gas, root, h, t_end, save_at, bi=BI, theta_root=THETA_ROOT):
    # nb    neighbours of every cube (from the function above)
    # gas   for every cube, the weights of its gas faces added up
    # root  for every cube, 1 if its bottom face is on the root, else 0
    # Starts cold (theta = 0) and returns theta of every cube at the times
    # in save_at.
    has = nb >= 0
    dt = h * h / 8   # small enough to be stable, the limit is about h^2 / 7
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps
    gas_rate = gas / ((1 / bi + h / 2) * h)
    root_rate = root * 2 / h ** 2
    save_steps = [int(round(t / dt)) for t in save_at]

    theta = np.zeros(len(nb))
    saved = []
    for step in range(n_steps + 1):
        while len(saved) < len(save_steps) and save_steps[len(saved)] == step:
            saved.append(theta.copy())
        flow = np.zeros(len(nb))
        for d in range(6):
            flow += has[:, d] * (theta[nb[:, d]] - theta)
        theta = theta + dt * (flow / h ** 2 + gas_rate * (1 - theta) + root_rate * (theta_root - theta))
    return np.array(saved)


def blade_grid(n_y):
    # cubes of side h = SPAN / n_y, kept if their middle is inside the blade
    h = SPAN / n_y
    low, high = bounding_box()
    x = np.arange(low[0] - h, high[0] + h, h) + h / 2
    y = (np.arange(n_y) + 0.5) * h
    z = np.arange(low[2] - h, high[2] + h, h) + h / 2
    grid = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)
    mask = is_inside(grid)
    layer = np.nonzero(mask)[1]   # which layer in y every cube is in
    return grid[mask], mask, layer, h


def normal_near(points):
    # the outward normal of the skin next to each point: go to section
    # coordinates, see if the point is on the top or the bottom side, and
    # take the skin normal at the same place along the chord
    u, v, f = to_section(points)
    u = np.clip(u, 0, 1)
    f = np.clip(f, 0, 1)
    a = np.arccos(1 - 2 * u)
    a = np.where(v >= camber_line(u), a, 2 * np.pi - a)
    normal, patch = skin_normal(off_back_edge(a), f)
    return normal


def blade_faces(centres, nb, layer, n_y, h):
    # the gas weights and the root faces for the blade
    gas = np.zeros(len(nb))
    root = np.zeros(len(nb))
    for d, (axis, sign) in enumerate(DIRECTIONS):
        outside = nb[:, d] < 0
        if (axis, sign) == (1, -1):
            # the bottom faces of the bottom layer are the root
            root[outside & (layer == 0)] = 1
            outside = outside & (layer > 0)
        face = centres[outside].copy()
        face[:, axis] += sign * h / 2
        w = np.abs(normal_near(face)[:, axis])
        if (axis, sign) == (1, 1):
            # the top faces of the top layer are the flat tip
            w[layer[outside] == n_y - 1] = 1
        gas[outside] += w
    return gas, root


def reference(n_y, save_at):
    centres, mask, layer, h = blade_grid(n_y)
    nb = neighbours(mask)
    gas, root = blade_faces(centres, nb, layer, n_y, h)
    theta = solve(nb, gas, root, h, T_END, save_at)
    sizes = {"cubes": len(nb), "h": h, "volume": len(nb) * h ** 3,
             "gas area": gas.sum() * h ** 2, "root area": root.sum() * h ** 2}
    return centres, theta, sizes


def network_at(f, points, t, batch=50000):
    out = []
    with torch.no_grad():
        for start in range(0, len(points), batch):
            out.append(f(*at_time(points[start:start + batch], t))[:, 0].cpu().numpy())
    return np.concatenate(out)


def compare(f, centres, theta_ref, times):
    # one row for each time: mean theta of the network, then its difference
    # from the reference (mean, the size 95% of the cubes are within, and
    # the biggest), then the hottest value of the network
    rows = []
    for t, ref in zip(times, theta_ref):
        net = network_at(f, centres, t)
        diff = np.abs(net - ref)
        rows.append([net.mean(), diff.mean(), np.percentile(diff, 95), diff.max(), net.max()])
    return np.array(rows)


def plot_compare(times, theta_ref, old, cold, path):
    seconds = np.array(times) * SECONDS_PER_UNIT
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    left.plot(seconds, theta_ref.mean(axis=1), "k-", label="reference (grid)")
    left.plot(seconds, old[:, 0], "o", markersize=4, label="PINN, start as a loss part")
    left.plot(seconds, cold[:, 0], "s", markersize=4, label="PINN, start built in")
    left.set_xlabel("time (s)")
    left.set_ylabel("mean theta over the blade")
    left.legend()

    right.semilogy(seconds, old[:, 1], "o-", markersize=4, label="PINN, start as a loss part")
    right.semilogy(seconds, cold[:, 1], "s-", markersize=4, label="PINN, start built in")
    right.set_xlabel("time (s)")
    right.set_ylabel("mean |PINN - reference|")
    right.legend()

    fig.suptitle("The two blade PINNs against the grid solution")
    fig.subplots_adjust(wspace=0.3)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n_y = int(sys.argv[1]) if len(sys.argv) > 1 else 220

    times = [frac * T_END for frac in FRACTIONS]
    print("real blade: volume %.4f | gas area %.3f | root area %.4f"
          % (exact_volume(), side_area() + tip_area(), section_area()))

    # two coarser grids first, to see how much the answer still depends on h
    print("layers | cubes | volume | gas area | root area | mean theta at", FRACTIONS)
    for n in [n_y // 2, 3 * n_y // 4]:
        centres, theta, sizes = reference(n, times)
        print("  %d | %d | %.4f | %.3f | %.4f |" % (n, sizes["cubes"], sizes["volume"],
              sizes["gas area"], sizes["root area"]), theta.mean(axis=1).round(4))

    many_times = list(np.linspace(0, T_END, 21))
    centres, theta_all, sizes = reference(n_y, sorted(times + many_times))
    all_times = sorted(times + many_times)
    print("  %d | %d | %.4f | %.3f | %.4f |" % (n_y, sizes["cubes"], sizes["volume"],
          sizes["gas area"], sizes["root area"]),
          np.array([theta_all[all_times.index(t)].mean() for t in times]).round(4))

    nets = {}
    for name, file, rise in [("start as a loss part", "blade_net.pt", None),
                             ("start built in", "blade_net_cold.pt", RISE)]:
        path = os.path.join(here, file)
        if not os.path.exists(path):
            raise SystemExit(file + " is missing, run train_blade.py and train_blade_cold.py first")
        nets[name] = make_function(load_net(path), rise)

    results = {}
    for name, f in nets.items():
        results[name] = compare(f, centres, theta_all, all_times)
        print(name)
        print("  fraction | reference mean | PINN mean | mean difference | 95% within | biggest difference"
              " | reference hottest | PINN hottest")
        for t in times:
            i = all_times.index(t)
            row = results[name][i]
            print("  %.2f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f"
                  % (t / T_END, theta_all[i].mean(), row[0], row[1], row[2], row[3], theta_all[i].max(), row[4]))

    plot_compare(all_times, theta_all, results["start as a loss part"], results["start built in"],
                 os.path.join(here, "..", "docs", "figures", "blade_reference.png"))
