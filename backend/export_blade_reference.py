# Put the grid answer from blade_reference.py on the mesh of the 3D viewer,
# so the viewer can show it next to the network's answer and colour the
# blade by the difference between the two.
#
# The grid has its numbers in the middle of small cubes, the mesh points sit
# on the skin. So every mesh point takes the cube whose middle is closest to
# it, which is less than one cube away almost everywhere.
#
# For the difference the network is asked at the middle of that same cube,
# not at the mesh point, so the two answers are compared at the same place.
#
# Needs backend/blade_net.pt, which train_blade.py saves. Takes about a
# minute, nearly all of it is the grid solution.

import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

from blade_reference import network_at, reference
from export_blade_temps import N_FRAMES, N_OUTLINE, N_SPAN, SECONDS_PER_UNIT, load_net, mesh_vertices
from train_blade import T_END, make_function

# cubes along the height. The notes use 220, but with 220 the back edge of
# the blade showed slanted stripes in the difference. With 330 they are much
# weaker and the big patches stay the same, so the stripes came from the
# staircase of the grid and not from the network.
N_LAYERS = 330


def nearest_cube(vertices, centres):
    # for every mesh point: the number of the closest cube and how far its
    # middle is from the point
    distance, index = cKDTree(centres).query(vertices)
    return index, distance


def on_mesh(f, centres, theta_ref, times, index):
    # theta_ref has one row for each time and one number for each cube.
    # Gives two tables with one number for each mesh point: the grid answer,
    # and the network minus the grid (above zero = the network is too hot).
    grid = theta_ref[:, index]
    net = np.array([network_at(f, centres[index], t) for t in times])
    return grid, net - grid


def parts():
    # the ring points of the mesh split into the places I want to look at
    # separately. Every ring starts at the back edge and has the front edge
    # half way. The two caps are left out, they repeat the root and tip rings.
    n_ring = 2 * N_OUTLINE
    n_rings = N_SPAN + 1
    ring = np.arange(n_rings * n_ring) // n_ring
    along = np.arange(n_rings * n_ring) % n_ring
    back = (along <= 2) | (along >= n_ring - 2)
    names = {
        "root ring": ring == 0,
        "tip ring": ring == N_SPAN,
        "back edge": back & (ring > 0) & (ring < N_SPAN),
        "rest of the skin": ~back & (ring > 0) & (ring < N_SPAN),
    }
    return names


def save(times, grid, difference, sizes, path):
    def rows(table):
        return [[round(float(v), 3) for v in row] for row in table]

    data = {
        "n_vertices": grid.shape[1],
        "seconds": [round(float(t) * SECONDS_PER_UNIT, 2) for t in times],
        "cubes": int(sizes["cubes"]),
        "cube_size": round(float(sizes["h"]), 4),
        "theta": rows(grid),
        "difference": rows(difference),
    }
    with open(path, "w") as out:
        json.dump(data, out, separators=(",", ":"))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    n_y = int(sys.argv[1]) if len(sys.argv) > 1 else N_LAYERS
    net_path = os.path.join(here, "blade_net.pt")
    if not os.path.exists(net_path):
        raise SystemExit("blade_net.pt is missing, run train_blade.py first")

    times = list(np.linspace(0, T_END, N_FRAMES))
    centres, theta_ref, sizes = reference(n_y, times)
    vertices = mesh_vertices()
    index, distance = nearest_cube(vertices, centres)
    f = make_function(load_net(net_path))
    grid, difference = on_mesh(f, centres, theta_ref, times, index)

    out_path = os.path.join(here, "..", "frontend", "public", "blade_reference.json")
    save(times, grid, difference, sizes, out_path)

    h = sizes["h"]
    print("cubes:", sizes["cubes"], "| cube size: %.4f" % h, "| mesh points:", len(vertices))
    print("different cubes used:", len(np.unique(index)))
    print("mesh point to the middle of its cube, in cubes: mean %.2f | 95%% within %.2f | biggest %.2f"
          % (distance.mean() / h, np.percentile(distance, 95) / h, distance.max() / h))
    print("file size: %.0f kB" % (os.path.getsize(out_path) / 1000))

    shown = [0, 1, 2, 5, 10, 20]
    print("seconds | grid min | mean | max | mean size of difference | most too cold | most too hot")
    for i in shown:
        d = difference[i]
        print("  %5.1f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f" % (times[i] * SECONDS_PER_UNIT,
              grid[i].min(), grid[i].mean(), grid[i].max(), np.abs(d).mean(), d.min(), d.max()))

    print("mean size of the difference by part of the blade, at the same times")
    for name, where in parts().items():
        d = np.abs(difference[:, :len(where)][:, where]).mean(axis=1)
        print("  %-16s (%4d points) |" % (name, where.sum()), " | ".join("%.3f" % d[i] for i in shown))
