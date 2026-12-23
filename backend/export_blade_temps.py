# Work out the temperature at every vertex of the blade mesh that the 3D
# viewer draws, at a number of times, and save it as a json file for the
# frontend. The viewer then colours each vertex by its temperature.
#
# The vertices have to come out in exactly the same order as in
# frontend/src/bladeGeometry.js, otherwise the colours land on the wrong
# places. So this file builds the mesh points the same way: the outline of
# the section, stacked along the height, then the root cap and the tip cap.
#
# Needs backend/blade_net.pt, which train_blade.py saves.

import json
import os

import numpy as np
import torch

from blade_points import camber_line, half_thickness, to_blade
from model import HeatNet
from physics_blade import as_function_3d
from train_blade import T_END, at_time

# same numbers as nOutline and nSpan in the frontend
N_OUTLINE = 40
N_SPAN = 30

N_FRAMES = 21  # how many times to save, from t = 0 to T_END

# to turn the scaled numbers back into real ones (see the notes)
T_START = 300.0   # K
T_GAS = 1400.0    # K
SECONDS_PER_UNIT = 0.05 ** 2 / 3.2e-6   # L^2 / alpha, about 780 s


def outline():
    # one section with chord 1: top side from the back edge to the front,
    # then the bottom side back again without repeating the two end points
    u = 0.5 * (1 - np.cos(np.pi * np.arange(N_OUTLINE + 1) / N_OUTLINE))
    top = camber_line(u) + half_thickness(u)
    bottom = camber_line(u) - half_thickness(u)
    return (np.concatenate([u[::-1], u[1:-1]]),
            np.concatenate([top[::-1], bottom[1:-1]]))


def cap(ring):
    # a cap has its own copy of the ring plus one point in the middle
    return np.concatenate([ring, ring.mean(axis=0, keepdims=True)])


def mesh_vertices():
    u, v = outline()
    rings = [to_blade(u, v, k / N_SPAN) for k in range(N_SPAN + 1)]
    return np.concatenate(rings + [cap(rings[0]), cap(rings[-1])])


def load_net(path):
    net = HeatNet(in_dim=4, hidden=48, n_layers=4)
    net.load_state_dict(torch.load(path))
    return net


def temperatures(f, vertices, n_frames=N_FRAMES):
    # one row for each time, one number (theta) for each vertex
    times = np.linspace(0, T_END, n_frames)
    frames = []
    with torch.no_grad():
        for t in times:
            frames.append(f(*at_time(vertices, t))[:, 0].cpu().numpy())
    return times, np.array(frames)


def save(times, frames, path):
    data = {
        "n_vertices": frames.shape[1],
        "seconds": [round(float(t) * SECONDS_PER_UNIT, 2) for t in times],
        "t_start_kelvin": T_START,
        "t_gas_kelvin": T_GAS,
        # 3 decimals is plenty for colours and keeps the file small
        "theta": [[round(float(v), 3) for v in row] for row in frames],
    }
    with open(path, "w") as out:
        json.dump(data, out, separators=(",", ":"))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    net_path = os.path.join(here, "blade_net.pt")
    if not os.path.exists(net_path):
        raise SystemExit("blade_net.pt is missing, run train_blade.py first")

    f = as_function_3d(load_net(net_path), t_scale=T_END)
    vertices = mesh_vertices()
    times, frames = temperatures(f, vertices)

    out_dir = os.path.join(here, "..", "frontend", "public")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "blade_temps.json")
    save(times, frames, out_path)

    print("vertices:", len(vertices), "| frames:", len(frames))
    print("file size: %.0f kB" % (os.path.getsize(out_path) / 1000))
    print("seconds | min | mean | max (theta on the mesh)")
    for i in [0, 2, 5, 10, 20]:
        row = frames[i]
        print("  %5.1f | %.3f | %.3f | %.3f" % (times[i] * SECONDS_PER_UNIT, row.min(), row.mean(), row.max()))
    root_ring = frames[:, :len(outline()[0])]
    print("root ring, mean over all times: %.3f" % root_ring.mean())
