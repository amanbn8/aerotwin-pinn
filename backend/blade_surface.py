# Points on the outside of the blade, each with its outward normal.
# The hot gas heats the blade through its skin, and the condition there is
# about the heat flowing through the surface (see the maths notes):
#   -d(theta)/dn = Bi * (theta - 1)
# d/dn means the slope in the direction pointing straight out of the
# surface, so every surface point needs that direction as well.
#
# A point on the skin is given by two numbers:
#   a = angle that goes once round the section (0 = front edge, top side
#       first, pi = back edge, then the bottom side back to the front)
#   f = height as a fraction (0 = root, 1 = tip)

import os

import numpy as np

from blade_points import (SPAN, TIP_CHORD, camber_line, exact_volume, face_points,
                          half_thickness, section_area, to_blade)

STEP = 1e-6


def skin_point(a, f):
    a = a % (2 * np.pi)
    # same spacing as the outline in the viewer, it keeps the front edge smooth
    u = 0.5 * (1 - np.cos(a))
    side = np.where(a < np.pi, 1.0, -1.0)
    v = camber_line(u) + side * half_thickness(u)
    return to_blade(u, v, f)


def off_back_edge(a):
    # the NACA formula leaves a tiny step (0.003 chords) between the top and
    # bottom side at the back edge. Keep points a little away from it so the
    # small steps below never jump across it.
    gap = 1e-3
    return np.where(np.abs(a - np.pi) < gap, np.pi - gap, a)


def skin_normal(a, f):
    # move a tiny bit round the section and a tiny bit up the blade. The
    # normal is at right angles to both moves, which is the cross product.
    round_it = (skin_point(a + STEP, f) - skin_point(a - STEP, f)) / (2 * STEP)
    up_it = (skin_point(a, f + STEP) - skin_point(a, f - STEP)) / (2 * STEP)
    n = np.cross(round_it, up_it)
    # the length of the cross product is how much surface one small step in
    # a and f covers there, needed to spread the points evenly
    patch = np.linalg.norm(n, axis=-1)
    return n / patch[..., None], patch


def biggest_patch():
    a, f = np.meshgrid(np.linspace(0, 2 * np.pi, 400), np.linspace(0, 1, 100))
    normal, patch = skin_normal(off_back_edge(a), f)
    return patch.max() * 1.01


def side_points(n, seed=0):
    # n random points on the curved sides of the blade with their normals.
    # Picking a and f evenly would bunch the points up where the surface is
    # small (near the tip), so a point is kept with a chance that goes with
    # the size of its patch.
    rng = np.random.default_rng(seed)
    top = biggest_patch()
    pts, normals = [], []
    n_kept = 0
    while n_kept < n:
        a = off_back_edge(2 * np.pi * rng.random(4 * n))
        f = rng.random(4 * n)
        normal, patch = skin_normal(a, f)
        keep = rng.random(4 * n) < patch / top
        pts.append(skin_point(a, f)[keep])
        normals.append(normal[keep])
        n_kept += keep.sum()
    return np.concatenate(pts)[:n], np.concatenate(normals)[:n]


def tip_points(n, seed=0):
    # the flat tip face also faces the gas, its normal points straight up
    pts = face_points(n, 1.0, seed)
    normals = np.zeros_like(pts)
    normals[:, 1] = 1.0
    return pts, normals


def side_area(n=200000, seed=0):
    # area of the curved sides = average patch size times the range of a and f
    rng = np.random.default_rng(seed)
    a = off_back_edge(2 * np.pi * rng.random(n))
    normal, patch = skin_normal(a, rng.random(n))
    return patch.mean() * 2 * np.pi


def tip_area():
    return section_area() * TIP_CHORD ** 2


def volume_from_surface(n=20000):
    # check on the normals: adding up (position . outward normal) over the
    # whole closed surface gives 3 times the volume (divergence theorem).
    # The root face gives 0 because y = 0 there and its normal is (0, -1, 0).
    pts, normals = side_points(n)
    side = side_area() * (pts * normals).sum(axis=1).mean()
    tip = tip_area() * SPAN
    return (side + tip) / 3


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts, normals = side_points(4000)
    tip, tip_normals = tip_points(200)
    print("side points:", pts.shape, "normals:", normals.shape)
    print("normal lengths:", np.linalg.norm(normals, axis=1).min(), "to", np.linalg.norm(normals, axis=1).max())
    print("area of the curved sides:", round(side_area(), 4), "| tip face:", round(tip_area(), 4))
    print("share of side points in the bottom half:", round((pts[:, 1] < SPAN / 2).mean(), 3))
    print("average upward tilt of the side normals:", round(normals[:, 1].mean(), 4))
    print("volume from the surface points:", round(volume_from_surface(), 4))
    print("volume from the formula:       ", round(exact_volume(), 4))

    fig = plt.figure(figsize=(11, 5))

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    show = slice(0, 500)
    ax.quiver(pts[show, 0], pts[show, 2], pts[show, 1],
              normals[show, 0], normals[show, 2], normals[show, 1],
              length=0.08, linewidth=0.5, color="tab:red")
    ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], s=1, color="tab:blue")
    ax.scatter(tip[:, 0], tip[:, 2], tip[:, 1], s=1, color="tab:orange")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_zlabel("y (height)")
    ax.set_yticks([-0.1, 0.1])
    ax.set_box_aspect((1.0, 0.4, 2.2))
    ax.set_title("points on the skin (blue) and tip (orange)\nwith some of the normals (red)")

    # one slice half way up, seen from above
    ax = fig.add_subplot(1, 2, 2)
    a = np.linspace(0, 2 * np.pi, 400)
    ring = skin_point(a, 0.5)
    ax.plot(ring[:, 0], ring[:, 2], color="tab:blue")
    a = off_back_edge(np.linspace(0, 2 * np.pi, 36, endpoint=False))
    p = skin_point(a, 0.5)
    nrm, patch = skin_normal(a, 0.5)
    ax.quiver(p[:, 0], p[:, 2], nrm[:, 0], nrm[:, 2], color="tab:red",
              angles="xy", scale_units="xy", scale=15, width=0.004)
    # leave room round the outline so the arrows are not cut off
    ax.set_xlim(ring[:, 0].min() - 0.1, ring[:, 0].max() + 0.1)
    ax.set_ylim(ring[:, 2].min() - 0.1, ring[:, 2].max() + 0.1)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title("normals on the slice half way up")

    here = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(here, "..", "docs", "figures", "blade_surface.png"), dpi=120, bbox_inches="tight")
    plt.close()
