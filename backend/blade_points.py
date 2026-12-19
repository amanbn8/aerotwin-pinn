# Collocation points for the blade.
# On the rod the points were just random numbers between 0 and 1. The blade
# is a twisted, tapered aerofoil, so I need to know if a point is inside it.
# The shape is the same one the 3D viewer draws (frontend/src/bladeGeometry.js):
# a NACA aerofoil section stacked along the height, getting smaller and more
# twisted towards the tip. Lengths are in root chords, y is the height.
#
# To get random points inside the blade I throw random points into a box
# around it and keep the ones that land inside.

import math
import os

import numpy as np

# same numbers as bladeSettings in the frontend
SPAN = 2.2
TIP_CHORD = 0.65
TWIST_DEG = 28
THICKNESS = 0.16
CAMBER = 0.09
CAMBER_POS = 0.4
PIVOT = 0.4  # the section is twisted about a point 40% along the chord


def half_thickness(u):
    # NACA 4-digit thickness at chord position u (0 = front, 1 = back)
    return 5 * THICKNESS * (0.2969 * np.sqrt(u) - 0.126 * u - 0.3516 * u ** 2
                            + 0.2843 * u ** 3 - 0.1036 * u ** 4)


def camber_line(u):
    front = (CAMBER / CAMBER_POS ** 2) * (2 * CAMBER_POS * u - u ** 2)
    back = (CAMBER / (1 - CAMBER_POS) ** 2) * (1 - 2 * CAMBER_POS + 2 * CAMBER_POS * u - u ** 2)
    return np.where(u < CAMBER_POS, front, back)


def chord_at(f):
    # f is the height as a fraction, 0 at the root and 1 at the tip
    return 1 + (TIP_CHORD - 1) * f


def twist_at(f):
    return math.radians(TWIST_DEG) * f


def to_blade(u, v, f):
    # section coordinates (u along the chord, v across it) at height f -> x, y, z
    chord = chord_at(f)
    angle = twist_at(f)
    px = (u - PIVOT) * chord
    pz = v * chord
    x = px * np.cos(angle) - pz * np.sin(angle)
    z = px * np.sin(angle) + pz * np.cos(angle)
    # f can be one number for a whole slice, so make y the same shape as x
    y = SPAN * f * np.ones_like(x)
    return np.stack([x, y, z], axis=-1)


def to_section(points):
    # the other way round: undo the twist and the taper
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    f = y / SPAN
    chord = chord_at(f)
    angle = twist_at(f)
    px = x * np.cos(angle) + z * np.sin(angle)
    pz = -x * np.sin(angle) + z * np.cos(angle)
    return px / chord + PIVOT, pz / chord, f


def is_inside(points):
    u, v, f = to_section(points)
    ok = (f >= 0) & (f <= 1) & (u >= 0) & (u <= 1)
    # sqrt in the thickness formula does not like u outside 0..1
    u = np.clip(u, 0, 1)
    middle = camber_line(u)
    half = half_thickness(u)
    return ok & (v >= middle - half) & (v <= middle + half)


def section_outline(n=60):
    # points round one section with chord 1, used for the box and for plots
    u = 0.5 * (1 - np.cos(np.pi * np.arange(n + 1) / n))
    top = camber_line(u) + half_thickness(u)
    bottom = camber_line(u) - half_thickness(u)
    return np.concatenate([u, u[::-1]]), np.concatenate([top, bottom[::-1]])


def bounding_box():
    # smallest box that holds the blade, found from the outline at 31 heights
    u, v = section_outline()
    rings = [to_blade(u, v, f) for f in np.linspace(0, 1, 31)]
    pts = np.concatenate(rings)
    return pts.min(axis=0), pts.max(axis=0)


def inside_points(n, seed=0):
    # n random points spread evenly through the volume of the blade
    # also returns the fraction of box points that were kept
    rng = np.random.default_rng(seed)
    low, high = bounding_box()
    kept = []
    n_kept = 0
    n_tried = 0
    while n_kept < n:
        batch = low + (high - low) * rng.random((4 * n, 3))
        good = batch[is_inside(batch)]
        kept.append(good)
        n_kept += len(good)
        n_tried += len(batch)
    return np.concatenate(kept)[:n], n_kept / n_tried


def face_points(n, f, seed=0):
    # n random points on the flat cut through the blade at height f
    rng = np.random.default_rng(seed)
    u_out, v_out = section_outline()
    kept = []
    n_kept = 0
    while n_kept < n:
        u = rng.random(4 * n)
        v = v_out.min() + (v_out.max() - v_out.min()) * rng.random(4 * n)
        pts = to_blade(u, v, f)
        good = pts[is_inside(pts)]
        kept.append(good)
        n_kept += len(good)
    return np.concatenate(kept)[:n]


def root_points(n, seed=0):
    # the root face (y = 0), where the blade is held at a fixed temperature
    return face_points(n, 0.0, seed)


def add_times(points, t_end, seed=0):
    # give every point a random time between 0 and t_end -> columns x, y, z, t
    rng = np.random.default_rng(seed)
    t = t_end * rng.random((len(points), 1))
    return np.concatenate([points, t], axis=1)


def section_area():
    # area of the section with chord 1: the thickness formula integrated
    # from 0 to 1, times 2 for both sides
    return 2 * 5 * THICKNESS * (0.2969 * 2 / 3 - 0.126 / 2 - 0.3516 / 3 + 0.2843 / 4 - 0.1036 / 5)


def exact_volume():
    # the area at height f is the section area times chord squared
    chord_part = (1 - TIP_CHORD ** 3) / (3 * (1 - TIP_CHORD))
    return section_area() * SPAN * chord_part


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 5000
    pts, kept = inside_points(n)
    low, high = bounding_box()
    box_volume = np.prod(high - low)
    print("box from", low.round(3), "to", high.round(3))
    print("fraction of box points inside the blade:", round(kept, 4))
    print("volume from that fraction:", round(kept * box_volume, 4))
    print("volume from the formula:  ", round(exact_volume(), 4))
    print("points in the bottom half:", round((pts[:, 1] < SPAN / 2).mean(), 3))

    root = root_points(500)
    print("root points:", root.shape, "all at y = 0:", bool((root[:, 1] == 0).all()))

    fig = plt.figure(figsize=(11, 5))

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    # height goes on the vertical axis of the plot
    ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], s=1, c=pts[:, 1], cmap="viridis")
    ax.scatter(root[:, 0], root[:, 2], root[:, 1], s=1, color="red")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_zlabel("y (height)")
    ax.set_yticks([-0.1, 0.1])
    ax.set_box_aspect((high[0] - low[0], high[2] - low[2], high[1] - low[1]))
    ax.set_title(str(n) + " points inside the blade, root points in red")

    # look straight down at thin slices to see the taper and the twist
    ax = fig.add_subplot(1, 2, 2)
    u, v = section_outline()
    for f, colour in [(0.03, "tab:blue"), (0.5, "tab:green"), (0.97, "tab:orange")]:
        near = np.abs(pts[:, 1] / SPAN - f) < 0.03
        ax.scatter(pts[near, 0], pts[near, 2], s=3, color=colour)
        ring = to_blade(u, v, f)
        ax.plot(ring[:, 0], ring[:, 2], color=colour, label="height " + str(int(f * 100)) + "%")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title("slices seen from above")
    ax.legend(loc="upper left", fontsize=8)

    here = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(here, "..", "docs", "figures", "blade_points.png"), dpi=120, bbox_inches="tight")
    plt.close()
