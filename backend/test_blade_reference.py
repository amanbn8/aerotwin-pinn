import math

import numpy as np

from blade_points import exact_volume, section_area
from blade_reference import blade_faces, blade_grid, neighbours, normal_near, solve
from blade_surface import side_area, tip_area


def column(n):
    # n cubes on top of each other, heat can only move up and down
    mask = np.ones((1, n, 1), dtype=bool)
    nb = neighbours(mask)
    top = np.zeros(n)
    top[-1] = 1
    bottom = np.zeros(n)
    bottom[0] = 1
    return nb, top, bottom


def test_neighbours_of_two_cubes():
    mask = np.ones((2, 1, 1), dtype=bool)
    nb = neighbours(mask)
    # cube 0 has cube 1 on its +x side and nothing anywhere else
    assert list(nb[0]) == [-1, 1, -1, -1, -1, -1]
    assert list(nb[1]) == [0, -1, -1, -1, -1, -1]


def test_starts_cold_and_nothing_happens_without_heating():
    nb, top, bottom = column(5)
    theta = solve(nb, 0 * top, 0 * bottom, 0.1, 1.0, [0.0, 1.0])
    assert (theta == 0).all()


def test_small_block_heats_like_one_lump():
    # with a very small Bi the block is the same temperature all through and
    # theta = 1 - exp(-rate * t), rate = area / volume / (1 / Bi + h / 2)
    h, bi = 0.1, 0.01
    mask = np.ones((4, 4, 4), dtype=bool)
    nb = neighbours(mask)
    gas = (nb < 0).sum(axis=1).astype(float)
    theta = solve(nb, gas, 0 * gas, h, 2.0, [2.0], bi=bi)[0]
    rate = (6 / 0.4) / (1 / bi + h / 2)
    assert abs(theta.mean() - (1 - math.exp(-rate * 2.0))) < 1e-3
    assert theta.max() - theta.min() < 2e-3


def test_column_ends_as_a_straight_line():
    # root held at 0.3 at the bottom, gas on the top. After a long time the
    # temperature is a straight line from the root value up to the top
    n, bi, root_value = 40, 4.4, 0.3
    h = 1.0 / n
    nb, top, bottom = column(n)
    theta = solve(nb, top, bottom, h, 4.0, [4.0], bi=bi, theta_root=root_value)[0]
    y = (np.arange(n) + 0.5) * h
    exact = root_value + (1 - root_value) * bi * y / (1 + bi)
    assert np.abs(theta - exact).max() < 1e-3


def robin_roots(bi, how_many):
    # solutions of z * tan(z) = bi, one in each interval (k pi, k pi + pi / 2)
    roots = []
    for k in range(how_many):
        low, high = k * math.pi + 1e-9, k * math.pi + math.pi / 2 - 1e-9
        for i in range(100):
            mid = (low + high) / 2
            if mid * math.tan(mid) < bi:
                low = mid
            else:
                high = mid
        roots.append(mid)
    return roots


def test_column_heating_matches_the_series_solution():
    # no root this time: closed at the bottom, gas on the top. This has a
    # known answer as a sum of cosines (the textbook slab with convection)
    n, bi = 50, 4.4
    h = 1.0 / n
    nb, top, bottom = column(n)
    times = [0.05, 0.2, 0.5]
    theta = solve(nb, top, 0 * bottom, h, 0.5, times, bi=bi)
    y = (np.arange(n) + 0.5) * h
    for t, got in zip(times, theta):
        exact = np.ones(n)
        for z in robin_roots(bi, 40):
            c = 4 * math.sin(z) / (2 * z + math.sin(2 * z))
            exact -= c * math.exp(-z * z * t) * np.cos(z * y)
        assert np.abs(got - exact).max() < 0.01


def test_blade_grid_has_the_right_volume_and_areas():
    n_y = 110
    centres, mask, layer, h = blade_grid(n_y)
    nb = neighbours(mask)
    gas, root = blade_faces(centres, nb, layer, n_y, h)
    assert abs(len(nb) * h ** 3 - exact_volume()) / exact_volume() < 0.01
    assert abs(root.sum() * h ** 2 - section_area()) / section_area() < 0.05
    real_area = side_area() + tip_area()
    assert abs(gas.sum() * h ** 2 - real_area) / real_area < 0.05
    # without the weights the staircase has a lot more area than the blade
    stairs = ((nb < 0).sum() - root.sum()) * h ** 2
    assert stairs > 1.15 * real_area


def test_normal_near_points_away_from_the_blade():
    # just above and just below the root section at the pivot
    normals = normal_near(np.array([[0.0, 0.0, 0.2], [0.0, 0.0, -0.2]]))
    assert normals[0, 2] > 0.9 and normals[1, 2] < -0.9
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
