import json

import numpy as np

from blade_reference import network_at, reference
from check_blade_physics import bowl
from export_blade_reference import nearest_cube, on_mesh, parts, save
from export_blade_temps import N_OUTLINE, N_SPAN, SECONDS_PER_UNIT, mesh_vertices
from physics_blade import THETA_ROOT
from train_blade import T_END


def too_hot(x, y, z, t):
    return bowl(x, y, z, t) + 0.1


def test_nearest_cube_on_three_made_up_cubes():
    centres = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    points = np.array([[0.9, 0.1, 0.0], [0.0, 1.5, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0]])
    index, distance = nearest_cube(points, centres)
    assert list(index) == [1, 2, 0, 1]
    assert np.allclose(distance, [np.sqrt(0.02), 0.5, 0.1, 0])


def test_no_difference_when_the_network_is_the_reference():
    # the "grid answer" here is the bowl function at made-up cube middles,
    # and the "network" is the same function, so nothing should be left
    rng = np.random.default_rng(0)
    centres = rng.uniform(0, 1, (500, 3))
    points = rng.uniform(0, 1, (40, 3))
    times = [0, T_END / 2, T_END]
    theta_ref = np.array([network_at(bowl, centres, t) for t in times])
    index, distance = nearest_cube(points, centres)

    grid, difference = on_mesh(bowl, centres, theta_ref, times, index)
    assert grid.shape == difference.shape == (3, 40)
    r2 = (centres[index] ** 2).sum(axis=1)
    assert np.allclose(grid[2], r2 + 6 * T_END, atol=1e-5)
    assert np.abs(difference).max() < 1e-5


def test_difference_is_above_zero_where_the_network_is_too_hot():
    rng = np.random.default_rng(1)
    centres = rng.uniform(0, 1, (200, 3))
    times = [0, T_END]
    theta_ref = np.array([network_at(bowl, centres, t) for t in times])
    index, distance = nearest_cube(centres[:30] + 0.001, centres)
    grid, difference = on_mesh(too_hot, centres, theta_ref, times, index)
    assert np.allclose(difference, 0.1, atol=1e-5)


def test_every_mesh_point_has_a_cube_close_by():
    # a coarser grid than the real one so the test is quick
    times = [0, T_END]
    centres, theta_ref, sizes = reference(110, times)
    index, distance = nearest_cube(mesh_vertices(), centres)
    h = sizes["h"]
    assert distance.mean() < h
    # the back edge is thinner than a cube, so there the closest one is
    # a few cubes away
    assert distance.max() < 4 * h

    grid, difference = on_mesh(bowl, centres, theta_ref, times, index)
    # the blade starts cold and ends between the root and the gas temperature
    assert np.allclose(grid[0], 0)
    assert grid[1].min() > THETA_ROOT and grid[1].max() < 1.01


def test_parts_cover_every_ring_point_once():
    n_ring_points = (N_SPAN + 1) * 2 * N_OUTLINE
    count = np.zeros(n_ring_points, dtype=int)
    for name, where in parts().items():
        assert len(where) == n_ring_points
        count += where
    assert (count == 1).all()
    assert parts()["root ring"].sum() == parts()["tip ring"].sum() == 2 * N_OUTLINE


def test_saved_file_has_what_the_viewer_reads(tmp_path):
    times = [0, T_END / 2, T_END]
    grid = np.full((3, 2642), 0.12345)
    difference = np.full((3, 2642), -0.0256)
    path = tmp_path / "reference.json"
    save(times, grid, difference, {"cubes": 165477, "h": 0.01}, path)

    data = json.load(open(path))
    assert data["n_vertices"] == 2642 and data["cubes"] == 165477 and data["cube_size"] == 0.01
    assert len(data["theta"]) == len(data["difference"]) == 3
    assert data["theta"][0][0] == 0.123 and data["difference"][2][-1] == -0.026
    assert data["seconds"][0] == 0 and abs(data["seconds"][-1] - T_END * SECONDS_PER_UNIT) < 0.01
