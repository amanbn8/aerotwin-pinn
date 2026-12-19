import numpy as np

from blade_points import SPAN, exact_volume, is_inside, to_section, camber_line, half_thickness
from blade_surface import (side_area, side_points, skin_normal, skin_point, tip_points,
                           volume_from_surface)


def test_side_points_sit_on_the_skin():
    pts, normals = side_points(500)
    u, v, f = to_section(pts)
    assert (f >= 0).all() and (f <= 1).all()
    # distance from the camber line should be exactly the thickness there
    assert np.allclose(np.abs(v - camber_line(u)), half_thickness(u), atol=1e-9)


def test_normals_have_length_one():
    pts, normals = side_points(500)
    assert pts.shape == (500, 3) and normals.shape == (500, 3)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)


def test_normals_point_out_of_the_blade():
    pts, normals = side_points(2000)
    # stay clear of the root and tip faces, a step along the normal can
    # leave through those instead
    middle = (pts[:, 1] > 0.01) & (pts[:, 1] < SPAN - 0.01)
    pts, normals = pts[middle], normals[middle]
    assert not is_inside(pts + 0.001 * normals).any()
    # a small step the other way should be inside. Skip points right at the
    # thin back edge, where a step of 0.001 can go out the other side
    u, v, f = to_section(pts)
    thick_enough = half_thickness(u) > 0.005
    assert is_inside(pts - 0.001 * normals)[thick_enough].all()


def test_normal_is_at_right_angles_to_the_surface():
    a = np.array([0.3, 1.5, 2.9, 4.0, 5.5])
    f = np.array([0.1, 0.4, 0.5, 0.8, 0.95])
    normal, patch = skin_normal(a, f)
    along = skin_point(a + 1e-4, f) - skin_point(a - 1e-4, f)
    up = skin_point(a, f + 1e-4) - skin_point(a, f - 1e-4)
    assert np.allclose((normal * along).sum(axis=1), 0, atol=1e-8)
    assert np.allclose((normal * up).sum(axis=1), 0, atol=1e-8)


def test_tip_points_and_normals():
    pts, normals = tip_points(200)
    assert np.allclose(pts[:, 1], SPAN)
    assert (normals == np.array([0.0, 1.0, 0.0])).all()


def test_more_side_points_near_the_root():
    # the surface is bigger near the root, so more than half of the points
    # should be in the bottom half
    pts, normals = side_points(5000)
    bottom = (pts[:, 1] < SPAN / 2).mean()
    assert 0.53 < bottom < 0.60


def test_surface_points_give_back_the_volume():
    assert abs(volume_from_surface() - exact_volume()) / exact_volume() < 0.03


def test_side_area_is_about_perimeter_times_height():
    # rough check: the outline of the section is a bit over 2 chords long and
    # the average chord is 0.825, so the area should be near 2 * 0.825 * 2.2
    assert 3.6 < side_area() < 4.0
