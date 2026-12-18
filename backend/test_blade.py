import numpy as np

from blade_points import (SPAN, add_times, bounding_box, camber_line, exact_volume,
                          half_thickness, inside_points, is_inside, root_points,
                          to_blade, to_section)


def test_there_and_back_gives_the_same_point():
    rng = np.random.default_rng(0)
    u, v, f = rng.random(50), 0.1 * rng.random(50), rng.random(50)
    u2, v2, f2 = to_section(to_blade(u, v, f))
    assert np.allclose(u, u2) and np.allclose(v, v2) and np.allclose(f, f2)


def test_points_just_under_the_skin_are_inside_and_just_over_are_outside():
    u = np.linspace(0.05, 0.95, 20)
    for f in [0.0, 0.3, 0.7, 1.0]:
        top = camber_line(u) + half_thickness(u)
        bottom = camber_line(u) - half_thickness(u)
        assert is_inside(to_blade(u, top - 0.001, f)).all()
        assert is_inside(to_blade(u, bottom + 0.001, f)).all()
        assert not is_inside(to_blade(u, top + 0.001, f)).any()
        assert not is_inside(to_blade(u, bottom - 0.001, f)).any()


def test_points_past_the_root_and_the_tip_are_outside():
    middle = np.array([[0.0, -0.01, 0.05], [0.0, SPAN + 0.01, 0.05], [5.0, 1.0, 0.0]])
    assert not is_inside(middle).any()
    assert is_inside(to_blade(np.array([0.4]), np.array([0.09]), 0.5)).all()


def test_inside_points_are_all_inside_the_blade_and_the_box():
    pts, kept = inside_points(2000)
    assert pts.shape == (2000, 3)
    assert is_inside(pts).all()
    low, high = bounding_box()
    assert (pts >= low).all() and (pts <= high).all()


def test_fraction_kept_gives_the_right_volume():
    pts, kept = inside_points(20000)
    low, high = bounding_box()
    estimate = kept * np.prod(high - low)
    assert abs(estimate - exact_volume()) / exact_volume() < 0.03


def test_more_points_near_the_root_than_the_tip():
    # the root sections are bigger, so with even spreading about 60% of the
    # points should be in the bottom half (0.604 from the chord formula)
    pts, kept = inside_points(20000)
    bottom = (pts[:, 1] < SPAN / 2).mean()
    assert abs(bottom - 0.604) < 0.02


def test_root_points_sit_on_the_root_face():
    pts = root_points(300)
    assert pts.shape == (300, 3)
    assert (pts[:, 1] == 0).all()
    assert is_inside(pts).all()


def test_same_seed_gives_the_same_points():
    a, _ = inside_points(100, seed=3)
    b, _ = inside_points(100, seed=3)
    c, _ = inside_points(100, seed=4)
    assert (a == b).all()
    assert not (a == c).all()


def test_add_times_adds_one_column():
    pts, kept = inside_points(100)
    xyzt = add_times(pts, 0.5)
    assert xyzt.shape == (100, 4)
    assert (xyzt[:, :3] == pts).all()
    assert xyzt[:, 3].min() >= 0 and xyzt[:, 3].max() <= 0.5
