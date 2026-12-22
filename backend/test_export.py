import json

import numpy as np
import torch

from blade_points import SPAN, camber_line, half_thickness, to_section
from check_blade_physics import bowl
from export_blade_temps import (N_OUTLINE, N_SPAN, SECONDS_PER_UNIT, mesh_vertices, outline,
                                save, temperatures)
from model import HeatNet
from physics_blade import as_function_3d
from train_blade import T_END


def test_vertex_count_matches_the_viewer():
    # the viewer shows 2642 vertices: 31 rings of 80 points and two caps of 81
    n_ring = 2 * N_OUTLINE
    assert len(outline()[0]) == n_ring
    assert len(mesh_vertices()) == (N_SPAN + 1) * n_ring + 2 * (n_ring + 1) == 2642


def test_outline_starts_at_the_back_edge_and_goes_round_once():
    u, v = outline()
    assert u[0] == 1.0 and u[N_OUTLINE] == 0.0
    # top side first, then the bottom side
    assert (v[1:N_OUTLINE] > camber_line(u[1:N_OUTLINE])).all()
    assert (v[N_OUTLINE + 1:] < camber_line(u[N_OUTLINE + 1:])).all()


def test_ring_points_sit_on_the_skin():
    n_ring = 2 * N_OUTLINE
    rings = mesh_vertices()[:(N_SPAN + 1) * n_ring]
    u, v, f = to_section(rings)
    off_the_skin = np.abs(np.abs(v - camber_line(u)) - half_thickness(np.clip(u, 0, 1)))
    # not exactly zero at the front edge, where the sqrt in the thickness
    # formula turns a rounding error of 1e-16 into 1e-9
    assert off_the_skin.max() < 1e-6
    # first ring is the root, last ring is the tip
    assert np.allclose(rings[:n_ring, 1], 0) and np.allclose(rings[-n_ring:, 1], SPAN)


def test_caps_are_flat_with_a_point_in_the_middle():
    n_ring = 2 * N_OUTLINE
    vertices = mesh_vertices()
    root_cap = vertices[(N_SPAN + 1) * n_ring:(N_SPAN + 1) * n_ring + n_ring + 1]
    tip_cap = vertices[-(n_ring + 1):]
    assert np.allclose(root_cap[:, 1], 0) and np.allclose(tip_cap[:, 1], SPAN)
    assert np.allclose(root_cap[-1], root_cap[:-1].mean(axis=0))
    assert np.allclose(root_cap[:-1], vertices[:n_ring])


def test_temperatures_of_a_known_function():
    # bowl is x^2 + y^2 + z^2 + 6t, so I know what should come out
    vertices = mesh_vertices()
    times, frames = temperatures(bowl, vertices, n_frames=3)
    assert frames.shape == (3, len(vertices))
    assert np.allclose(times, [0, T_END / 2, T_END])
    r2 = (vertices ** 2).sum(axis=1)
    assert np.allclose(frames[0], r2, atol=1e-5)
    assert np.allclose(frames[2], r2 + 6 * T_END, atol=1e-5)


def test_saved_file_has_what_the_viewer_reads(tmp_path):
    torch.manual_seed(0)
    f = as_function_3d(HeatNet(in_dim=4, hidden=48, n_layers=4), t_scale=T_END)
    times, frames = temperatures(f, mesh_vertices(), n_frames=4)
    path = tmp_path / "temps.json"
    save(times, frames, path)

    data = json.load(open(path))
    assert data["n_vertices"] == 2642
    assert len(data["theta"]) == 4 and len(data["theta"][0]) == 2642
    assert data["seconds"][0] == 0 and abs(data["seconds"][-1] - T_END * SECONDS_PER_UNIT) < 0.01
    assert data["t_start_kelvin"] == 300 and data["t_gas_kelvin"] == 1400
