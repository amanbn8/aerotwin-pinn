# Checks the 3D residual and the blade conditions on the real blade points
# before any training, using functions where I know what should come out:
#   1. two exact solutions of the heat equation (residual should be 0)
#   2. a blade that is as hot as the gas everywhere (theta = 1)
#   3. a blade that is still cold everywhere (theta = 0)
#   4. a network that has not been trained

import numpy as np
import torch

from blade_points import add_times, inside_points, root_points
from blade_surface import side_points, tip_points
from model import HeatNet
from physics_blade import (as_function_3d, gas_residual, heat_residual_3d, root_residual,
                           to_columns)

T_END = 1.0


def waves(x, y, z, t):
    # exact solution: a cosine wave in each direction that fades with time
    # each direction gives a curvature of -theta, so theta_t has to be -3 theta
    return torch.exp(-3 * t) * torch.cos(x) * torch.cos(y) * torch.cos(z)


def bowl(x, y, z, t):
    # exact solution: curvature 2 + 2 + 2 = 6 and it rises at 6 per unit time
    return x ** 2 + y ** 2 + z ** 2 + 6 * t


def hot(x, y, z, t):
    return torch.ones_like(x)


def cold(x, y, z, t):
    return torch.zeros_like(x)


def blade_data(n_inside=2000, n_skin=1000, n_tip=200, n_root=200, t_end=T_END):
    inside, kept = inside_points(n_inside)
    skin, skin_normals = side_points(n_skin)
    tip, tip_normals = tip_points(n_tip)
    # the skin and the tip both face the gas
    gas = add_times(np.concatenate([skin, tip]), t_end, seed=1)
    normals = to_columns(np.concatenate([skin_normals, tip_normals]))
    return {
        "inside": to_columns(add_times(inside, t_end, seed=0)),
        "gas": to_columns(gas),
        "normals": torch.cat(normals, dim=1),
        "root": to_columns(add_times(root_points(n_root), t_end, seed=2)),
    }


def sizes(f, data):
    # mean size of each residual for the function f
    pde = heat_residual_3d(f, *data["inside"]).abs().mean().item()
    gas = gas_residual(f, *data["gas"], data["normals"]).abs().mean().item()
    root = root_residual(f, *data["root"]).abs().mean().item()
    return pde, gas, root


if __name__ == "__main__":
    data = blade_data()
    print("points: inside", len(data["inside"][0]), "| gas side", len(data["gas"][0]),
          "| root", len(data["root"][0]))

    torch.manual_seed(0)
    net = HeatNet(in_dim=4)
    cases = [("waves (exact)", waves), ("bowl (exact)", bowl), ("hot as the gas", hot),
             ("still cold", cold), ("untrained network", as_function_3d(net))]

    print("mean size of each residual:")
    for name, f in cases:
        pde, gas, root = sizes(f, data)
        print("  %-20s heat equation %.1e | gas side %.4f | root %.4f" % (name, pde, gas, root))
