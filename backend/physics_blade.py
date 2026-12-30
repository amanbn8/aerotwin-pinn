# The same idea as physics.py but for the blade, where theta depends on
# x, y, z and t. These are the things the network will be trained on:
#   1. inside the blade:      theta_t - (theta_xx + theta_yy + theta_zz) = 0
#   2. on the root face:      theta = THETA_ROOT
#   3. on the skin and tip:   -d(theta)/dn = BI * (theta - 1)
# Each function gives a residual that is 0 where the condition holds.
# Everything is in scaled units (see docs/01-mathematical-model.md).

import torch

BI = 4.4                 # Biot number h L / k
THETA_ROOT = 300 / 1100  # (T_root - T_0) / (T_gas - T_0) = (600 - 300) / (1400 - 300)


def slope(out, v):
    # d(out)/d(v) with autograd. If out does not depend on v at all (for
    # example the second derivative of a straight line) autograd gives None
    # or an error where I want 0, so that is handled here.
    if not out.requires_grad:
        return torch.zeros_like(v)
    g = torch.autograd.grad(out, v, torch.ones_like(out), create_graph=True, allow_unused=True)[0]
    if g is None:
        return torch.zeros_like(v)
    return g


def with_grad(*columns):
    return [c.clone().requires_grad_(True) for c in columns]


def heat_residual_3d(f, x, y, z, t, c=1.0):
    # r = d(theta)/dt - c * (d2/dx2 + d2/dy2 + d2/dz2) theta
    # f is anything that takes (x, y, z, t) and gives theta
    # c = 1 is the conductivity of the notes, c = 2 a blade that conducts
    # twice as well (used when the conductivity is looked for, train_blade_k.py)
    x, y, z, t = with_grad(x, y, z, t)
    theta = f(x, y, z, t)
    curve = 0
    for v in [x, y, z]:
        curve = curve + slope(slope(theta, v), v)
    return slope(theta, t) - c * curve


def normal_slope(f, x, y, z, t, normals):
    # d(theta)/dn: how fast theta changes when moving straight out of the
    # surface = gradient of theta . outward normal
    x, y, z, t = with_grad(x, y, z, t)
    theta = f(x, y, z, t)
    out = 0
    for i, v in enumerate([x, y, z]):
        out = out + slope(theta, v) * normals[:, i:i + 1]
    return out, theta


def gas_residual(f, x, y, z, t, normals):
    # gas side condition -d(theta)/dn = BI * (theta - 1), moved to one side
    dn, theta = normal_slope(f, x, y, z, t, normals)
    return dn + BI * (theta - 1)


def root_residual(f, x, y, z, t):
    return f(x, y, z, t) - THETA_ROOT


def as_function_3d(net, t_scale=1.0):
    # the network wants one tensor [x, y, z, t]
    # t_scale: the network is given t / t_scale, so that a short time range
    # still reaches it as a number between 0 and 1. The physics functions
    # keep using the real t, autograd takes care of the extra factor.
    def f(x, y, z, t):
        return net(torch.cat([x, y, z, t / t_scale], dim=1))
    return f


def cold_start_function(net, t_scale=1.0, rise=0.1):
    # Like as_function_3d, but the answer of the network is multiplied by a
    # ramp in time that is exactly 0 at t = 0. So theta = 0 at the start
    # whatever the network gives, and the start does not have to be learned.
    #   theta = (1 - exp(-s / rise)) * net(x, y, z, s),   s = t / t_scale
    # rise says how fast the ramp gets close to 1: at s = 3 x rise it is 0.95
    def f(x, y, z, t):
        s = t / t_scale
        return (1 - torch.exp(-s / rise)) * net(torch.cat([x, y, z, s], dim=1))
    return f


def to_columns(array):
    # numpy array from the point generators -> one (n, 1) torch column for
    # each column of the array
    tensor = torch.tensor(array, dtype=torch.float32)
    return [tensor[:, i:i + 1] for i in range(tensor.shape[1])]
