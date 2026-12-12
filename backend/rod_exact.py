import math

import torch


def rod_exact(x, t):
    # exact answer for the 1D rod test case (see docs/01-mathematical-model.md)
    # both ends kept at 0, starting profile sin(pi x)
    return torch.exp(-math.pi ** 2 * t) * torch.sin(math.pi * x)
