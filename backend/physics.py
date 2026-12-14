import torch


def heat_residual(f, x, t):
    # r = d(theta)/dt - d2(theta)/dx2 for the 1D rod (scaled heat equation)
    # f is anything that takes (x, t) and gives theta, so the same function
    # works for the network and for the exact formula
    # r is 0 wherever f follows the heat equation
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    theta = f(x, t)

    ones = torch.ones_like(theta)
    theta_t = torch.autograd.grad(theta, t, ones, create_graph=True)[0]
    theta_x = torch.autograd.grad(theta, x, ones, create_graph=True)[0]
    # second derivative = derivative of the first derivative
    theta_xx = torch.autograd.grad(theta_x, x, ones, create_graph=True)[0]

    return theta_t - theta_xx


def as_function(net):
    # the network wants one tensor [x, t], this lets me call it as f(x, t)
    def f(x, t):
        return net(torch.cat([x, t], dim=1))
    return f
