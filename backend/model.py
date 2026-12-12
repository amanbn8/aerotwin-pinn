import torch.nn as nn


class HeatNet(nn.Module):
    # takes a point (x, t) and gives back theta (scaled temperature)
    # in_dim = 2 for the 1D rod, will be 4 for the blade (x, y, z, t)
    def __init__(self, in_dim=2, hidden=32, n_layers=3):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.Tanh()]
        for i in range(n_layers - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xt):
        return self.net(xt)
