# Third step of the inverse problem: let the PINN find the conductivity.
#
# Until now k was fixed and the network only learned theta. Here k is one
# more number the training can change, next to the weights of the network,
# and the loss gets a fifth part:
#   5. data - theta of the network at the six sensors must match the saved
#             readings (sensor_readings.csv)
# Without the data part any k would do, the four physics parts can be made
# small for every k. The readings are what picks one.
#
# The scaled equations in the notes were written for k = 11.4. For
# k = c * 11.4 they become
#   theta_t = c * (theta_xx + theta_yy + theta_zz)
#   -c * d(theta)/dn = BI * (theta - 1)
# which is the same thing blade_sensors.py does by stretching the time.
# The training changes log(c) and not c, so that c can never go below zero.
#
# The gas side is written with c on the left on purpose. My first try had
# BI / c on the right, and then a very big c makes that whole condition
# nearly vanish, so the training kept pushing k up to make its life easy.
#
#   python train_blade_k.py          trains from every start in K_STARTS, then compares
#   python train_blade_k.py 5.7      only trains from k = 5.7 (to run them side by side)

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from blade_sensors import K_TRUE, make_grid, sensor_points
from export_blade_reference import nearest_cube
from export_blade_temps import SECONDS_PER_UNIT, T_GAS, T_START
from find_conductivity import load_readings
from model import HeatNet
from physics_blade import BI, heat_residual_3d, normal_slope, root_residual, to_columns
from train_blade import WEIGHTS, make_function, training_points

K_STARTS = [5.7, 22.8]   # W/m K, where the search for k begins
DATA_WEIGHT = 100.0      # how much the data part counts
STEPS = 30000            # three times as many as train_blade.py
HERE = os.path.dirname(os.path.abspath(__file__))


def sensor_data(path=None):
    # the saved readings as training data: columns x, y, z, t and the theta
    # that was measured there. One row for each reading, sensor after sensor.
    if path is None:
        path = os.path.join(HERE, "sensor_readings.csv")
    seconds, table = load_readings(path)
    # the readings were taken at the middle of the cube nearest to each
    # sensor (220 layers), so that is where the network is told they are
    centres = make_grid(220)[0]
    points = centres[nearest_cube(sensor_points(), centres)[0]]
    rows = []
    for j, point in enumerate(points):
        for t, kelvin in zip(seconds, table[:, j]):
            rows.append([*point, t / SECONDS_PER_UNIT, (kelvin - T_START) / (T_GAS - T_START)])
    columns = to_columns(np.array(rows))
    return columns[:4], columns[4]


def k_loss(f, data, c):
    # the four physics parts for a blade with k = c * K_TRUE, and the data part
    pde = (heat_residual_3d(f, *data["inside"], c=c) ** 2).mean()
    dn, theta = normal_slope(f, *data["gas"], data["normals"])
    gas = ((c * dn + BI * (theta - 1)) ** 2).mean()
    root = (root_residual(f, *data["root"]) ** 2).mean()
    start = (f(*data["start"]) ** 2).mean()
    at_sensors, measured = data["sensors"]
    fit = ((f(*at_sensors) - measured) ** 2).mean()
    return pde, gas, root, start, fit


def train_k(k_start, steps=STEPS, lr=1e-3, seed=0, print_every=1000, data=None, data_weight=DATA_WEIGHT,
            hold=0, k_lr=None, net=None):
    # like train() in train_blade.py with k as one more thing to learn.
    # Gives the network, the k it ended on, and for every step the five
    # loss parts and k.
    # hold: for this many steps at the beginning k is not changed
    # k_lr: learning rate of k. None = the same as the network and cut with
    #       it for the last tenth. A number = k keeps that rate to the end.
    # net: a network that was trained before, to carry on from it
    torch.manual_seed(seed)
    if net is None:
        net = HeatNet(in_dim=4, hidden=48, n_layers=4)
    f = make_function(net)
    log_c = torch.tensor(float(np.log(k_start / K_TRUE)), requires_grad=True)
    opt = torch.optim.Adam([{"params": net.parameters()},
                            {"params": [log_c], "lr": lr if k_lr is None else k_lr}], lr=lr)
    if data is None:
        data = training_points()
        data["sensors"] = sensor_data()

    history = []
    for step in range(steps):
        if step == int(0.9 * steps):
            opt.param_groups[0]["lr"] = lr / 10
            if k_lr is None:
                opt.param_groups[1]["lr"] = lr / 10
        opt.zero_grad()
        c = torch.exp(log_c)
        parts = k_loss(f, data, c)
        loss = sum(w * p for w, p in zip(WEIGHTS, parts[:4])) + data_weight * parts[4]
        loss.backward()
        if step < hold:
            # no gradient, so the optimiser leaves k alone
            log_c.grad = None
        opt.step()
        history.append([p.item() for p in parts] + [K_TRUE * c.item()])
        if print_every and step % print_every == 0:
            print("step", step, "pde %.2e | gas %.2e | root %.2e | start %.2e | data %.2e | k %.2f"
                  % tuple(history[-1]))
    return net, K_TRUE * torch.exp(log_c).item(), np.array(history)


def sensor_misfit(net, data):
    # how far the trained network is from the readings: for every sensor the
    # root of the mean squared difference, in kelvin
    at_sensors, measured = data["sensors"]
    gap = (make_function(net)(*at_sensors) - measured).detach().cpu().numpy()[:, 0] * (T_GAS - T_START)
    n_sensors = len(sensor_points())
    return np.sqrt((gap.reshape(n_sensors, -1) ** 2).mean(axis=1))


def run_path(k_start):
    # not committed, like the trained networks (see .gitignore)
    return os.path.join(HERE, "blade_k_from_%s.pt" % k_start)


def plot_k(histories, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    for k_start, history in histories.items():
        left.plot(history[:, 5], label="start at k = %s" % k_start)
        right.semilogy(history[:, 4], linewidth=0.8, label="start at k = %s" % k_start)
    left.axhline(K_TRUE, color="k", linestyle="--", linewidth=1, label="k the readings were made with")
    left.set_xlabel("step")
    left.set_ylabel("k (W/m K)")
    left.set_title("the conductivity during the training")
    left.legend(fontsize=8)
    right.set_xlabel("step")
    right.set_ylabel("data part of the loss")
    right.set_title("how far the network is from the readings")
    right.legend(fontsize=8)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        k_start = float(sys.argv[1])
        net, k, history = train_k(k_start)
        torch.save({"net": net.state_dict(), "history": history}, run_path(k_start))
        print("from k = %s the training ended on k = %.2f" % (k_start, k))
        sys.exit()

    data = training_points()
    data["sensors"] = sensor_data()
    histories = {}
    print("start | k found | misfit at sensors 1 to 6 (K) | all six (K)")
    for k_start in K_STARTS:
        if not os.path.exists(run_path(k_start)):
            net, k, history = train_k(k_start, data=data)
            torch.save({"net": net.state_dict(), "history": history}, run_path(k_start))
        saved = torch.load(run_path(k_start), weights_only=False)
        net = HeatNet(in_dim=4, hidden=48, n_layers=4)
        net.load_state_dict(saved["net"])
        histories[k_start] = saved["history"]
        misfit = sensor_misfit(net, data)
        print("  %s | %.2f | %s | %.1f" % (k_start, saved["history"][-1, 5],
                                          " ".join("%.1f" % m for m in misfit), np.sqrt((misfit ** 2).mean())))
        print("    k after 2000, 5000, 10000, 20000 steps: "
              + ", ".join("%.2f" % saved["history"][i, 5] for i in [1999, 4999, 9999, 19999]))
    print("the readings were made with k = %.1f, the grid solver found 11.50" % K_TRUE)
    plot_k(histories, os.path.join(HERE, "..", "docs", "figures", "blade_pinn_k.png"))
