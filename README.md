# AeroTwin

A physics-informed neural network (PINN) that predicts how heat spreads through a turbine blade, with a 3D digital-twin viewer on top.

Built as Project 1 of the Infotact Solutions Data Science & Machine Learning internship (Batch 24).

## The problem

A normal neural network learns only from data. For a turbine blade that is a problem twice over: real failure and temperature data is expensive to collect, and a network trained on a handful of sensor readings will happily predict temperatures that break the laws of physics.

A PINN fixes this by putting the governing equation inside the loss function. The network is penalised whenever its prediction violates the heat equation, so it can fill in the whole temperature field from very few measurements, and far faster than a traditional CFD run.

## How it works

1. **Mathematical model** – transient heat conduction in the blade, written in dimensionless form. See [docs/01-mathematical-model.md](docs/01-mathematical-model.md).
2. **SciML engine (PyTorch + DeepXDE)** – a network that maps a point and a time `(x, y, z, t)` to a temperature.
3. **Physics-based loss** – automatic differentiation gives the derivatives of the network output, which are plugged into the heat equation and its boundary conditions.
4. **Meshing (Python + NumPy)** – blade geometry turned into coordinate grids and collocation points.
5. **Digital twin dashboard (React + Three.js)** – the predicted temperatures drawn as a heatmap on the 3D blade.

## Plan

| Week | Scientific ML | Simulation and UI |
|------|---------------|-------------------|
| 1 | Define the heat equation; basic PyTorch network `T(x, y, z, t)` | React app with a 3D canvas showing the blade mesh |
| 2 | DeepXDE integration and the physics loss with autograd | Collocation point generator |
| Mid review | Show the predictions obey the heat equation where no data was given | Temperature mapped to a smooth colour gradient on the mesh |
| 3 | Inverse problem: recover thermal conductivity from sensor data | Time slider to play back heat propagation |
| 4 | GPU optimisation for large meshes | Charts comparing PINN inference with CFD benchmarks |

## Status

- [x] Repository set up
- [x] Mathematical model written down
- [ ] Basic PyTorch network
- [ ] React 3D scaffold
- [ ] Physics loss and collocation points

## Repository layout

```
docs/       Notes on the maths and design decisions
backend/    PINN model, physics loss, meshing (Python)
frontend/   Digital twin dashboard (React + Three.js), added in Week 1
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

## Author

Aman Bansal
