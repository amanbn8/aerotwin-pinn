# AeroTwin

A physics-informed neural network (PINN) that predicts how heat spreads through a turbine blade, with a 3D digital-twin viewer on top.

Built as Project 1 of the Infotact Solutions Data Science & Machine Learning internship (Batch 24).

## The problem

A normal neural network learns only from data. For a turbine blade that is a problem twice over: real failure and temperature data is expensive to collect, and a network trained on a handful of sensor readings will happily predict temperatures that break the laws of physics.

A PINN fixes this by putting the governing equation inside the loss function. The network is penalised whenever its prediction violates the heat equation, so it can fill in the whole temperature field from very few measurements, and far faster than a traditional CFD run.

## How it works

1. **Mathematical model**: transient heat conduction in the blade, written in dimensionless form. See [docs/01-mathematical-model.md](docs/01-mathematical-model.md).
2. **SciML engine (PyTorch + DeepXDE)**: a network that maps a point and a time `(x, y, z, t)` to a temperature.
3. **Physics-based loss**: automatic differentiation gives the derivatives of the network output, which are plugged into the heat equation and its boundary conditions.
4. **Meshing (Python + NumPy)**: blade geometry turned into coordinate grids and collocation points.
5. **Digital twin dashboard (React + Three.js)**: the predicted temperatures drawn as a heatmap on the 3D blade.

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
- [x] Basic PyTorch network (fits the 1D rod solution, physics loss not added yet)
- [x] React app with a 3D view of the blade mesh (no temperatures on it yet)
- [x] Heat equation residual with autograd, checked against the exact solution
- [ ] Physics loss and collocation points

## Repository layout

```
docs/       Notes on the maths and design decisions
backend/    PINN model, physics loss, meshing (Python)
frontend/   Digital twin dashboard (React + Three.js)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

## Running

```bash
cd backend
python fit_rod.py     # trains the network on the 1D rod case and saves a plot
python check_residual.py   # measures how well the network follows the heat equation
pytest                # runs the tests
```

For the 3D viewer (needs Node.js):

```bash
cd frontend
npm install
npm run dev           # then open http://localhost:5173
```

## Results so far

Before adding any physics I checked that the network can actually represent the exact 1D rod solution, by training it directly on values from the formula. After 10000 steps the relative L2 error on a 100 x 100 grid is about 0.6% and the max error is about 0.02.

![rod fit](docs/figures/rod_fit.png)

This is only a normal data fit. The next step is to remove the exact values from the loss and make the network learn from the heat equation itself.

### Does the fitted network follow the heat equation?

Not really. With autograd I compute the residual r = d(theta)/dt - d2(theta)/dx2, which should be 0 everywhere. For the exact formula it is about 0.000002, so the code is right. For the fitted network the mean is 0.30 and the max is 4.35, even though its values are within 0.6%. So matching the values is not the same as obeying the physics, and that gap is what the physics loss is for.

![rod residual](docs/figures/rod_residual.png)

More on this in the [maths notes](docs/01-mathematical-model.md#checking-the-residual).

### 3D blade viewer

The frontend builds the blade shape in code instead of loading a model file. It takes a NACA aerofoil outline, stacks 31 copies of it along the height, and makes each one a bit smaller and more twisted than the one below. That gives a mesh of about 2600 points and 5000 triangles. You can rotate and zoom it and switch to wireframe to see the mesh.

![blade viewer](docs/figures/blade_viewer.jpg)

The blade is plain grey for now. In week 2 each mesh point will get a colour from the temperature the network predicts there.

## Author

Aman Bansal
