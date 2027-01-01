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
- [x] React app with a 3D view of the blade mesh
- [x] Heat equation residual with autograd, checked against the exact solution
- [x] Physics loss (PDE + boundary + initial condition), PINN trained on the 1D rod with no exact values
- [x] Learning rate study for the spikes in the PINN loss curve
- [x] Loss weights study (how much the pde, boundary and initial parts should count)
- [x] Collocation point generator for the blade (inside points and root face)
- [x] Surface points with outward normals for the gas side
- [x] Heat equation and boundary conditions in 3D on the blade (checked, not trained yet)
- [x] PINN trained on the blade from the physics only, checked with a heat balance
- [x] Temperature heatmap on the blade in the 3D viewer, with a time slider
- [x] Blade PINN also trained with DeepXDE and compared with my own PyTorch version
- [x] Cold start built into the network output (exact at t = 0) and compared with learning it through the loss
- [x] Reference solution of the blade on a grid (finite volumes) and both PINNs compared with it
- [x] Blade PINN trained from three different random starts, each compared with the grid solution
- [x] Grid solution and the difference from the network shown on the blade in the 3D viewer
- [x] Sensor readings for the inverse problem made with the grid solver, and a check of which sensors react to the conductivity
- [x] Conductivity found back from the saved sensor readings with the grid solver, with a range for how sure it is
- [x] First try at letting the PINN find the conductivity (k trained together with the network, data loss on the sensor readings). It does not reach the right value yet
- [x] Second try with k held for the first 3000 steps: both starts now end on the same value (about 14.5 to 14.9), still above the right one
- [x] Third try with twice as many steps (60000): k comes down to 13.2 to 13.4, slower and slower, still 16% above the right value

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
python train_pinn.py  # trains on the physics only (no exact values) and saves plots
python compare_lr.py  # compares a constant learning rate with cutting it during training
python compare_weights.py  # compares different weights on the three loss parts (about 10 minutes)
python blade_points.py  # makes random points inside the blade and saves a plot
python blade_surface.py  # makes points on the blade surface with outward normals
python check_blade_physics.py  # checks the 3D heat equation and blade conditions on known cases
python train_blade.py  # trains the PINN on the blade and saves plots (a few minutes)
python train_blade_dde.py  # the same blade training done with DeepXDE (about 5 minutes)
python train_blade_cold.py  # blade training with the cold start built in, compared with train_blade.py (a few minutes)
python blade_reference.py  # solves the blade on a grid of small cubes and compares both PINNs with it (about 20 seconds)
python blade_seeds.py  # trains the blade PINN with three seeds and compares each with the grid solution (about 12 minutes)
python export_blade_temps.py  # saves the temperatures at the viewer's mesh points for the frontend
python export_blade_reference.py  # saves the grid solution and the difference at the same mesh points (about a minute)
python blade_sensors.py  # makes sensor readings for five conductivities and saves the noisy ones for the inverse problem (about 40 seconds)
python find_conductivity.py  # finds the conductivity back from the saved readings and how sure the answer is (about 2 minutes)
python train_blade_k.py  # trains the PINN with the conductivity as one more unknown, from two starting values (about 20 minutes)
python train_blade_k_hold.py  # the same with the conductivity held at first, compared with the run before (about 20 minutes)
python train_blade_k_longer.py  # carries on from those networks for another 30000 steps (about 30 minutes, needs the run above first)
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

This is only a normal data fit, there is no physics in it.

### Does the fitted network follow the heat equation?

Not really. With autograd I compute the residual r = d(theta)/dt - d2(theta)/dx2, which should be 0 everywhere. For the exact formula it is about 0.000002, so the code is right. For the fitted network the mean is 0.30 and the max is 4.35, even though its values are within 0.6%. So matching the values is not the same as obeying the physics, and that gap is what the physics loss is for.

![rod residual](docs/figures/rod_residual.png)

More on this in the [maths notes](docs/01-mathematical-model.md#checking-the-residual).

### Training on the physics only

`train_pinn.py` removes the exact values from the loss. The network only gets three things: the heat equation residual at 2000 random points inside the rod, the fact that both ends stay at 0, and the starting profile sin(pi x).

| | relative L2 error | max error | max residual |
|---|---|---|---|
| fitted to exact values | 0.6% | 0.02 | 4.35 |
| PINN, no exact values | 0.33% | 0.0045 | 0.07 |

So without seeing any exact temperature inside the rod it gets closer to the exact answer than the data fit did, and it follows the heat equation about 60 times better.

![pinn on the rod](docs/figures/rod_pinn.png)

The three loss parts are just added with equal weight here, the weights are looked at further down. Details in the [maths notes](docs/01-mathematical-model.md#training-on-the-physics-only-first-pinn).

### Spikes in the loss curve

The loss curve of the PINN has spikes all through training. `compare_lr.py` checks if a lower learning rate fixes that. Cutting the rate from 1e-3 to 1e-4 does remove the spikes, but cutting it half way makes the result worse (0.46% error instead of 0.33%) because the network learns too slowly after that. Cutting it only for the last tenth of training gives a smooth end and the lowest loss, with about the same error (0.36%).

![learning rate comparison](docs/figures/rod_pinn_lr.png)

### Weights on the loss parts

`compare_weights.py` trains with different weights on the pde, boundary and initial condition parts, 3 seeds each.

| weights (pde / bc / ic) | relative L2 error | max error | mean residual |
|---|---|---|---|
| 1 / 1 / 1 | 0.28% | 0.0043 | 0.0045 |
| 1 / 10 / 10 | 0.22% | 0.0025 | 0.0067 |
| 1 / 100 / 100 | 0.25% | 0.0024 | 0.022 |
| 10 / 1 / 1 | 2.07% | 0.023 | 0.0048 |

More weight on the pde part makes the error about 7 times worse, because the equation alone does not fix the ends and the start. More weight on the boundary and initial parts cuts the max error by about 40%, but going past 10 times only makes the network follow the equation less well. The gap between seeds is about as big as the gap between the first three rows, so they are close to each other.

![loss weights](docs/figures/rod_pinn_weights.png)

### Collocation points for the blade

`blade_points.py` makes the random points where the heat equation will be checked on the blade. It uses the same shape as the 3D viewer. To test if a point is inside, it undoes the twist and the taper at that height and then checks the point against the basic aerofoil section. Random points are thrown into a box round the blade and the ones inside are kept (about 24%).

As a check, the volume worked out from the share of points kept is 0.164, and the formula gives 0.1656.

![blade points](docs/figures/blade_points.png)

### Surface points and normals

The gas heats the blade through its surface, and that condition needs the direction pointing straight out of the surface at every point. `blade_surface.py` makes random points on the curved sides and the tip, each with its outward normal. The normal comes from the cross product of two small moves along the surface.

To check the normals I used the divergence theorem: adding up (position . normal) over the closed surface should give 3 times the volume. From the points it gives a volume of 0.1644 and the formula gives 0.1656.

![blade surface](docs/figures/blade_surface.png)

### The physics in 3D on the blade

`physics_blade.py` has the three things the blade network will be trained on: the heat equation in 3D inside the blade, the fixed temperature on the root face, and the gas heating the skin (which uses the normals). Before training I checked them with simple cases on the real blade points:

| function | heat equation | gas side | root |
|---|---|---|---|
| exact solution of the heat equation | 0.00000002 | 4.08 | 0.21 |
| blade as hot as the gas | 0 | 0 | 0.73 |
| blade still cold | 0 | 4.4 | 0.27 |
| untrained network | 0.0027 | 5.32 | 0.48 |

The numbers are the mean size of each residual, 0 means the condition holds. A blade as hot as the gas takes in no heat, and a cold blade misses the gas condition by exactly the Biot number 4.4, which is what the condition says should happen.

### Training on the blade

`train_blade.py` trains the network on the blade with no temperature data: the heat equation inside, the gas heating the skin and tip, the fixed root temperature and a cold start. The run covers the first 39 seconds or so of heating, which is where the blade goes from cold to nearly gas temperature.

![blade pinn](docs/figures/blade_pinn.png)

The thin back edge heats first and the part near the root stays cool. There is no exact answer to compare with, so as a check I compare the heat building up inside the blade with the heat coming in through its surface, on new points:

| time (fraction of the run) | mean theta | heat building up | heat coming in |
|---|---|---|---|
| 0.10 | 0.36 | 8.70 | 8.72 |
| 0.25 | 0.64 | 4.27 | 4.30 |
| 0.50 | 0.83 | 1.42 | 1.43 |
| 1.00 | 0.93 | 0.24 | 0.24 |

They agree to about 1%. It is weakest right at the start, where the conditions disagree with each other. Details in the [maths notes](docs/01-mathematical-model.md#training-on-the-blade).

### The blade with DeepXDE

`train_blade_dde.py` solves the same blade problem with the DeepXDE library. DeepXDE has no ready-made twisted blade, so I give it the shape as a point cloud: my points inside the blade, my points on the surface and the outward normals. The heat equation, the gas heating (a Robin condition), the root (a Dirichlet condition) and the cold start are then a few lines each, and DeepXDE builds the loss and does the training.

I kept everything else the same as in my own version (network size, weights, steps, learning rate cut) and compared the two on the same 3000 new points:

| time (fraction of the run) | mean theta, DeepXDE | mean theta, mine | mean difference | biggest difference |
|---|---|---|---|---|
| 0 | 0.021 | 0.021 | 0.030 | 0.239 |
| 0.10 | 0.354 | 0.359 | 0.015 | 0.083 |
| 0.25 | 0.636 | 0.640 | 0.007 | 0.090 |
| 0.50 | 0.832 | 0.833 | 0.003 | 0.057 |
| 1.00 | 0.928 | 0.927 | 0.003 | 0.063 |

![deepxde compare](docs/figures/blade_dde_compare.png)

Two versions written separately give nearly the same temperatures, within 0.003 to 0.015 on average after the start (about 3 to 17 K). The heat balance closes for the DeepXDE version too. Both are least sure at the start. Details in the [maths notes](docs/01-mathematical-model.md#the-blade-with-deepxde).

### A cold start that is exact

In `train_blade.py` the cold start is one of the loss parts, and the trained network gets it wrong (on the skin it is off by 0.11 on average at t = 0). `train_blade_cold.py` multiplies the network output by a ramp in time that is 0 at t = 0, so the start is exact and does not have to be learned.

| | start as a loss part | start built in |
|---|---|---|
| theta at t = 0 on the skin, mean size | 0.112 | 0 |
| heat equation residual at 2% of the run | 1.24 | 15.59 |
| heat equation residual at 10% of the run | 0.62 | 1.49 |
| heat equation residual at the end | 0.25 | 0.35 |
| hottest mesh point at 2 s | 1284 K | 1522 K |

![cold start](docs/figures/blade_cold_start.png)

The start is now exact, but the rest got worse, most of all in the first seconds, and a few points at the back edge of the tip go above the gas temperature (1400 K), which can not happen. The real temperature at the skin rises very fast at the first instant. The old network avoided that by starting a bit warm, the new one has to follow it and can not with the same size and training. So the error moved from t = 0 to the first second or two. The viewer keeps the old network for now. Details in the [maths notes](docs/01-mathematical-model.md#building-the-cold-start-into-the-network).

### Checking the PINN against a grid solution

There is no formula for the blade, so `blade_reference.py` solves the same problem the ordinary way: the blade is cut into about 165000 small cubes and the heat is stepped forward in time (finite volumes). The solver is tested on cases with a known answer first, and the answer hardly changes when the grid is made finer.

| time (fraction of the run) | grid solution, mean theta | PINN, mean theta | mean difference | 95% of the blade within |
|---|---|---|---|---|
| 0.02 | 0.094 | 0.102 | 0.035 | 0.106 |
| 0.10 | 0.358 | 0.359 | 0.016 | 0.049 |
| 0.25 | 0.637 | 0.641 | 0.007 | 0.024 |
| 0.50 | 0.834 | 0.835 | 0.003 | 0.009 |
| 1.00 | 0.929 | 0.930 | 0.002 | 0.007 |

![blade reference](docs/figures/blade_reference.png)

The PINN (the one from `train_blade.py`) never saw a temperature, only the heat equation and the conditions, and it ends up within about 0.002 to 0.016 of a completely different method after the first few seconds (2 to 18 K on a range of 1100 K). It is worst in the first second and in the corner next to the root. The version with the cold start built in is equally far off in the first second and about twice as far off after it, so the viewer stays with the first one. Details in the [maths notes](docs/01-mathematical-model.md#a-reference-solution-on-a-grid).

### Is it luck? Three random starts

All the blade results above came from one training run. `blade_seeds.py` trains the same network with seeds 0, 1 and 2 (only the starting weights change) and compares each run with the grid solution.

| time (fraction of the run) | seed 0 | seed 1 | seed 2 | spread between the runs |
|---|---|---|---|---|
| 0.02 | 0.035 | 0.052 | 0.049 | 0.041 |
| 0.10 | 0.016 | 0.029 | 0.025 | 0.024 |
| 0.25 | 0.007 | 0.012 | 0.012 | 0.011 |
| 0.50 | 0.003 | 0.005 | 0.004 | 0.005 |
| 1.00 | 0.002 | 0.003 | 0.003 | 0.005 |

(mean difference from the grid solution in theta)

![blade seeds](docs/figures/blade_seeds.png)

Seed 0, the one used everywhere above, turned out to be the best of the three, so the earlier numbers were a bit lucky. The other runs are about 1.4 to 1.8 times further off early in the run and nearly the same at the end. All three agree with the grid on the mean temperature and all three are worst in the first second. The run with the lowest training loss is also the closest to the grid, so the loss can be used to choose between runs. Details in the [maths notes](docs/01-mathematical-model.md#three-random-starts).

### 3D blade viewer

The frontend builds the blade shape in code instead of loading a model file. It takes a NACA aerofoil outline, stacks 31 copies of it along the height, and makes each one a bit smaller and more twisted than the one below. That gives a mesh of about 2600 points and 5000 triangles. You can rotate and zoom it and switch to wireframe to see the mesh.

![blade viewer](docs/figures/blade_viewer.jpg)

### Temperatures on the 3D blade

The viewer now colours the blade with the temperatures from the trained network. `export_blade_temps.py` works out the temperature at each of the 2642 mesh points at 21 times and saves them in `frontend/public/blade_temps.json`. The frontend loads that file and gives every mesh point a colour, dark purple for 300 K up to pale yellow for 1400 K. There is a slider for the time (0 to 39 s), a play button, and you can point at the blade to read the temperature there.

![blade heatmap](docs/figures/blade_heatmap.jpg)

The mesh points have to be in the same order in Python and in JavaScript or the colours would land in the wrong places. I compared the two lists and the biggest difference is 1e-7.

| time | coolest | mean of mesh points | hottest |
|---|---|---|---|
| 0 s | 215 K | 476 K | 973 K |
| 3.9 s | 561 K | 890 K | 1365 K |
| 9.8 s | 637 K | 1130 K | 1410 K |
| 39.1 s | 619 K | 1327 K | 1402 K |

The thin back edge and the tip heat first and the bottom stays cooler because the root is held at 600 K. The first row shows the weak spot again: at 0 s the whole blade should be at 300 K, but the network already has the back edge hot. From a few seconds on it looks right. Details in the [maths notes](docs/01-mathematical-model.md#temperatures-on-the-3d-viewer).

### Network, grid and difference on the 3D blade

The viewer can now switch between three things: the network's temperatures, the grid solution, and the network minus the grid. `export_blade_reference.py` takes the grid answer at the cube closest to each mesh point, asks the network at the same cubes, and saves both in `frontend/public/blade_reference.json`. The difference has its own colours, blue where the network is too cold, grey where they agree and red where it is too hot, with full colour at 110 K.

![blade difference](docs/figures/blade_difference.jpg)

| time | mean size of the difference | most too cold | most too hot |
|---|---|---|---|
| 0 s | 168 K | -100 K | +650 K |
| 2.0 s | 44 K | -322 K | +172 K |
| 3.9 s | 25 K | -192 K | +144 K |
| 9.8 s | 15 K | -40 K | +201 K |
| 39.1 s | 9 K | -50 K | +255 K |

(at the 2642 mesh points, which are all at the skin, where the network is worst)

The picture shows where the network goes wrong, which the tables could not. In the first two seconds it is the tip and the back edge. After about 10 s the blade is grey everywhere except one thin band where the blade meets the root, where the network stays 60 to 100 K too hot for the whole run. With the 220 layer grid the difference also had slanted stripes at the back edge. They got much weaker with 330 layers while the patches stayed, so the stripes were the grid's and the patches are the network's. Details in the [maths notes](docs/01-mathematical-model.md#the-grid-answer-in-the-3d-viewer).

### Sensor readings for finding the conductivity

Week 3 turns the problem round: given a few temperature readings, find the conductivity $k$ of the blade. There are no real sensors, so `blade_sensors.py` makes the readings with the grid solver: six sensors in the middle of the blade's thickness, read every 2 seconds, with 5 K of noise. Before trying to find $k$ I checked that the readings can tell one $k$ from another, by solving the blade for five values.

![blade sensors](docs/figures/blade_sensors.png)

| sensor | reading moves by, k 25% lower | k 50% higher |
|---|---|---|
| 1 to 4, in the thick part | 15 to 19 K | 16 to 24 K |
| 5 and 6, front edge and thin back part | 2 to 3 K | 4 K |

(mean over the 20 readings of a sensor, against 5 K of noise)

The sensors in the thick part react three to four times more than the noise. The ones in the thin parts hardly react: thin metal is nearly one temperature through its thickness, so how well it conducts does not matter there. The sensor close to the root is the only one that still depends on $k$ at the end of the run, because a blade that conducts better loses more heat into the root. The noisy readings for $k = 11.4$ W/m K are saved in `backend/sensor_readings.csv` for the next step, getting $k$ back from them. Details in the [maths notes](docs/01-mathematical-model.md#sensor-readings-for-the-inverse-problem).

### Finding the conductivity from the readings

`find_conductivity.py` takes the saved readings and treats $k$ as unknown. It tries values of $k$ from 5.7 to 22.8 W/m K with the grid solver and keeps the one whose sensor readings are closest to the saved ones. To see how sure the answer is, the fit is repeated 200 times with new noise.

![finding k](docs/figures/blade_find_k.png)

| sensors used | k found (W/m K) | middle 95% of the 200 answers |
|---|---|---|
| all six | 11.50 | 11.32 to 11.71 |
| thick part only (1 to 4) | 11.50 | 11.31 to 11.71 |
| thin edges only (5 and 6) | 11.39 | 10.41 to 12.54 |

The readings were made with $k = 11.4$, so the answer is 0.9% off and the true value is inside the range. The difference left between the solver and the readings is 4.8 K, which is just the noise. The two thin sensors add nothing, as the check before said. Two things can cost more than the noise: a sensor near the root that is half a millimetre from where I think it is (that sensor alone then says 10.8 or 12.2), and a grid that is too coarse (110 layers gives 11.75). In both cases the leftover difference goes up, which is how I would notice. Details in the [maths notes](docs/01-mathematical-model.md#getting-the-conductivity-back-from-the-readings).

### Letting the PINN find the conductivity

`train_blade_k.py` makes $k$ one more number the training can change and adds a fifth loss part, the data loss: how far the network is from the saved sensor readings. I started $k$ at 5.7 and at 22.8 W/m K to see if both runs end in the same place.

![k during the training](docs/figures/blade_pinn_k.png)

| start | k after 30000 steps | misfit at the sensors |
|---|---|---|
| 5.7 | 14.78 | 8.5 K |
| 22.8 | 17.75 | 13.5 K |

The right value is 11.4 and the grid solver found 11.50, so the PINN does not get there yet. In the first few thousand steps $k$ runs away, because the network does not obey the heat equation yet, and then it comes back too slowly. Both runs head towards each other and the one that fits the readings better is the closer one. One thing I had to fix on the way: with the gas side written as $(Bi/c)(\theta - 1)$ a very big $k$ makes that condition vanish and the training just pushed $k$ up. Details and what I will try next are in the [maths notes](docs/01-mathematical-model.md#letting-the-pinn-find-the-conductivity).

### Holding the conductivity at first

In `train_blade_k_hold.py` $k$ is held for the first 3000 steps, so the network can learn the heat equation first, and then it gets its own learning rate that is not cut at the end.

![k with the hold](docs/figures/blade_pinn_k_hold.png)

| start | k after 30000 steps, first try | with k held at first |
|---|---|---|
| 5.7 | 14.78 | 14.47 |
| 22.8 | 17.75 | 14.87 |

Now both runs end on nearly the same value, so the start no longer decides the answer. It is still too high (the right value is 11.4). The right panel shows why: $k$ comes down in a straight line as the network fits the readings better, and that line, followed down to the misfit the grid solver reached, gives about 11.3 to 11.4. So the PINN is heading for the right value and is only short of accuracy. That last number is a trend drawn past my data, not a result. Details in the [maths notes](docs/01-mathematical-model.md#holding-k-at-first).

### Training for twice as long

`train_blade_k_longer.py` takes the two networks from the run above and trains them for another 30000 steps, to see if $k$ keeps coming down along that line.

![k with 60000 steps](docs/figures/blade_pinn_k_longer.png)

| start | k after 30000 steps | k after 60000 steps | misfit at the sensors |
|---|---|---|---|
| 5.7 | 14.47 | 13.24 | 8.1 K to 5.8 K |
| 22.8 | 14.87 | 13.39 | 8.9 K to 6.2 K |

It comes down, but slower and slower, and not along the line: for the misfit the runs reached, the line gives 12.5 to 12.9 and the runs are on 13.3 to 13.5. So the trend from the section above was too hopeful. The misfit is now close to the 5 K of noise in the readings, where it cannot fall much further, while $k$ is still 16% too high. More steps alone are not worth it (45 minutes in all against 2 minutes for the grid solver). Details in the [maths notes](docs/01-mathematical-model.md#training-for-twice-as-long).

## Author

Aman Bansal
