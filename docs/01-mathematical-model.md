# Maths notes

My notes on the equation the network has to follow.

## What I'm modelling

Temperature inside the blade, $T(x, y, z, t)$, in kelvin.

Heat moves through the metal by conduction. I'm not simulating the hot gas flow itself (that would need Navier-Stokes), the gas only comes in through the boundary conditions.

## Heat equation

$$
\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + q
$$

- $\rho$ = density (kg/m3)
- $c_p$ = specific heat (J/kg K)
- $k$ = thermal conductivity (W/m K)
- $q$ = heat generated inside the material (W/m3)

To keep it simple for now I'm assuming the material properties are constant and $q = 0$. Then it becomes

$$
\frac{\partial T}{\partial t} = \alpha \nabla^2 T, \qquad \alpha = \frac{k}{\rho c_p}
$$

$\alpha$ is the thermal diffusivity (m2/s). Bigger $\alpha$ means heat spreads faster.

## Doing it in steps

Going straight to a 3D blade would be too hard to debug, so:

1. 1D rod. This has an exact solution so I can check the network against it.
2. 2D plate
3. 3D blade from a mesh

## Boundary and initial conditions

- Root of the blade: fixed temperature, $T = T_{root}$
- Surfaces facing the hot gas: convection, $-k \dfrac{\partial T}{\partial n} = h (T - T_{gas})$. Here $n$ is the outward normal and $h$ is the heat transfer coefficient.
- At $t = 0$: the whole blade is at $T_0$

## Scaling

x is in centimetres, t is in hundreds of seconds and T goes above 1000 K. A network trains badly when the inputs are on such different scales, so I scale everything to be roughly between 0 and 1:

$$
\hat{x} = \frac{x}{L}, \qquad \hat{t} = \frac{\alpha t}{L^2}, \qquad \theta = \frac{T - T_0}{T_{gas} - T_0}
$$

$\theta = 0$ means still at the starting temperature and $\theta = 1$ means as hot as the gas.

After scaling the constants drop out of the equation:

$$
\frac{\partial \theta}{\partial \hat{t}} = \hat{\nabla}^2 \theta
$$

The conditions become

- root: $\theta = \theta_{root}$
- gas side: $-\dfrac{\partial \theta}{\partial \hat{n}} = Bi\,(\theta - 1)$, where $Bi = hL/k$ is the Biot number
- start: $\theta = 0$

## Values I'm using for now

Rough values for Inconel 718 (a nickel alloy used in turbines). Some are placeholders and I will fix them later.

| | value |
|---|---|
| $k$ | 11.4 W/m K |
| $\rho$ | 8190 kg/m3 |
| $c_p$ | 435 J/kg K |
| $\alpha$ | 3.2e-6 m2/s |
| $L$ | 0.05 m |
| $h$ | 1000 W/m2 K (placeholder) |
| $Bi$ | 4.4 |
| $T_0$, $T_{root}$, $T_{gas}$ | 300, 600, 1400 K (placeholders) |

$L^2/\alpha$ is about 780 s, so $\hat{t} = 1$ is around 13 minutes of real time.

## Loss function

The network takes the scaled $(x, y, z, t)$ and gives $\theta$. With autograd I can get the derivatives of the output with respect to the inputs, so I can compute

$$
r = \frac{\partial \theta}{\partial \hat{t}} - \left( \frac{\partial^2 \theta}{\partial \hat{x}^2} + \frac{\partial^2 \theta}{\partial \hat{y}^2} + \frac{\partial^2 \theta}{\partial \hat{z}^2} \right)
$$

at any point. If the network followed the physics exactly, $r$ would be 0 everywhere.

The loss has four parts, each one a mean squared error with its own weight:

- PDE: $r$ at random points inside the domain (collocation points)
- BC: error on the boundaries
- IC: error at $\hat{t} = 0$
- data: error against sensor readings, if there are any

Only the data part needs measurements. That is the whole point of a PINN, it can work with very little data because the physics does most of the work.

## Test case

1D rod with both ends kept at $\theta = 0$, starting from $\theta = \sin(\pi \hat{x})$. The exact solution is

$$
\theta(\hat{x}, \hat{t}) = e^{-\pi^2 \hat{t}} \sin(\pi \hat{x})
$$

I use this to check the network, see `backend/rod_exact.py`.

## Checking the residual

`backend/physics.py` computes $r$ for the rod with autograd. I ran it on a 100 x 100 grid for three things (`backend/check_residual.py`):

| | mean abs(r) | max abs(r) |
|---|---|---|
| exact formula | 0.0000002 | 0.000002 |
| untrained network | 0.02 | 0.04 |
| network fitted to the exact values | 0.30 | 4.35 |

What I learned from this:

- The exact formula gives basically 0, so the residual code is right.
- The fitted network matches the values to 0.6% but its residual is not small at all. The two terms in $r$ are each about $\pi^2 \approx 10$ in size, so a max of 4 is a big miss. Being close in value does not mean the derivatives are close. It is worst in the corners at $t = 0$, near the two ends of the rod.
- The untrained network has a smaller residual than the fitted one. That looked wrong at first, but an untrained network is nearly flat, and a flat function does satisfy the heat equation. It is just the wrong solution. So the PDE part of the loss is not enough on its own, the boundary and initial condition parts are what pick out the right answer.
- The last bias of the network never gets a gradient from $r$, because a constant disappears when you differentiate. Another reason the other loss parts are needed.

![rod residual](figures/rod_residual.png)

## Training on the physics only (first PINN)

`backend/train_pinn.py` trains the same network on the rod without using the exact answer at all. The loss is three mean squared terms added together:

$$L = L_{pde} + L_{bc} + L_{ic}$$

- $L_{pde}$: the residual $r$ at 2000 random points inside the rod. These are the collocation points.
- $L_{bc}$: $\theta$ at 200 random times on the two ends, which should be 0.
- $L_{ic}$: $\theta - \sin(\pi x)$ at 200 points along the rod at $t = 0$.

After 10000 Adam steps, compared with the exact formula on a 100 x 100 grid:

| | relative L2 error | max error | mean abs(r) | max abs(r) |
|---|---|---|---|---|
| network fitted to exact values | 0.6% | 0.02 | 0.30 | 4.35 |
| PINN (no exact values) | 0.33% | 0.0045 | 0.005 | 0.07 |

The residual for the PINN is measured on 5000 new random points, not the ones it trained on.

What I learned from this:

- The PINN never saw a single exact temperature inside the rod and still ends up closer to the exact answer than the network that was trained on 2000 of them. The equation plus the ends plus the start is enough to pin down the whole solution.
- Its residual is about 60 times smaller than the fitted network's, so it is not only close in value, it also follows the equation.
- All three parts are needed. If I leave out the bc and ic parts the network can just go flat (see the untrained network above).
- The loss curve has spikes all the way through. The pde part jumps up for a few steps and comes back down. I think the learning rate is a bit high for the later part of training, something to try next is lowering it after a few thousand steps.
- The three parts are just added with equal weight. That worked here but the pde part stays at least 10 times bigger than the other two, so weights might matter for the blade.

![pinn on the rod](figures/rod_pinn.png)

![pinn loss](figures/rod_pinn_loss.png)

## The spikes in the loss curve

I guessed the spikes come from the learning rate being too high late in training. `backend/compare_lr.py` tests that by training three times from the same start. "Spikes" is the biggest loss in the last 1000 steps divided by the median, so 1 means smooth.

| learning rate | final loss | spikes | relative L2 error | max error |
|---|---|---|---|---|
| 1e-3 all the way | 0.000056 | 108 | 0.33% | 0.0045 |
| cut to 1e-4 at step 5000 | 0.000065 | 1.4 | 0.46% | 0.0056 |
| cut to 1e-4 at step 9000 | 0.000046 | 1.0 | 0.36% | 0.0047 |

What I learned from this:

- The guess was right about the spikes. As soon as the learning rate is cut they stop.
- It did not make the answer better though. Cutting half way gives a smooth curve but a worse result, because with steps 10 times smaller the network also learns 10 times slower and runs out of steps.
- Cutting only for the last tenth gives the lowest loss and a smooth end, with about the same error as before. So the high rate is doing useful work for most of the run, and the spikes look bad but the loss comes back down every time.
- With the constant rate the result depends on where training happens to stop. If it stops on a spike the loss is about 100 times higher than one step earlier. Cutting the rate near the end removes that luck, so that is what I will do for the blade.
- A lower loss does not always mean a lower error. The run cut at 9000 has the lowest loss but not the lowest error. The loss is only measured at the training points, the error is against the exact answer everywhere.

![learning rate comparison](figures/rod_pinn_lr.png)

## Weights on the three loss parts

With equal weights the pde part ends up about 15 times bigger than the bc part, so I wanted to know if the parts should be weighted:

$$L = w_{pde} L_{pde} + w_{bc} L_{bc} + w_{ic} L_{ic}$$

`backend/compare_weights.py` trains with four settings. Each one is run with 3 different seeds and averaged, because one run on its own moves around too much to compare. All runs cut the learning rate at step 9000. The loss parts in the table are without the weight, so they can be compared.

| weights (pde / bc / ic) | relative L2 error | max error | mean abs(r) | pde part | bc part | ic part |
|---|---|---|---|---|---|---|
| 1 / 1 / 1 | 0.28% | 0.0043 | 0.0045 | 0.000040 | 0.0000026 | 0.0000013 |
| 1 / 10 / 10 | 0.22% | 0.0025 | 0.0067 | 0.000087 | 0.0000015 | 0.0000004 |
| 1 / 100 / 100 | 0.25% | 0.0024 | 0.022 | 0.00092 | 0.0000013 | 0.0000005 |
| 10 / 1 / 1 | 2.07% | 0.023 | 0.0048 | 0.000045 | 0.000094 | 0.00012 |

Relative L2 error for each seed:

| weights | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 1 / 1 / 1 | 0.36% | 0.29% | 0.19% |
| 1 / 10 / 10 | 0.16% | 0.37% | 0.13% |
| 1 / 100 / 100 | 0.16% | 0.31% | 0.28% |
| 10 / 1 / 1 | 2.80% | 2.15% | 1.26% |

What I learned from this:

- Putting more weight on the pde part is clearly the wrong way. The error is about 7 times worse on every seed. The residual stays just as small, so the network still follows the heat equation, but it follows it with the wrong ends and the wrong start. This is the same thing as the flat network earlier: the equation has many solutions and the bc and ic parts are what choose the right one.
- More weight on bc and ic (10 times) makes the average error a bit lower, but the seeds overlap (0.13% to 0.37% against 0.19% to 0.36%), so I can not say it is really better. The max error drops by about 40% on average, which is a bigger change, though I only have the average for that and not each seed.
- Going to 100 times does not help more. The bc and ic parts hardly go lower than with 10, but compared with equal weights the pde part gets about 20 times bigger and the residual about 5 times bigger. So the network is paying for it by following the equation less well.
- It is a trade. The weights do not make the network better at everything, they move the effort from one part to another.
- Only the ratio between the weights matters much. 10 / 1 / 1 is the same ratio as 1 / 0.1 / 0.1, just with the whole loss 10 times bigger, and Adam mostly ignores the overall size.
- The seed changes the error by about as much as the weights do (between 1 / 1 / 1 and 1 / 100 / 100). So from now on I compare settings over a few seeds and not from a single run.
- For the blade I will start with 1 / 10 / 10 and check again, because the blade has more boundary surface and the right ratio may be different.

![loss weights](figures/rod_pinn_weights.png)

## Collocation points for the blade

On the rod the collocation points were just random numbers between 0 and 1. For the blade I need random points inside a twisted, tapered aerofoil. `backend/blade_points.py` does this.

The shape is the same one the 3D viewer draws, with the same numbers: a NACA section, 2.2 root chords high, the tip chord 0.65 of the root chord and turned by 28 degrees. Lengths are in root chords, so the root chord is the $L$ from the scaling section.

**Is a point inside?** For a point $(x, y, z)$:

1. The height gives the fraction $f = y / 2.2$. Outside 0 to 1 means below the root or above the tip.
2. At that height I know the chord and the twist angle, so I undo them: turn the point back by the twist angle and divide by the chord. Now it is in the coordinates of the basic section, $u$ along the chord and $v$ across it.
3. The point is inside if $u$ is between 0 and 1 and $v$ is between the bottom and top surface at that $u$ (camber line minus and plus the thickness).

**Getting random points.** I put a box round the blade, throw uniform random points into the box and keep the ones that are inside. It wastes about three quarters of the points but it is simple, and the points that are kept are spread evenly through the volume without me having to think about the taper.

Checks:

| | from the points | expected |
|---|---|---|
| volume of the blade | 0.164 | 0.1656 (formula) |
| share of points in the bottom half | 60.7% | 60.4% (formula) |
| share of box points kept | 23.8% | |

The volume from the points is the box volume times the share of points kept. The formula is the section area (the thickness formula integrated along the chord) times the height times the average of chord squared. They agree to about 1%, which tells me the inside test is right and not just roughly the right shape.

What I learned from this:

- Checking if a point is inside a twisted shape is easy if I go backwards: undo the twist and the taper first, then it is just a 2D check on one fixed section.
- More points land near the root (60% in the bottom half) because the sections there are bigger. That is what I want. If I had picked the height evenly and then a point in the section, the tip would get as many points as the root in a much smaller volume.
- The thickness formula has a square root, so $u$ has to be clipped to 0..1 before using it. Without that, points in front of the blade give NaN and a warning.
- The root face has its own points (red in the picture), because that is where the temperature is fixed.
- Not done yet: points on the curved surface facing the gas. Those need the outward normal direction as well, because the condition there is about the heat flow through the surface.

![blade points](figures/blade_points.png)

## Surface points and normals

The gas side condition is $-\dfrac{\partial \theta}{\partial \hat{n}} = Bi\,(\theta - 1)$. The left side is the slope of the temperature in the direction pointing straight out of the surface. So for the blade I need points on the skin and, at each one, the outward normal. `backend/blade_surface.py` makes them.

A point on the skin is given by two numbers: an angle $a$ that goes once round the section (front edge, along the top to the back edge, then back along the bottom) and the height fraction $f$.

**The normal.** I move the point a tiny step in $a$ and a tiny step in $f$. Those two moves lie in the surface, and the normal is at right angles to both, which is what the cross product gives. Then I divide by its length so the normal has length 1.

**Spreading the points evenly.** The length of that cross product before dividing is how much surface a small step in $a$ and $f$ covers at that place. It is bigger near the root than near the tip. If I picked $a$ and $f$ evenly the tip would get too many points for its size, so a point is kept with a chance that goes with its patch size (same idea as the box for the inside points).

The flat tip face also faces the gas. Its points are made like the root points and the normal is straight up.

Checks:

| | from the points | expected |
|---|---|---|
| length of the normals | 1.0 | 1 |
| volume of the blade from the surface points | 0.1644 | 0.1656 (formula) |
| share of side points in the bottom half | 56% | more than half |
| area of the curved sides | 3.82 | about 3.81 (outline length 2.10 x average chord 0.825 x height 2.2) |

The volume check uses the divergence theorem: adding up (position $\cdot$ outward normal) over the whole closed surface gives 3 times the volume. It only works out if the normals point outwards, have the right direction and the points are spread evenly, so it tests all of that in one number. It agrees with the formula to under 1%. If the normals pointed inwards the answer would be negative.

What I learned from this:

- The order of the two moves in the cross product decides if the normal points in or out. I checked which way round is right by stepping a little along the normal and testing that the point is then outside the blade.
- The side normals are not flat. They tilt slightly upwards (0.017 on average) because the blade gets narrower towards the tip, so the sides lean in.
- The NACA formula does not quite close at the back edge, there is a step of 0.003 chords between the top and bottom side. The tiny steps for the normal must not jump across it, so I keep the points a little away from it.
- Using the angle $a$ in place of the chord position keeps the round front edge smooth. With the chord position the thickness has a square root that goes vertical at the front.
- Next is the heat equation residual in 3D and the gas side condition using these normals.

![blade surface](figures/blade_surface.png)

## The physics in 3D on the blade

`backend/physics_blade.py` has the same residual idea as the rod, but for the blade. There are three residuals and each one is 0 where its condition holds:

- inside the blade: $r_{pde} = \theta_t - (\theta_{xx} + \theta_{yy} + \theta_{zz})$
- on the root face: $r_{root} = \theta - \theta_{root}$, with $\theta_{root} = (600 - 300)/(1400 - 300) = 0.27$
- on the skin and the tip: $r_{gas} = \dfrac{\partial \theta}{\partial n} + Bi\,(\theta - 1)$, with $Bi = 4.4$

$\partial\theta/\partial n$ is the gradient of $\theta$ from autograd times the outward normal from the surface points.

Before training anything I checked them on the real blade points (2000 inside, 1200 on the gas side, 200 on the root) with functions where I know what should come out. `backend/check_blade_physics.py` prints the mean size of each residual:

| function | heat equation | gas side | root |
|---|---|---|---|
| $e^{-3t}\cos x \cos y \cos z$ (exact solution) | 0.00000002 | 4.08 | 0.21 |
| $x^2 + y^2 + z^2 + 6t$ (exact solution) | 0 | 19.1 | 2.81 |
| $\theta = 1$, as hot as the gas | 0 | 0 | 0.73 |
| $\theta = 0$, still cold | 0 | 4.4 | 0.27 |
| untrained network | 0.0027 | 5.32 | 0.48 |

What I learned from this:

- The two exact solutions give a heat equation residual of 0, so the 3D residual code is right. They are nowhere near 0 on the other two columns, because they solve the equation but not this blade.
- A blade that is as hot as the gas has no heat flowing in, so the gas side residual is exactly 0. A cold blade misses by exactly the Biot number 4.4, because the condition says heat must be coming in and the flat function has none. Both come out as expected, so the gas side code and the normals work together.
- No simple function gets all three columns to 0. Flat functions satisfy the heat equation easily (same as on the rod), so again the boundary conditions are what will pick the answer.
- Autograd gives an error and not 0 when a function has no curvature at all, like a straight ramp or a constant. I had to handle that case to be able to test with simple functions.
- Unlike on the rod, every weight of the network gets a gradient now, the last bias too. The gas and root conditions use $\theta$ itself and not only its derivatives.
- One thing to watch when training: at $t = 0$ the whole blade should be at $\theta = 0$ but the root is held at 0.27. Those two disagree on the root face at the first instant, so the network can not fit both there.

## Training on the blade

`backend/train_blade.py` trains a network with inputs $(x, y, z, t)$ on the blade. Like on the rod there is no temperature data, only four loss parts: the heat equation at 3000 points inside, the gas condition at 1700 points on the skin and tip, the root temperature at 300 points and $\theta = 0$ at 1000 points at $t = 0$. 10000 Adam steps, learning rate cut for the last tenth.

Two things had to change from my first try.

**The time window.** I started with $\hat{t}$ from 0 to 1. The blade was at $\theta = 0.94$ already at $\hat{t} = 0.1$ and then nothing changed, so nearly all the training points were looking at a blade that had finished heating. The blade is thin, so it heats fast: volume / surface area / Bi $= 0.166 / 3.97 / 4.4 \approx 0.01$. I changed the window to 0 to 0.05 (about 39 seconds for a 5 cm chord) and give the network $t / 0.05$ so it still sees a number between 0 and 1. The physics code still uses the real $t$.

**The weights.** With 1 / 10 / 10 / 10 the network followed the equation well but went a few percent above $\theta = 1$ (1.02 to 1.04), hotter than the gas, which can not happen, and the start was poor (up to 0.68 at $t = 0$). With 0.1 / 10 / 10 / 10 the maximum is 1.001. That is a ratio of 100, which was too much on the rod. The difference is that the time window is short here, so $\theta_t$ is about 80 at the start where on the rod it was at most about 10, and the pde part is a much bigger number for the same quality.

Results, all measured on new points that were not used in training:

| time (fraction of the run) | mean $\theta$ | min | max | mean abs($r_{pde}$) | heat building up | heat coming in |
|---|---|---|---|---|---|---|
| 0 | 0.02 | -0.13 | 0.54 | 2.13 | 13.95 | 14.13 |
| 0.10 | 0.36 | 0.18 | 0.94 | 0.62 | 8.70 | 8.72 |
| 0.25 | 0.64 | 0.28 | 0.98 | 0.35 | 4.27 | 4.30 |
| 0.50 | 0.83 | 0.26 | 1.00 | 0.22 | 1.42 | 1.43 |
| 1.00 | 0.93 | 0.26 | 1.00 | 0.25 | 0.24 | 0.24 |

The last two columns are a check that does not come from the loss. Adding up the heat equation over the whole blade says: volume times the average of $\theta_t$ inside (heat building up) must equal the surface area times the average of $\partial\theta/\partial n$ over all the faces (heat coming in). The two agree to about 1% at every time.

What I learned from this:

- There is no exact answer for the blade, so I can not give an error like on the rod. What I can say is that the residuals are small on new points and the heat balance closes.
- The picture makes sense. The thin back edge heats first, the thick middle is last, and the part near the root stays near 0.26 because the root is held at 0.27.
- The time window matters as much as the network. With the wrong window most of the points are wasted.
- The right weights depend on how big the numbers in each part are, not on a fixed rule. The 1 / 10 / 10 from the rod did not carry over.
- It is not perfect at $t = 0$. The mean is 0.02 but some points are at -0.13 or 0.54. At the first instant the skin is asked to be cold and to take in heat at full rate at the same time, and the root is held at 0.27, so the conditions disagree there and the network smooths it over. The pde residual is also biggest at the start (2.1, against a $\theta_t$ of about 80).
- This is one seed. On the rod the seed changed the result as much as the weights did, so I still need to run a few.

![blade pinn](figures/blade_pinn.png)

![blade pinn loss](figures/blade_pinn_loss.png)

## Temperatures on the 3D viewer

The network gives $\theta$ at any point and time, so to draw it I only need to ask it at the points the viewer draws. The viewer's mesh has 2642 vertices: 31 rings of 80 points up the blade, plus a cap on the root and one on the tip with 81 points each.

`export_blade_temps.py` builds the same vertex list in Python, asks the network for $\theta$ at every vertex at 21 times from 0 to $\hat{t} = 0.05$, and saves the numbers in a json file (327 kB, 3 decimals each). The frontend loads the file once. For a time between two saved ones it takes a straight line between them. Each vertex gets a colour from its $\theta$ and three.js blends the colours across the triangles.

To show real numbers I undo the scaling: $T = T_0 + (T_{gas} - T_0)\,\theta = 300 + 1100\,\theta$ in kelvin, and $t = \hat{t} L^2 / \alpha$, so the run is 39 seconds.

**The order of the vertices.** The json file is just a list of numbers, one for each vertex, so the Python list and the JavaScript list must be in the same order. I printed both and compared them: 2642 points each, biggest difference 1.2e-7, which is only float32 rounding. The frontend also checks that the file has the same number of vertices as the mesh and does not use it if not.

**The colours.** I used the same inferno colours as in the matplotlib plots, without the black end because the background is dark. It goes from dark to light, so hotter is always brighter. A rainbow scale looks nice but makes it hard to tell which of two colours is hotter. I also turned off tone mapping in three.js (the `flat` setting on the canvas), because it changes bright colours and then the blade would not match the colour bar.

What the mesh points show:

| time | coolest | mean | hottest |
|---|---|---|---|
| 0 s | 215 K | 476 K | 973 K |
| 3.9 s | 561 K | 890 K | 1365 K |
| 9.8 s | 637 K | 1130 K | 1410 K |
| 19.5 s | 597 K | 1264 K | 1409 K |
| 39.1 s | 619 K | 1327 K | 1402 K |

What I learned from this:

- Seeing it on the blade is a better check than the tables. The pattern is what I expected: thin back edge and tip first, thick middle last, bottom held down by the root.
- It also shows the problems more clearly. At 0 s every point should be at 300 K and the picture is clearly wrong there, with the back edge already near 970 K and the coolest point at 215 K, which is colder than the start. The mesh points are all on the surface, and that is where the start is worst, so it looks worse here than the mean over the inside did (0.02).
- The hottest point goes up to 1410 K, 10 K above the gas. That is under 1% of the range, but it should not happen.
- The bottom ring of the mesh is at about 680 K on average over the run, not 600 K. That ring is the corner where the root face meets the gas side, so both conditions apply there and the network ends up in between.
- The temperatures are worked out once and saved, so the viewer does not need the backend running. The downside is that it only knows this mesh and these 21 times.

Next I want to fix the start. One way is to build the cold start into the network output so it is exact, instead of asking for it through the loss.

![blade heatmap](figures/blade_heatmap.jpg)

## The blade with DeepXDE

Up to here I wrote the training myself in PyTorch, so that I understand every step. The project plan uses DeepXDE, a library made for PINNs, so `train_blade_dde.py` solves the same blade problem with it.

How my problem goes into DeepXDE:

| What | In my own version | In DeepXDE |
|---|---|---|
| The shape | `is_inside` and my point generators | `dde.geometry.PointCloud` with my inside points, surface points and normals |
| Time | a random $t$ for each point | `TimeDomain(0, 0.05)` joined to the shape with `GeometryXTime` |
| Heat equation | `heat_residual_3d` | a `pde` function using `dde.grad.jacobian` and `dde.grad.hessian` |
| Gas side | `gas_residual` | `RobinBC`, written as $\partial\theta/\partial n = Bi\,(1 - \theta)$ |
| Root | `root_residual` | `DirichletBC` with $\theta_{root} = 0.27$ |
| Cold start | $\theta^2$ at $t = 0$ | `IC` with value 0 |
| Network | `HeatNet`, 4 layers of 48, tanh | `dde.nn.FNN`, same size |
| $t / 0.05$ | `as_function_3d(net, t_scale)` | `net.apply_feature_transform` |
| Weights 0.1 / 10 / 10 / 10 | multiplied in my loop | `loss_weights` in `model.compile` |
| Learning rate cut at 90% | changed in my loop | `decay=("step", 9000, 0.1)` |

DeepXDE has boxes, spheres and other simple shapes built in, but not a twisted blade. The point cloud geometry was the way in: it takes the points and the normals as they are, and it finds the normal for a surface point by looking the point up. To tell the root from the gas side I check the height of the point ($y = 0$ is the root).

I kept the sizes the same: 3000 points inside, 1500 on the skin, 200 on the tip, 300 on the root, 1000 for the start, 10000 steps.

Results for the DeepXDE version, on new points:

| time (fraction of the run) | mean $\theta$ | min | max | mean abs($r_{pde}$) | heat building up | heat coming in |
|---|---|---|---|---|---|---|
| 0 | 0.02 | -0.15 | 0.48 | 0.44 | 13.67 | 13.69 |
| 0.10 | 0.35 | 0.18 | 0.87 | 0.55 | 8.69 | 8.71 |
| 0.25 | 0.64 | 0.26 | 0.99 | 0.37 | 4.30 | 4.32 |
| 0.50 | 0.83 | 0.25 | 0.995 | 0.24 | 1.43 | 1.45 |
| 1.00 | 0.93 | 0.27 | 1.005 | 0.24 | 0.26 | 0.26 |

And the two versions against each other on the same 3000 new points:

| time (fraction of the run) | mean $\theta$, DeepXDE | mean $\theta$, mine | mean abs difference | biggest difference |
|---|---|---|---|---|
| 0 | 0.021 | 0.021 | 0.030 | 0.239 |
| 0.10 | 0.354 | 0.359 | 0.015 | 0.083 |
| 0.25 | 0.636 | 0.640 | 0.007 | 0.090 |
| 0.50 | 0.832 | 0.833 | 0.003 | 0.057 |
| 1.00 | 0.928 | 0.927 | 0.003 | 0.063 |

What I learned from this:

- The two versions agree. After the start the mean difference is 0.003 to 0.015, which is about 3 to 17 K. So the result does not come from a mistake in my own training loop or in how I wrote the residuals, because DeepXDE works those out its own way. I also tested this directly: the DeepXDE `pde` function and my `heat_residual_3d` give the same numbers on two known functions.
- It is not a fully separate check. Both versions use my points and my normals, so if the blade shape or the normals were wrong, both would be wrong in the same way. The volume and divergence theorem checks from before are what cover that.
- The biggest differences are 0.06 to 0.09 at single points, so the two do not agree everywhere. I have not looked at where on the blade those points are yet.
- The start is the weak part in both. At $t = 0$ DeepXDE has points from -0.15 to 0.48 and the two versions differ by up to 0.24.
- At $t = 0$ the DeepXDE version follows the heat equation better (0.44 against 2.13). DeepXDE applies the heat equation at the surface points and the start points as well as the inside points (6000 points in all, where I used 3000), and I think that is the reason, but I have not tested it.
- The setup is shorter in DeepXDE and there is less to get wrong, for example the sign of the normal derivative. But writing it myself first is why I could tell what each DeepXDE piece was doing and check it.
- DeepXDE moved the network onto the GPU of my Mac by itself. That broke an older script which turned a tensor straight into a NumPy array, so I had to add `.cpu()` there.

![deepxde compare](figures/blade_dde_compare.png)

![deepxde loss](figures/blade_dde_loss.png)

## Building the cold start into the network

The weak spot so far is the start. At $t = 0$ the whole blade should be at $\theta = 0$, but the trained network is off by 0.11 on average on the skin and by up to 0.59. The start was one of the four loss parts, so the network only tries to get it right and trades it against the other three.

`train_blade_cold.py` takes the start out of the loss and builds it in. The output of the network is multiplied by a ramp in time:

$$\theta(x, y, z, t) = \left(1 - e^{-s / rise}\right) N(x, y, z, s), \qquad s = t / 0.05$$

The ramp is exactly 0 at $s = 0$, so $\theta = 0$ at the start whatever the network $N$ gives. The loss is left with three parts (heat equation, gas, root). Autograd goes through the ramp like through anything else, so the physics code did not change. `rise` says how fast the ramp gets to 1.

**Picking rise.** I tried four values, everything else the same as before (same points, weights, 10000 steps):

| rise | pde at 10% | pde at 100% | gas at 10% | root at 100% | biggest $\theta$ |
|---|---|---|---|---|---|
| 0.02 | 3.00 | 0.39 | 0.291 | 0.502 | 1.035 |
| 0.1 | 2.89 | 0.34 | 0.263 | 0.450 | 1.031 |
| 0.3 | 1.43 | 0.51 | 0.173 | 0.088 | 1.024 |
| 1.0 | 1.49 | 0.35 | 0.170 | 0.052 | 1.013 |

The numbers are the mean size of each residual on new points. I expected a fast ramp to be best because it gets out of the way quickly. It was the other way round. With a fast ramp the time derivative at the start is huge (the ramp alone gives $1 / (rise \times 0.05)$, which is 1000 for rise 0.02), the pde part is a very big number early in training, and the root never recovers. I kept rise = 1.

**Against the old version**, on the same new points (old / new):

| time (fraction of the run) | pde | gas | root |
|---|---|---|---|
| 0.02 | 1.24 / 15.59 | 0.204 / 0.661 | 0.145 / 0.231 |
| 0.10 | 0.62 / 1.49 | 0.069 / 0.170 | 0.046 / 0.085 |
| 0.25 | 0.35 / 0.80 | 0.042 / 0.070 | 0.044 / 0.054 |
| 0.50 | 0.22 / 0.41 | 0.030 / 0.052 | 0.030 / 0.044 |
| 1.00 | 0.25 / 0.35 | 0.039 / 0.068 | 0.033 / 0.052 |

| | old (start as a loss part) | new (start built in) |
|---|---|---|
| $\theta$ at $t = 0$ on the skin, mean size | 0.112 | 0 |
| $\theta$ at $t = 0$ on the skin, biggest | 0.587 | 0 |
| $\theta$ at $t = 0$ inside, mean size | 0.057 | 0 |

So the start is now exact, and everything else got worse. Very early (2% of the run) the heat equation is followed about 12 times worse, later about 1.5 to 2 times worse. The heat balance still closes (8.87 / 8.88 at 10%, 0.25 / 0.25 at the end) and the mean temperatures are close to the old ones (0.34, 0.63, 0.83, 0.93).

On the mesh points of the 3D viewer:

| time | old: coolest / mean / hottest | new: coolest / mean / hottest |
|---|---|---|
| 0 s | 215 / 476 / 973 K | 300 / 300 / 300 K |
| 2.0 s | 421 / 727 / 1284 K | 395 / 701 / 1522 K |
| 3.9 s | 561 / 890 / 1364 K | 472 / 874 / 1444 K |
| 9.8 s | 636 / 1130 / 1410 K | 594 / 1125 / 1431 K |
| 39.1 s | 619 / 1327 / 1402 K | 565 / 1325 / 1436 K |

The new one is right at 0 s, but at 2 s it has about 20 mesh points at the back edge of the tip above the gas temperature, the worst at 1522 K. Nothing can be hotter than the gas that heats it, so that is clearly wrong. The old one never went more than 10 K over.

What I learned from this:

- The bad start of the old network was not only weak training. At the first instant the cold skin meets the hot gas, and the real temperature there jumps up very fast in a very thin layer. The old network avoided that by starting with the skin already a bit warm. With the start fixed at exactly 0 the network has to draw that fast rise itself, and with the same size and the same number of steps it can not do it well. The error did not go away, it moved from $t = 0$ to the first second or two.
- A hard condition is not free. It takes one part out of the loss, but it changes what the network has to learn, and here it made the training harder. The gas part also comes down slower at the beginning of training.
- The thin back edge of the tip is the hardest place. It is the thinnest part so it heats fastest, and that is where the overshoot is.
- Which version is "better" depends on the question. For the temperature at exactly 0 s the new one, for everything after the first second the old one. So the 3D viewer keeps using the old network for now, and I say in the viewer that the first second is the least accurate part.
- Other things I tried quickly and did not keep in the code: a straight line ramp ($s$ times the network) was like rise = 1 but worse at the end (pde 0.70), and putting more of the training points at early times fixed nothing and lost the root. For the old version, adding 1000 skin points to the start part brought the start error on the skin from 0.112 to 0.070, with the residuals a bit worse.
- Still one seed for everything here.

What would probably help, but I have not tried: a bigger network or more steps for the new version, and a normal numerical solution of the same problem to compare with, so that I know which of the two is closer to the truth in the first seconds.

![cold start](figures/blade_cold_start.png)

## A reference solution on a grid

Until now I had no correct answer for the blade. I could only say that the residuals are small and the heat balance closes, and yesterday I had two networks that disagree in the first seconds with no way to say which one is right. So `blade_reference.py` solves the same problem the ordinary way, without a network.

The blade is cut into small cubes of side $h$. A cube is kept if its middle is inside the blade (the same `is_inside` test as for the collocation points). For every cube:

$$\frac{d\theta}{dt} = \sum_{neighbours} \frac{\theta_{nb} - \theta}{h^2} \;+\; \sum_{gas\ faces} \frac{w\,(1 - \theta)}{(1/Bi + h/2)\,h} \;+\; \frac{2\,(\theta_{root} - \theta)}{h^2}\ \text{(root face)}$$

The first part is heat moving between cubes that touch. The second is the gas heating every cube face on the outside, where the $h/2$ is the half cube between the face and the middle of the cube. The third is the root, only for the bottom faces of the bottom layer. Time goes forward in small steps of $h^2/8$ (bigger steps than about $h^2/7$ blow up).

**The staircase.** A surface made of cube faces is a staircase, and a staircase has more area than the smooth surface under it. Counted plainly the blade would have 4.76 of surface instead of 3.87 and would heat about 20% too fast. So every outside face gets a weight $w$: the part of the real surface normal that points along that face. For a face looking along x that is $|n_x|$. Added over all faces this gives $n_x^2 + n_y^2 + n_z^2 = 1$ times the real area. The normals come from `blade_surface.py`.

**Does the solver work?** Tests on shapes with a known answer:

- a column heated from the top and closed at the bottom follows the textbook series solution (a sum of cosines) to better than 0.01 at three times
- a column with the root at the bottom ends as a straight line, as it should
- a small block with a very small Bi heats as one lump, $1 - e^{-rate \cdot t}$

**Does the grid matter?** Four grid sizes:

| layers in y | cubes | volume | gas area | root area | mean $\theta$ at 2% | 10% | 25% | 50% | 100% |
|---|---|---|---|---|---|---|---|---|---|
| 110 | 20673 | 0.1654 | 3.734 | 0.1128 | 0.0930 | 0.3557 | 0.6345 | 0.8324 | 0.9285 |
| 165 | 69799 | 0.1654 | 3.782 | 0.1084 | 0.0939 | 0.3574 | 0.6358 | 0.8335 | 0.9291 |
| 220 | 165477 | 0.1655 | 3.804 | 0.1086 | 0.0943 | 0.3581 | 0.6367 | 0.8340 | 0.9294 |
| 330 | 558551 | 0.1655 | 3.825 | 0.1092 | 0.0947 | 0.3585 | 0.6371 | 0.8342 | 0.9295 |
| real blade | | 0.1656 | 3.866 | 0.1089 | | | | | |

The mean temperature changes by 0.0004 or less between the last two grids, so I use 220 layers ($h = 0.01$, about 20 seconds for the whole script).

**The two networks against it**, at the middle of every cube of the 220 grid:

| time (fraction of the run) | reference mean | old: mean | old: mean difference | old: 95% within | new: mean | new: mean difference | new: 95% within |
|---|---|---|---|---|---|---|---|
| 0.02 | 0.094 | 0.102 | 0.035 | 0.106 | 0.073 | 0.032 | 0.100 |
| 0.10 | 0.358 | 0.359 | 0.016 | 0.049 | 0.344 | 0.027 | 0.090 |
| 0.25 | 0.637 | 0.641 | 0.007 | 0.024 | 0.633 | 0.014 | 0.037 |
| 0.50 | 0.834 | 0.835 | 0.003 | 0.009 | 0.834 | 0.005 | 0.012 |
| 1.00 | 0.929 | 0.930 | 0.002 | 0.007 | 0.929 | 0.004 | 0.017 |

Old is the network with the start as a loss part (`train_blade.py`), new is the one with the start built in (`train_blade_cold.py`).

What I learned from this:

- The first PINN is close to the grid solution. From 10% of the run on, its mean temperature is within 0.004 of the reference and the mean difference goes from 0.016 down to 0.002, which is about 18 K down to 2 K on a range of 1100 K. It never saw a temperature, only the equation and the conditions, and a completely different method gives nearly the same answer. This is the check I was missing.
- It also settles yesterday's question. Very early (2% of the run, under a second) the two networks are equally far off, about 0.03. After that the old one is closer at every time, about twice as close. So keeping the old network in the viewer was right.
- The two networks are wrong in opposite directions at the start. The old one is too warm at 2% (0.102 against 0.094) because it starts warm. The new one is too cold (0.073) because the ramp holds it back.
- The biggest differences (0.15 to 0.29) are in very few cubes. Early they are at the tip, later all of the worst 200 are in the bottom layer next to the root. That is the corner where the root at 0.27 meets the gas side, which I already saw in the viewer.
- The reference has its own limits and I should say them. Its surface is still a staircase, so its gas area is 1.6% low (3.804 against 3.866) and the thinnest part at the back edge is only one or two cubes thick. The hottest cube early on depends on the grid (0.60 at 2% with 220 layers, 0.81 with 330), so I did not compare hottest values at early times. The mean values hardly change with the grid.
- The grid solution never goes above $\theta = 1$, because every step is an average of values that are at most 1. The PINNs have nothing that stops them, which is how the new one got to 1.03.
- For this one problem the grid solver is faster (seconds against about 4 minutes of training) and more accurate. So the PINN is not the better tool here. Where it should pay off is the next step, finding the conductivity from a few sensor readings, where the grid solver would have to be run again for every guess.

![blade reference](figures/blade_reference.png)

## Three random starts

Every blade result so far came from one training run with seed 0. On the rod I had already seen that different seeds give different errors, so one run does not show whether the blade result is typical or lucky. `blade_seeds.py` trains the same network three times with seeds 0, 1 and 2 and compares each run with the grid solution (220 layers).

The seed only changes the weights the network starts with. The training points, the loss weights, the steps and the learning rate are the same in every run.

First a small check: seed 0 trained again today gives exactly the same weights as the `blade_net.pt` from five days ago (biggest difference 0.0). So a run can be repeated, and the differences below come from the seed and nothing else.

Loss parts at the end, on the training points (without the weights):

| seed | pde | gas | root | start |
|---|---|---|---|---|
| 0 | 0.21 | 0.0030 | 0.0034 | 0.0053 |
| 1 | 0.41 | 0.0070 | 0.0038 | 0.0100 |
| 2 | 0.47 | 0.0059 | 0.0037 | 0.0099 |

Mean difference from the grid solution over all the cubes:

| time (fraction of the run) | reference mean | seed 0 | seed 1 | seed 2 | spread between the runs | average of the three runs |
|---|---|---|---|---|---|---|
| 0.02 | 0.094 | 0.035 | 0.052 | 0.049 | 0.041 | 0.043 |
| 0.10 | 0.358 | 0.016 | 0.029 | 0.025 | 0.024 | 0.022 |
| 0.25 | 0.637 | 0.007 | 0.012 | 0.012 | 0.011 | 0.010 |
| 0.50 | 0.834 | 0.003 | 0.005 | 0.004 | 0.005 | 0.003 |
| 1.00 | 0.929 | 0.002 | 0.003 | 0.003 | 0.005 | 0.002 |

The spread is the biggest minus the smallest of the three runs at each cube, averaged over the cubes. The last column takes the average of the three networks at each cube and compares that with the grid.

The rest for each seed:

| seed | mean $\theta$ at 2% | at 10% | at 100% | 95% of cubes within, at 10% | hottest $\theta$ in the run |
|---|---|---|---|---|---|
| 0 | 0.102 | 0.359 | 0.930 | 0.049 | 1.007 |
| 1 | 0.110 | 0.363 | 0.930 | 0.104 | 1.022 |
| 2 | 0.108 | 0.361 | 0.930 | 0.072 | 1.005 |

What I learned from this:

- Seed 0 was the best of the three. The other two are about 1.4 to 1.8 times further from the grid in the first quarter of the run. So the numbers I gave yesterday (0.016 down to 0.002) were on the lucky side. The honest range from 10% of the run on is 0.016 to 0.029 going down to 0.002 to 0.003, which is about 18 to 32 K going down to 2 to 3 K.
- The overall picture does not depend on the seed. All three runs have the same mean temperature as the grid to within 0.005 from 10% on, all three end within 0.003 of it, and all three are worst in the first second.
- The runs differ from each other about as much as each one differs from the grid. So a good part of the error is just where the training happened to end up.
- But not all of it. If the error was only chance, the average of the three runs would be clearly closer to the grid than any single run. Early on it is not (0.043 at 2%, between the best and the worst). All three are too warm at 2% (0.102, 0.110, 0.108 against 0.094), so the warm start is a mistake they share. Late in the run the average is as good as the best run.
- The run with the lowest loss is also the closest to the grid (seed 0 has about half the pde part of the others). That is useful for a case with no reference: train a few seeds and keep the one with the lowest loss.
- Seed 1 goes up to $\theta = 1.022$, about 24 K above the gas, which can not happen. Seeds 0 and 2 stay under 1.01.
- Three seeds is still a small number, and I did not change the training points. A wider check would do both.

![blade seeds](figures/blade_seeds.png)

## The grid answer in the 3D viewer

Until now the viewer only showed what the network says. The grid solution was only numbers in tables. `export_blade_reference.py` puts the grid answer on the same 2642 mesh points at the same 21 times and saves it in `frontend/public/blade_reference.json`, together with the difference between the network and the grid. The viewer has three choices now: network, grid, and network minus grid.

The grid has its numbers in the middle of the cubes and the mesh points sit on the skin, so every mesh point takes the cube whose middle is closest to it. On average that is 0.8 of a cube away. The biggest is 2.8 cubes, at the back edge, where the blade is thinner than one cube. For the difference the network is asked at the middle of that same cube and not at the mesh point, so both answers are for the same place. The price is that the grid picture shows a spot just under the skin. I measured how much that matters with the network: the cube middles are 9 K cooler than the skin on average at 2 s, 3 K at 10 s and nothing at the end.

The difference gets its own colours: blue where the network is too cold, grey where the two agree, red where it is too hot. Full blue and full red are at 0.1 in $\theta$ (110 K) and the scale is the same at every time, so a grey blade late in the run really means a small difference.

At the mesh points (differences in $\theta$, 0.1 is 110 K):

| time | mean size of the difference | most too cold | most too hot | mesh points within 0.1 |
|---|---|---|---|---|
| 0 s | 0.152 | -0.091 | 0.591 | 48% |
| 2.0 s | 0.040 | -0.293 | 0.156 | 90% |
| 3.9 s | 0.023 | -0.175 | 0.131 | 99% |
| 9.8 s | 0.014 | -0.036 | 0.183 | 98% |
| 19.5 s | 0.007 | -0.046 | 0.125 | 99% |
| 39.1 s | 0.008 | -0.045 | 0.232 | 99% |

Mean size of the difference for the parts of the blade:

| part | 0 s | 2.0 s | 3.9 s | 9.8 s | 19.5 s | 39.1 s |
|---|---|---|---|---|---|---|
| ring next to the root (80 points) | 0.134 | 0.079 | 0.043 | 0.095 | 0.061 | 0.086 |
| tip ring (80 points) | 0.410 | 0.111 | 0.060 | 0.018 | 0.003 | 0.002 |
| back edge (145 points) | 0.414 | 0.069 | 0.034 | 0.017 | 0.006 | 0.007 |
| rest of the skin (2175 points) | 0.117 | 0.030 | 0.018 | 0.007 | 0.003 | 0.003 |

![blade difference](figures/blade_difference.jpg)

What the picture shows that the tables did not:

- At 0 s the grid blade is one colour (300 K everywhere) and the network blade is already hot on the tip and the back edge, up to 650 K too hot. This is the warm start again, now as a picture.
- At 2 s the mistakes are in patches. The tip is too hot, a patch just under the tip at the back edge is too cold (up to 320 K), the middle of the back edge is too hot. On the big faces of the blade the difference is about 30 K on average.
- From about 10 s on the whole blade is grey except one thin band where the blade meets the root. There the network stays 60 to 100 K too hot for the whole run. At that edge the root rule (600 K) and the gas heating meet, so the temperature changes a lot over a very short distance, and the network draws it too smooth.
- The mean difference at the mesh points (0.023 at 3.9 s, 0.008 at the end) is bigger than the mean over all the cubes from before (0.016 and 0.002). The mesh points are all at the skin, and the skin is where the network is worst. Inside the blade it is better than these numbers.
- With the 220 layer grid from the notes the back edge showed slanted stripes in the difference. I ran 330 layers (558551 cubes, about a minute) and the stripes got much weaker while the patches stayed where they were. The mean differences are the same to three decimals at 2 s and later. So the stripes came from the staircase of the grid and the patches are the network's own mistakes. The file for the viewer uses 330 layers.

So the viewer now shows both where the network can be trusted (the big faces, after the first few seconds) and where it can not (the first two seconds, the tip and back edge early, the edge at the root always).

## Sensor readings for the inverse problem

Week 3 is the inverse problem. So far I gave the computer the conductivity $k$ and asked for the temperatures. Now it goes the other way: a few temperature readings are given and $k$ has to be found.

I have no real blade and no real sensors, so I make the readings with the grid solver. `blade_sensors.py` puts six sensors inside the blade, in the middle of the thickness (like a thermocouple in a drilled hole), and reads each one every 2 seconds, 20 readings over the 39 seconds:

| sensor | where |
|---|---|
| 1 | thick part (30% along the chord), 10% of the height, close to the root |
| 2 | thick part, 25% of the height |
| 3 | thick part, half height |
| 4 | thick part, 90% of the height, close to the tip |
| 5 | front edge (5% along the chord), half height |
| 6 | thin back part (80% along the chord), half height |

**How k gets into the solver.** After the scaling $k$ is not in the equation as a number any more. It is hidden in two places: the time unit $L^2/\alpha$ with $\alpha = k / (\rho c_p)$, and $Bi = hL/k$. So for $k = c \cdot 11.4$ the same second is $c$ times as far in scaled time and $Bi$ is $c$ times smaller. I did not have to change the solver, only run it to $c \cdot \hat{t}$ with $Bi / c$. $\rho$, $c_p$ and the gas side $h$ stay the same.

Two tests for this, on shapes where I know the answer: a small block with a tiny $Bi$ heats at the same speed for every $k$ (it is one temperature all through, so how well it conducts does not matter), and a column with the root below and gas on top ends on the straight line that belongs to its own $Bi$.

**Can the readings tell one k from another?** Before trying to find $k$ I solved the blade for five values and looked at how far each sensor moves away from its readings for $k = 11.4$. Mean over the 20 readings, biggest in brackets, in kelvin:

| sensor | k = 5.7 | k = 8.55 | k = 17.1 | k = 22.8 |
|---|---|---|---|---|
| 1 thick, near the root | 40 (81) | 16 (30) | 24 (38) | 42 (70) |
| 2 thick, quarter height | 55 (78) | 19 (29) | 20 (34) | 30 (56) |
| 3 thick, half height | 49 (74) | 18 (28) | 20 (33) | 32 (53) |
| 4 thick, near the tip | 40 (75) | 15 (29) | 16 (35) | 25 (57) |
| 5 front edge | 4 (16) | 2 (6) | 4 (13) | 8 (24) |
| 6 thin back part | 6 (29) | 3 (11) | 4 (12) | 7 (17) |

The noise I put on the readings has a spread of 5 K, which is roughly what a thermocouple at these temperatures does.

![blade sensors](figures/blade_sensors.png)

What I learned:

- The four sensors in the thick part move 15 to 20 K when $k$ changes by a quarter. That is three to four times the noise, and there are 20 readings of each, so these readings should be able to pin $k$ down.
- The two sensors in the thin parts move 2 to 3 K for the same change, less than the noise. A thin piece of metal is nearly one temperature through its thickness, so how well it conducts hardly matters. It heats at the speed the gas gives it. This is the same thing the small block test checks.
- In the thick part a bigger $k$ makes the middle hotter early on, because the heat gets from the skin to the middle faster. Sensor 3 at 10 s reads 838 K for $k = 5.7$ and 965 K for $k = 22.8$.
- Close to the root it turns round later. Sensor 1 is hotter with a bigger $k$ at 10 s (757 K against 874 K) but cooler at the end (1258 K against 1152 K), because a blade that conducts better also loses more heat down into the root. So this sensor still says something about $k$ at the end of the run, when the others have all reached nearly the gas temperature.
- The thin sensors also depend on the grid. Between 220 and 330 layers the thick sensors change by 1 K or less on average, the thin ones by 2 to 3 K (8 K at most), about as much as $k$ moves them. One more reason not to rely on them.

So where the sensors are matters more than how many there are. The readings for $k = 11.4$ with the noise on them are saved in `backend/sensor_readings.csv` (120 rows). The next step is to take that file, pretend $k$ is not known, and get it back.

## Getting the conductivity back from the readings

`find_conductivity.py` takes `sensor_readings.csv` and treats $k$ as unknown. The method is the simplest one I could think of:

1. try a value of $k$
2. solve the blade with the grid solver and read the six sensors
3. measure how far those readings are from the saved ones. I call this the misfit: the root of the mean squared difference, in kelvin
4. the $k$ with the smallest misfit is the answer

One solve on the 220 layer grid takes a few seconds, so I do not solve again for every $k$. I solve for 13 values from 5.7 to 22.8 W/m K (each 12% above the one before) and join the readings with a smooth curve in between, a cubic spline in $\log k$. Then the smallest misfit is found on that curve.

| k tried | misfit, all six (K) | thick part only | thin edges only |
|---|---|---|---|
| 5.70 | 42.9 | 52.2 | 9.0 |
| 8.06 | 20.0 | 24.1 | 5.7 |
| 10.16 | 8.0 | 9.3 | 4.3 |
| 11.40 | 4.8 | 5.1 | 4.1 |
| 12.80 | 7.1 | 8.1 | 4.3 |
| 16.12 | 16.6 | 19.8 | 6.3 |
| 22.80 | 31.2 | 37.4 | 11.1 |

**The answer is k = 11.50 W/m K.** The readings were made with 11.4, so it is 0.9% off. The misfit left at the best $k$ is 4.77 K, the same as the spread of the noise that was put on the readings (4.77 K). So what is left is only noise and no other $k$ could explain the readings better. Solving the blade once more at 11.50 gives the same misfit, so the curve between the 13 values did not fool me.

**How sure is it?** I took the readings of the best fit, put new noise of the same size on them, found $k$ again, and did that 200 times. The spread of the 200 answers shows what the noise alone does to $k$.

| sensors used | k found | spread | middle 95% of the answers |
|---|---|---|---|
| all six | 11.50 | 0.10 | 11.32 to 11.71 |
| thick part (1 to 4) | 11.50 | 0.11 | 11.31 to 11.71 |
| thin edges (5 and 6) | 11.39 | 0.58 | 10.41 to 12.54 |
| sensor 1 alone | 11.48 | 0.24 | 11.11 to 11.99 |
| sensor 2 alone | 11.68 | 0.18 | 11.31 to 11.98 |
| sensor 3 alone | 11.52 | 0.19 | 11.20 to 11.87 |
| sensor 4 alone | 11.25 | 0.25 | 10.76 to 11.76 |
| sensor 5 alone | 12.42 | 0.60 | 11.36 to 13.63 |
| sensor 6 alone | 10.40 | 0.82 | 9.07 to 12.11 |

![finding k](figures/blade_find_k.png)

**What if something is a little off?** The readings were made with the same solver I fit them with, which is easier than real life. Two small checks of what a mismatch does, using all six sensors:

| what is off | k found | misfit left (K) |
|---|---|---|
| nothing | 11.50 | 4.77 |
| every sensor one cube (0.5 mm) higher than I think | 11.51 | 5.72 |
| every sensor one cube lower | 11.42 | 5.82 |
| fitted with a grid of 165 layers | 11.50 | 5.75 |
| fitted with a grid of 110 layers | 11.75 | 8.37 |

What I learned:

- It works. From 120 noisy readings $k$ comes back within 1%, and the true value is inside the range the noise allows (11.32 to 11.71). One reading is 5 K off, but there are 80 readings in the thick part and the noise averages out.
- The misfit curve has one clear lowest point for the thick sensors. For the thin edges it is nearly flat (4.1 to 5.7 K all the way from 8 to 14 W/m K), so they cannot pick a value. This is what the check in the last section said would happen.
- Leaving the thin sensors out changes nothing (11.50 both ways). On their own they give a range five times wider. Their answer of 11.39 looks good but is luck: sensor 5 alone says 12.42 and sensor 6 alone says 10.40.
- One thick sensor alone already gives $k$ to about 2%. Four of them give 1%.
- The misfit left over is a useful warning. When everything is right it equals the noise (4.8 K). When the sensors are half a millimetre away or the grid is coarser it goes up to 5.7 or 8.4 K, even where $k$ still comes out about right.
- The sensor near the root needs its position known very well. With all sensors moved by one cube, sensor 1 alone gives 12.23 (higher) or 10.81 (lower) in place of 11.48, three times more than the noise moves it. The temperature changes fast with height there. The other three thick sensors keep the combined answer between 11.42 and 11.51.
- The 95% range only counts the noise. With the 110 layer grid the answer is 11.75, outside that range. So a model that is a bit wrong can cost more than the noise does, and the range should not be read as the whole error.
- A small roughness I found on the way: the solver saves a reading at the nearest time step, which can be 0.005 s off on the 220 layer grid. In the first seconds that is up to about 1 K. Small next to 5 K of noise, so I left it.

Not checked yet: I took the gas side $h$, the root temperature and the blade shape as known. If $h$ was unknown too, a wrong $h$ might be hidden by a wrong $k$. The next step is to find $k$ with the PINN, by making it a number the training can change, and compare with this answer.

## Letting the PINN find the conductivity

`train_blade_k.py` is the first try at the inverse problem with the PINN itself. Two things change from `train_blade.py`:

- $k$ is not fixed any more. It is one more number the training can change, next to the weights of the network.
- The loss gets a fifth part, the **data loss**: the mean squared difference between the network and the 120 saved readings at the six sensors.

Without the data loss any $k$ would do, because the four physics parts can be made small for every $k$. The readings are what should pick one.

**The equations with k in them.** The scaled equations were written for $k = 11.4$. For $k = c \cdot 11.4$ they become

$$\theta_t = c \, \nabla^2 \theta \qquad\qquad -c \, \frac{\partial \theta}{\partial n} = Bi \, (\theta - 1)$$

which is the same thing `blade_sensors.py` does by stretching the time. The training changes $\log c$ and not $c$, so $c$ can never go below zero. Two tests for this part: a function that solves the heat equation exactly for $c = 2$ gives zero residual with $c = 2$ and not with $c = 1$, and when only $\log c$ is trained on a function made with $c = 1.5$ it ends on 1.5.

**First tries, 10000 steps.** I started $k$ at 5.7 and at 22.8 to see if both end in the same place.

| gas side written as | data weight | start 5.7 ends on | start 22.8 ends on |
|---|---|---|---|
| $-\partial\theta/\partial n = (Bi/c)(\theta - 1)$ | 10 | 18.7, still going up | 61.1, still going up |
| $-c \, \partial\theta/\partial n = Bi(\theta - 1)$ | 10 | 12.2, still going up | 70.9 |
| same | 100 | 23.4, coming down | 34.6, coming down |

With the first form $k$ only ever went up. The reason is in the formula: a very big $c$ makes $Bi/c$ tiny, the whole gas condition nearly vanishes, and the training can make that part of the loss small by pushing $k$ up without learning anything. With $c$ on the left that way out is closed. A data weight of 10 was too weak to hold $k$ (from 22.8 it still ran to 70.9 while the fit to the readings got worse), so I went to 100.

**The long runs, 30000 steps, data weight 100.**

| start | after 2000 steps | 5000 | 10000 | 20000 | end | misfit at the sensors (K) |
|---|---|---|---|---|---|---|
| 5.7 | 16.5 | 25.6 | 22.7 | 16.7 | 14.78 | 8.5 |
| 22.8 | 47.0 | 43.7 | 33.1 | 21.7 | 17.75 | 13.5 |

![k during the training](figures/blade_pinn_k.png)

The readings were made with $k = 11.4$ and the grid solver found 11.50. **The PINN did not find it.** It ends on 14.8 or 17.8 depending on where it started, 30% and 56% too high.

What I learned:

- In the first few thousand steps $k$ runs away (up to 26 from the low start, up to 49 from the high one). At that point the network does not obey the heat equation yet, so $k$ is being fitted to a function that is not a temperature field. After that it comes back down, slowly, as the network gets better.
- Both runs move towards each other and towards the right value, they are just not there after 30000 steps. Just before the learning rate cut the low start was still dropping by about 0.25 W/m K every 1000 steps. The cut for the last tenth of the steps, which helped the forward training, froze $k$ while it was still moving.
- The run that fits the readings better is also nearer to the true $k$ (8.5 K and 14.78 against 13.5 K and 17.75). Neither gets down to the 4.8 K of the noise that the grid solver reached. So the misfit is again a useful warning: it says the answer is not ready.
- The network's own error is the limit. It is 8 to 14 K at the sensors, and a quarter change in $k$ moves the thick sensors by only 15 to 20 K. The grid solver is within 1 K there, which is why it could pin $k$ to 1%.
- Cost: the two long runs took about 17 minutes side by side. The grid solver took 2 minutes for a better answer.

So for this blade the grid solver is the tool I would trust for $k$ today, and the PINN answer is not usable yet. Things to try next: keep $k$ fixed for the first few thousand steps so it cannot run away before the network knows the physics, do not cut the learning rate of $k$, train longer, and do the same with DeepXDE to see if it behaves the same way.

## Holding k at first

Second try, `train_blade_k_hold.py`. The first try had two problems: the two runs ended on different values, and both were too high. I thought both came from $k$ running away in the first few thousand steps. So two changes:

1. $k$ is held at its starting value for the first 3000 steps. The network gets time to learn the heat equation before $k$ may move.
2. $k$ gets its own learning rate (0.01, ten times the network's), and it is not cut for the last tenth of the steps.

Everything else is the same: 30000 steps, data weight 100, starts at 5.7 and 22.8.

| step | k from 5.7 | k from 22.8 | apart | apart in the first try |
|---|---|---|---|---|
| 5000 | 25.17 | 27.23 | 2.06 | 18.07 |
| 10000 | 21.48 | 22.10 | 0.62 | 10.42 |
| 15000 | 18.59 | 18.88 | 0.28 | 7.14 |
| 20000 | 16.43 | 16.63 | 0.20 | 5.02 |
| 30000 | 14.47 | 14.87 | 0.41 | 2.97 |

![k with the hold](figures/blade_pinn_k_hold.png)

**The first problem is fixed.** From step 10000 on the two runs are within 0.2 to 0.6 W/m K of each other, where they were 3 to 10 apart before. Where $k$ starts no longer decides the answer.

**The second problem is not.** Both end on about 14.5 to 14.9, still 27 to 30% above 11.4. And holding $k$ did not stop the jump: as soon as $k$ is let go it goes straight up to 26 to 28 and then comes down slowly, the same way as before.

What I learned:

- $k$ does not run away because it moves too early. It goes to whatever value suits the network at that moment, and a network that is still rough wants a $k$ that is too high. My guess at why: a rough network gives a temperature field that is too smooth, and a blade that conducts better also has a smoother field.
- How fast $k$ is allowed to move does not matter. In two shorter test runs (12000 steps) a learning rate of 0.01 ended on 20.5 and 20.9, and 0.003 on 20.9 and 21.6. So $k$ is not waiting for its own steps, it is waiting for the network.
- The right panel of the figure shows this best: $k$ against the misfit at the sensors. As the network fits the readings better, $k$ comes down along a nearly straight line, about 0.55 to 0.59 W/m K for every kelvin of misfit, the same for both runs.
- That line points at the grid solver's answer. Followed down to the 4.77 K of misfit the grid solver reached, it gives $k$ = 11.29 and 11.37. This is a trend drawn past the end of my data (the runs stop at about 10 K before the cut), not a result. But it says the PINN is on its way to the right $k$ and is only short of accuracy, not stuck on a wrong one.
- After the network's learning rate is cut the misfit drops from about 10 K to 8 to 9 K while $k$ hardly moves (the flat bit at the left end of the lines). The cut makes the loss less jumpy, it does not make the network much better.
- Misfit at the end: 8.1 K and 8.9 K. The sensors in the thin edges are fitted best (5 to 7 K), the one near the root worst (10 to 12 K), which is also where the forward PINN was worst.

So after two tries: the PINN can be made to give one answer whatever the start, but with this network size and 30000 steps the answer is 14.5 to 14.9, and the grid solver's 11.50 stays the one to trust. To get the PINN there the network has to get more accurate, not the search for $k$ smarter: more steps, a bigger network, or more points near the root.

## Training for twice as long

Third try, `train_blade_k_longer.py`. The simplest way to make the network more accurate is to train it longer. So I took the two networks from the run with the hold and trained them for another 30000 steps, 60000 in all. The question was if $k$ keeps coming down along the straight line from the last section, which pointed at about 11.3.

The saved files only hold the network and not the state of the optimiser, so the optimiser starts new. The loss jumps for the first steps after the restart and is back where it was within about 200 steps.

| start | steps | k found | misfit at the sensors (K) |
|---|---|---|---|
| 5.7 | 30000 | 14.47 | 8.1 |
| 5.7 | 60000 | 13.24 | 5.8 |
| 22.8 | 30000 | 14.87 | 8.9 |
| 22.8 | 60000 | 13.39 | 6.2 |

![k with 60000 steps](figures/blade_pinn_k_longer.png)

$k$ did come down, and the two runs are now 0.15 apart. But it is still 16 to 17% above 11.4, and it did not follow the line.

What I learned:

- **The line from the last section was too hopeful.** Just before the last learning rate cut the misfit was 7.0 K and 7.4 K. For that the line gives $k$ = 12.5 and 12.9. The runs were on 13.3 and 13.5. In the right panel the new part of the curves bends away above the dotted line. I wrote last time that the line was a trend past my data and not a result, and it did not hold.
- **$k$ comes down slower and slower.** Between steps 20000 and 27000 it dropped by about 0.2 W/m K every 1000 steps. Between 35000 and 45000 by 0.05 to 0.07, and between 45000 and 57000 by 0.03 to 0.05. At the last rate the way from 13.3 to 11.4 would take another 40000 to 60000 steps, and the rate is still falling.
- **The misfit has a floor.** The readings have 5 K of noise in them, so the misfit cannot go below about 4.8 K however good the network is (that is what the grid solver reached). At 5.8 K the network is already close to that floor while $k$ is still far off. So near the floor the misfit says little about how wrong $k$ is. My guess is that this is why the straight line stopped working: taking the noise out (5.8 K of misfit with 4.8 K of noise leaves about 3.3 K of real error, before it was 6.5 K), the network's own error has halved but the error in $k$ went down only from 3.1 to 1.8.
- The network itself did get better. The thick sensors went from 8 to 12 K down to 6 to 8 K and the thin ones are at 4 to 5 K, which is the noise.
- Cost: the 30000 extra steps took 26 minutes for the two runs side by side. Together with the first 30000 that is about 45 minutes for an answer that is 16% off. The grid solver needed 2 minutes for one that is 1% off.

So more steps help, but not enough to be worth it. After three tries the PINN gives 13.2 to 13.4 for a $k$ of 11.4. The next thing to try is a bigger network (more layers and units), to see if that fits the blade better at the same number of steps.
