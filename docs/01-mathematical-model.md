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
