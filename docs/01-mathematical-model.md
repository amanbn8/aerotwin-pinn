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
