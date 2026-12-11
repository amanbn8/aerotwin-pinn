# Mathematical model

Week 1 goal: write down exactly which equation the network has to obey, on which domain, with which boundary and initial conditions.

## 1. What we are modelling

The quantity of interest is the temperature inside the solid blade, $T(x, y, z, t)$, in kelvin.

Heat moves through the metal by conduction. The hot gas outside and the cooled root are not simulated directly in this first version; they enter the problem through the boundary conditions. Solving the gas flow itself (Navier–Stokes) is out of scope for Weeks 1–2.

## 2. Governing equation

Energy conservation in a solid gives the heat equation:

$$
\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + q
$$

| Symbol | Meaning | Unit |
|--------|---------|------|
| $\rho$ | density | kg/m³ |
| $c_p$ | specific heat capacity | J/(kg·K) |
| $k$ | thermal conductivity | W/(m·K) |
| $q$ | internal heat generation | W/m³ |

Assumptions for the first version:

- material properties are constant (no dependence on temperature),
- no internal heat source, so $q = 0$.

With these, the equation reduces to

$$
\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} + \frac{\partial^2 T}{\partial z^2} \right),
\qquad \alpha = \frac{k}{\rho c_p}
$$

where $\alpha$ is the thermal diffusivity in m²/s. It says how quickly the material evens out a temperature difference.

## 3. Domain

The work is staged so each step can be checked before the next one:

1. **1D rod**, $x \in [0, L]$. Has an exact solution, used to validate the network.
2. **2D plate**, a flat cross-section of the blade.
3. **3D blade**, the real geometry loaded from a mesh.

Time runs over $t \in [0, t_{end}]$.

## 4. Boundary and initial conditions

| Where | Type | Condition | Physical meaning |
|-------|------|-----------|------------------|
| Blade root | Dirichlet | $T = T_{root}$ | The root is held at a fixed temperature by cooling |
| Surfaces in the gas stream | Robin (convective) | $-k \dfrac{\partial T}{\partial n} = h\,(T - T_{gas})$ | Hot gas heats the surface; the hotter the gas relative to the surface, the larger the heat flux |
| Start, $t = 0$ | Initial | $T = T_0$ | The whole blade starts at a uniform temperature |

Here $n$ is the outward normal of the surface and $h$ is the convective heat transfer coefficient in W/(m²·K).

## 5. Dimensionless form

Raw values span very different scales (millimetres, hundreds of seconds, over a thousand kelvin). Networks with `tanh` activations train badly on such inputs, so everything is rescaled to order one:

$$
\hat{x} = \frac{x}{L}, \qquad
\hat{t} = \frac{\alpha t}{L^2}, \qquad
\theta = \frac{T - T_0}{T_{gas} - T_0}
$$

$\hat{t}$ is the Fourier number. $\theta = 0$ means "still at the starting temperature" and $\theta = 1$ means "as hot as the gas".

Substituting, the heat equation loses all its constants:

$$
\frac{\partial \theta}{\partial \hat{t}} = \hat{\nabla}^2 \theta
$$

and the conditions become

$$
\theta = \theta_{root} \ \text{(root)}, \qquad
-\frac{\partial \theta}{\partial \hat{n}} = Bi\,(\theta - 1) \ \text{(gas side)}, \qquad
\theta(\hat{\mathbf{x}}, 0) = 0
$$

with the Biot number $Bi = hL/k$, the ratio of convection at the surface to conduction inside the solid.

## 6. Starting parameter values

These are first assumptions to get the model running and will be revisited.

| Parameter | Value | Note |
|-----------|-------|------|
| Material | Inconel 718 | Common nickel superalloy for turbine parts |
| $k$ | 11.4 W/(m·K) | Approximate, room temperature |
| $\rho$ | 8190 kg/m³ | Approximate |
| $c_p$ | 435 J/(kg·K) | Approximate |
| $\alpha$ | $3.2 \times 10^{-6}$ m²/s | From $k / (\rho c_p)$ |
| $L$ | 0.05 m | Characteristic blade length |
| $h$ | 1000 W/(m²·K) | Placeholder |
| $Bi$ | 4.4 | From $hL/k$ |
| $T_0$, $T_{root}$, $T_{gas}$ | 300 K, 600 K, 1400 K | Placeholders |

The characteristic time is $L^2/\alpha \approx 780$ s, so one unit of $\hat{t}$ is about 13 minutes of real time.

## 7. How this becomes a loss function

The network $N_\phi$ takes $(\hat{x}, \hat{y}, \hat{z}, \hat{t})$ and returns $\theta$. Automatic differentiation gives its derivatives with respect to the inputs, so the PDE residual can be evaluated at any point:

$$
r = \frac{\partial \theta}{\partial \hat{t}} - \left( \frac{\partial^2 \theta}{\partial \hat{x}^2} + \frac{\partial^2 \theta}{\partial \hat{y}^2} + \frac{\partial^2 \theta}{\partial \hat{z}^2} \right)
$$

If the network obeyed the physics perfectly, $r$ would be zero everywhere. The total loss is a weighted sum of four mean-squared terms:

$$
\mathcal{L} = \lambda_{pde}\,\mathcal{L}_{pde} + \lambda_{bc}\,\mathcal{L}_{bc} + \lambda_{ic}\,\mathcal{L}_{ic} + \lambda_{data}\,\mathcal{L}_{data}
$$

- $\mathcal{L}_{pde}$: residual $r$ at random interior points (collocation points),
- $\mathcal{L}_{bc}$: mismatch on the boundaries,
- $\mathcal{L}_{ic}$: mismatch at $\hat{t} = 0$,
- $\mathcal{L}_{data}$: mismatch against the few available sensor readings.

Only the last term needs measured data. The first three come from physics alone, which is why a PINN can work with a tiny dataset.

## 8. Validation case

Before moving to the blade, the network is checked on a problem with a known answer. For a 1D rod with both ends held at $\theta = 0$ and an initial profile $\theta(\hat{x}, 0) = \sin(\pi \hat{x})$, the exact solution is

$$
\theta(\hat{x}, \hat{t}) = e^{-\pi^2 \hat{t}} \sin(\pi \hat{x})
$$

The PINN prediction will be compared against this and the error reported.
