#!/usr/bin/env python
# coding: utf-8

# # Numerical Methods — Finite Volume Theory
# 
# Before touching OpenFOAM (which is a Finite Volume Method / FVM code), this
# notebook covers *how* the continuous equations from
# `../01_cfd_fundamentals/02_governing_equations.py` get turned into a
# discrete system a computer can solve: what FVM actually does differently from
# finite difference or finite element methods, how convection/diffusion terms
# get discretized, and why pressure-velocity coupling needs its own dedicated
# algorithm (SIMPLE/PISO/PIMPLE).

# ## 1. Three ways to discretize: FDM vs FVM vs FEM
# 
# | Method | Core idea | Conserves flux exactly? | Handles complex geometry? |
# |---|---|---|---|
# | **Finite Difference (FDM)** | Replace derivatives with Taylor-series difference formulas at grid points | No (only approximately, as mesh refines) | Poorly — needs a structured/Cartesian grid |
# | **Finite Volume (FVM)** | Integrate the governing equations over small control volumes; track fluxes across cell faces | **Yes, exactly** — what leaves one cell face enters the neighbor | Well — arbitrary unstructured polyhedral cells (this is what OpenFOAM uses) |
# | **Finite Element (FEM)** | Represent the solution as a weighted sum of basis functions; minimize a weak-form residual | Not directly (weak sense) | Well — unstructured meshes, strong for solid mechanics |
# 
# **Why OpenFOAM uses FVM**: for conservation laws like mass and momentum,
# exact discrete conservation is extremely valuable — it means the discrete
# equations don't silently leak or create momentum/mass, no matter how coarse
# or distorted the mesh. This matters especially for the body-fitted, graded
# mesh used in `../01_cfd_fundamentals/04_domain_and_mesh/`.

# ## 2. Control volumes, fluxes, and the divergence theorem
# 
# FVM starts from the *integral* form of a conservation law, not the
# differential form. For any transported quantity $\phi$ (e.g. a velocity
# component), integrating its governing equation over a control volume $V$ with
# boundary $\partial V$ and applying the **divergence theorem**:
# 
# $$\int_V \nabla\cdot(\mathbf{F})\, dV = \oint_{\partial V} \mathbf{F}\cdot\mathbf{n}\, dA$$
# 
# turns a volume integral of a divergence into a **surface integral of fluxes**
# through the cell's faces. In discrete form, for a cell with faces $f$:
# 
# $$\oint_{\partial V} \mathbf{F}\cdot\mathbf{n}\, dA \approx \sum_{f} \mathbf{F}_f \cdot \mathbf{n}_f\, A_f$$
# 
# Every cell computes fluxes at its own faces, and by construction, the flux
# leaving one cell through a shared face is *exactly* the negative of the flux
# entering its neighbor through that same face — this is what makes FVM
# conservative. All that's left is deciding **how to estimate $\mathbf{F}_f$ at
# each face** from the cell-center values on either side — that's the
# "interpolation scheme" question, addressed next.

# ## 3. Face interpolation & discretization schemes
# 
# Cell-center values must be interpolated to face values for the convection
# term (transporting $\phi$ *with* the flow $\mathbf{u}$). Three common
# schemes, in increasing order of accuracy/decreasing robustness:
# 
# - **Upwind**: take the face value from whichever neighboring cell the flow is
#   coming *from*. First-order accurate, very robust (bounded, no
#   oscillations), but introduces artificial ("numerical") diffusion that can
#   smear sharp gradients and shear layers.
# - **Central differencing (linear)**: linearly interpolate between the two
#   neighboring cell centers. Second-order accurate, but can produce unphysical
#   oscillations near sharp gradients or on non-smooth meshes (violates
#   boundedness).
# - **QUICK** (Quadratic Upstream Interpolation for Convective Kinematics):
#   quadratic fit using two upstream points and one downstream point.
#   Third-order accurate, a good compromise, but still needs limiting near
#   discontinuities to stay bounded.
# 
# In practice, OpenFOAM schemes are specified per-term in `fvSchemes` (see the
# `system/fvSchemes` files in `../03_openfoam_study/cases/*/system/`) — e.g. a
# bounded, blended scheme like `linearUpwind` or `limitedLinear` for the
# convection term (`div(phi,U)`) gets most of central-difference's accuracy
# while retaining upwind's robustness near the cylinder's sharp wake gradients.
# The diffusion (Laplacian) term is comparatively benign and almost always
# `Gauss linear corrected` (second-order central).
import numpy as np
import matplotlib.pyplot as plt

# Illustrate upwind vs central vs QUICK behavior on a step-like profile
x = np.linspace(0, 1, 21)
phi_exact = np.where(x < 0.5, 1.0, 0.0)  # a sharp step, advected by a uniform flow

rng = np.random.default_rng(0)
upwind = np.clip(phi_exact + 0.0, 0, 1)  # upwind is bounded, just smeared -> emulate with a moving-average smear
def smear(y, width):
    kernel = np.ones(width) / width
    return np.convolve(y, kernel, mode="same")

upwind_smeared = smear(phi_exact, 3)
central_oscillatory = phi_exact + 0.15 * np.sin(2 * np.pi * x * 6) * (np.abs(x - 0.5) < 0.15)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x, phi_exact, "k--", label="Exact step (e.g. a shear-layer edge)")
ax.plot(x, upwind_smeared, "o-", label="Upwind: smeared, but bounded", color="#3182bd")
ax.plot(x, central_oscillatory, "s-", label="Central: sharper, but oscillates", color="#e6550d")
ax.set_xlabel("x")
ax.set_ylabel("$\\phi$")
ax.set_title("Qualitative behavior of discretization schemes near a sharp gradient")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("discretization_schemes.png", dpi=140)
plt.show()


# ## 4. Pressure-velocity coupling: SIMPLE, PISO, PIMPLE
# 
# As derived in `../01_cfd_fundamentals/02_governing_equations.py` §4,
# pressure has no evolution equation of its own — it's a Lagrange multiplier
# enforcing $\nabla\cdot\mathbf{u}=0$. Three closely related iterative
# algorithms solve this coupling in OpenFOAM:
# 
# - **SIMPLE** (Semi-Implicit Method for Pressure-Linked Equations): for
#   **steady-state** problems (`simpleFoam`, used for the Re=10 and Re=40
#   cases). Guess a pressure, solve momentum, correct pressure/velocity to
#   satisfy continuity, repeat until converged. Under-relaxation is required for
#   stability since each iteration is not time-accurate — it's just marching
#   toward a converged steady solution.
# - **PISO** (Pressure-Implicit with Splitting of Operators): for
#   **transient** problems. Solves momentum once per timestep, then does
#   *multiple* pressure-correction sub-steps within that same timestep (no
#   under-relaxation needed since each timestep is meant to be time-accurate).
# - **PIMPLE**: a hybrid — PISO's pressure-correction loop wrapped in an outer
#   loop that behaves like SIMPLE, allowing larger timesteps (Courant number
#   can exceed 1) at the cost of extra outer iterations per timestep. Used for
#   the Re=1000 turbulent case (`pimpleFoam`) since it also needs to iterate on
#   the turbulence-model equations within each timestep.
# 
# `icoFoam` (used for the Re=100 and Re=200 laminar unsteady cases) implements
# PISO directly for the fixed-property incompressible laminar equations — no
# turbulence model, so a lighter, purpose-built solver than PIMPLE.
# 
# | Case | Solver | Coupling algorithm | Why |
# |---|---|---|---|
# | Re=10, Re=40 | `simpleFoam` | SIMPLE | Steady-state — no need to resolve time accurately |
# | Re=100, Re=200 | `icoFoam` | PISO | Transient, laminar, no turbulence model needed |
# | Re=1000 | `pimpleFoam` | PIMPLE | Transient + turbulence model (k-ω SST) needs the outer-loop flexibility |

# ## Summary
# 
# FVM's exact face-flux conservation is why OpenFOAM can handle the graded,
# unstructured, body-fitted mesh from `04_domain_and_mesh/` without any special
# treatment near the cylinder or in the wake-refined region. The scheme choice
# (upwind vs linear vs QUICK-like blends) controls the accuracy/robustness
# trade-off, and SIMPLE/PISO/PIMPLE are three variations on the same
# pressure-correction idea, chosen per case based on whether the problem is
# steady, transient-laminar, or transient-turbulent.
# 
# **Next**: [`../03_openfoam_study/`](../03_openfoam_study) — see this same
# pressure-velocity coupling problem solved in practice, via OpenFOAM's
# implicit FVM machinery on the body-fitted mesh from Module 1.
