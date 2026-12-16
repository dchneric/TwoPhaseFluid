# Algorithms

How the two-phase flow tank works: the equations, how they are discretised and
solved, how the solver is laid out on the CPU and the GPU, how the tank is
rendered, and how the results were validated. Numbers in brackets refer to the
[references](#references) at the end.

## Contents

1. [Equations](#1-equations)
2. [Discretisation](#2-discretisation)
3. [Pressure solve: multigrid-preconditioned CG](#3-pressure-solve-multigrid-preconditioned-cg)
4. [Back ends](#4-back-ends)
5. [3D tank](#5-3d-tank)
6. [Three phases: two liquids and air](#6-three-phases-two-liquids-and-air)
7. [Rendering](#7-rendering)
8. [Validation](#8-validation)
9. [Performance](#9-performance)
10. [Known limits](#10-known-limits)
11. [References](#references)

## 1. Equations

Each phase is an incompressible Newtonian fluid:

ρ(φ)(∂u/∂t + u·∇u) = −∇p + ∇·[μ(φ)(∇u + ∇uᵀ)] + ρg,  ∇·u = 0,

with the jump condition [p] = σκ across each interface (κ the curvature, σ the
surface tension of that pair of phases). The interface is the zero level of a
signed-distance function φ (φ < 0 is liquid) [2, 3]. Density is sharp at the
interface; viscosity is smoothed over 1.5 cells.

The tank is 0.6 m wide. Its walls and bottom are no-slip; the top is open to the
atmosphere (p = 0) and stress-free. Tilting the tank rotates gravity in the tank
frame. Shaking it moves the tank sideways as X(t) = A sin(ωt) and adds the
fictitious force −Ẍ, with ω set relative to the first sloshing mode f₁ of
linear theory [12].

Fluid properties are SI values at 20 °C:

| fluid | ρ (kg/m³) | μ (Pa·s) | σ against air (N/m) |
|---|---|---|---|
| water | 998.2 | 1.002 × 10⁻³ | 0.0728 |
| light oil | 870 | 0.030 | 0.032 |
| glycerol | 1261 | 1.41 | 0.0634 |
| air | 1.204 | 1.81 × 10⁻⁵ | — |

## 2. Discretisation

| part | method |
|---|---|
| Grid | Staggered MAC grid [1]: velocities on cell faces, pressure and level sets at cell centres |
| Interface transport | MacCormack advection with the Selle et al. limiter [4] and an RK2 characteristic trace |
| Re-initialisation | φ_τ + sgn(φ₀)(\|∇φ\| − 1) = 0 [3] with ENO2 differences, plus the second-order sub-cell fix of du Chéné, Min & Gibou [5] that pins the zero level set to its quadratically interpolated position |
| Mass | A global volume correction offsets the small level-set drift (about 10⁻³ % per step). Liquid that leaves through the open top is accounted for |
| Pressure | Variable-coefficient Poisson equation with the ghost-fluid method [6]: density is sharp at the interface and the jump σκ enters the right-hand side |
| Curvature | κ = ∇·(∇φ/\|∇φ\|) from central differences, shifted from the cell centre to the interface: κ/(1 − φκ) in 2D and κ/(1 − φκ/2) in 3D, exact for circles and spheres |
| Viscosity | Full stress tensor with variable μ, explicit |
| Momentum transport | The liquid velocity is extrapolated 4 cells into the air [7]; the interface moves with it, and near the interface velocity uses first-order semi-Lagrangian advection |
| Time step | Adaptive: advective CFL 0.8 on liquid speeds, the capillary limit of Brackbill et al. [8], explicit viscosity, gravity, and at most 3 cells per step for any velocity |

**Stabilisation you should know about:**
- **Air-speed cap:** faces with air on both sides are capped at 4 × the peak liquid speed. This acts only on one-cell-thin air jets the grid cannot resolve, such as air squeezed out under an impacting front, and has no effect in the validation cases. Because of it, the app reports divergence over liquid cells only.
- **Velocity extrapolation:** extrapolating the liquid velocity into the air slightly changes the inertia of the air next to the interface. This is the usual trade-off of sharp-interface solvers; the air carries about 1/800 of the liquid's momentum.

## 3. Pressure solve: multigrid-preconditioned CG

Conjugate gradient, warm-started, preconditioned by one multigrid V-cycle [10]:

- **Hierarchy:** cell-centred, with coarse dimensions ⌈n/2⌉ per axis (odd sizes allowed).
- **Transfer:** bilinear (2D) or trilinear (3D) prolongation; restriction is its exact transpose Pᵀ.
- **Coarse operators:** re-discretised. Each coarse face coefficient is the mean of the fine ghost-fluid coefficients it covers, multiplied by (area / distance) of the coarse cell: 1 in 2D, 2 in 3D, which keeps the operator consistent with Pᵀ. The top Dirichlet terms are coarsened the same way.
- **Smoother:** damped Jacobi (ω = 0.8), 4 sweeps down and 4 up, with extra sweeps on the coarsest level. Pre- and post-smoothing are identical, so the V-cycle is a fixed symmetric positive-definite operator, which CG requires.
- **Stopping:** until every cell's residual net outflow is below 1 µm/s.

The iteration count no longer grows with the grid (2D dam break, mean CG iterations per step):

| grid | MIC(0)-PCG (browser version) | MG-PCG |
|---|---|---|
| 128 × 80 | 49 | 15.6 |
| 192 × 120 | 66 | 16.6 |
| 256 × 160 | 83 | 17.3 |

Jacobi was chosen over red-black Gauss–Seidel because it vectorises (8 floats
per AVX2 instruction) and maps directly to the GPU. One sweep is weaker, but a
V-cycle is about 3.5× cheaper.

## 4. Back ends

| back end | grids | what runs where |
|---|---|---|
| **CPU** (`src/cpu_solver.*`, `multigrid.h`, `simd.h`) | 2D, one liquid | Double-precision solver with OpenMP threads (half the hardware threads, at most 4) and a single-precision multigrid preconditioner. The CG vector operations and the smoother use AVX2/FMA intrinsics |
| **GPU 2D** (`src/gpu_solver.*`, `shaders/solver.comp`) | 2D, one liquid | The whole time step as OpenGL 4.3 compute shaders on one storage buffer, single precision with double-precision reductions |
| **GPU 3D** (`src/gpu_solver3d.*`, `shaders/solver3d.comp`) | 3D; any two-liquid run | The 3D and three-phase solver. With one depth cell and no front or back walls it is also the 2D two-liquid solver |

The CPU and GPU 2D back ends give the same results to the digits shown in
[§ 8](#8-validation).

**The GPU never waits on the GPU while stepping.** On the development machine
(Radeon RX 550X, Windows) a GPU→CPU round trip (fence or read-back) takes
3–15 ms, so:
- the time step, tank motion and CG convergence are computed on the GPU;
- CG iterations issued after convergence exit at once. The host issues 1.5 × the recent maximum iteration count plus 8;
- frames come back through asynchronous snapshot copies whose fences are polled.

**Few dispatches per iteration.** Each dispatch has a fixed cost of about
4–7 µs even with almost no work, so the V-cycle is fused:
- in 2D, each fine level is smoothed in 16 × 16 tiles with a 4-cell halo in shared memory: all 4 sweeps and the residual in one dispatch, bit-for-bit equal to 4 global sweeps;
- every level with 1024 cells or fewer runs inside a single 1024-thread work group;
- one CG iteration is about 10 dispatches instead of about 36.

**Buffer usage matters.** Storage buffers must be created as `GL_DYNAMIC_COPY`.
With `GL_DYNAMIC_DRAW` this driver placed them in system memory and every
kernel was 10–75× slower.

## 5. 3D tank

- **Grid:** a 3D MAC grid for a tank 0.6 m wide and 0.15 m ("slim") or 0.3 m ("deep") deep, with no-slip front and back walls.
- **Method:** the 2D method extended to three dimensions: trilinear RK2 MacCormack advection, 3D ENO2 re-initialisation with the sub-cell fix, the full 3D viscous stress tensor on cell edges, mean curvature (κ₁ + κ₂), the ghost-fluid jump and a 7-point MG-PCG.
- **Stirring:** the paddle is a vertical cylinder through the full depth.

## 6. Three phases: two liquids and air

The second liquid is immiscible with water:

| second liquid | ρ (kg/m³) | μ (Pa·s) | σ against air | σ against water | behaviour |
|---|---|---|---|---|---|
| light mineral oil | 850 | 0.03 | 0.030 N/m | 0.050 N/m | floats, forms lenses |
| silicone oil 100 cSt | 965 | 0.0965 | 0.0209 N/m | 0.040 N/m | floats, spreads into a film |
| fluorinated oil | 1917 | 0.0051 | 0.0177 N/m | 0.055 N/m | sinks |

The method follows Losasso et al. [9]:
- **Level sets:** one per phase (water, liquid 2, air), advected with the same characteristic trace and re-initialised separately.
- **Overlap fix:** a projection subtracts the mean of the two smallest values at each point, which removes overlaps and gaps.
- **Interface jumps:** the ghost-fluid jump uses that pair's surface tension; the curvature comes from (φ_a − φ_b)/2, and the density is sharp across each pair of phases.
- **Viscosity:** a smoothed mixture of the three phases.
- **Volume:** each liquid has its own volume target, which accounts for outflow through the open top. The correction moves that liquid's boundary and, by the same amount in the other direction, the competing phase's; the projection then keeps the full correction.

**Scenarios.** Every scenario has a two-liquid version (for example the dam
break with a water column and an oil column, layered sloshing, an oil drop
falling into water, oil droplets rising). Two exist only with two liquids:

- **Heavy layer on top (Rayleigh–Taylor)** [16, 17]: the heavier liquid lies on the lighter one (10 cm lower layer, 5 cm upper layer, air above). The interface carries a small perturbation, a sum of wall-compatible modes cos(mπx/W) cos(nπz/D) (m = 2…9, n = 0…4 in 3D) with fixed pseudo-random weights and peaks of about 3 mm. The modes grow, and the heavy liquid falls through the light one in fingers. With fluorinated oil on water the Atwood number is 0.31 and the capillary cut-off wavelength 2π(σ/(Δρ g))^½ is 1.6 cm, so every mode the grid resolves is unstable.
- **Rising oil blob:** a 5 cm-radius blob of the second liquid at the bottom of a 20 cm pool (or just under the surface if it is heavier than water). It rises, rolls up, and spreads under the free surface; mineral oil's spreading coefficient S = σ_wa − σ_oa − σ_wo = −7.2 mN/m is negative, so it gathers into a floating layer rather than a monolayer.

## 7. Rendering

`shaders/raytrace.frag` is a fragment-shader ray tracer:

- **Geometry:** in 2D the level set is upsampled 4× with Catmull–Rom interpolation (`upsample.frag`) and extruded through a fixed 12 cm depth; in 3D the level sets are a volume texture with one channel per phase. Rays sphere-trace the liquid surfaces, and replay blends consecutive frames in time.
- **Reflection:** the exact unpolarised Fresnel equations [13] at the glass (n = 1.5) and every liquid interface.
- **Refraction:** Snell's law with n = 1.333 for water, 1.47 for oil and 1.473 for glycerol, including total internal reflection, which gives the silvery look of the surface seen from below. With two liquids the tracer knows which of the three media a ray is in and refracts at water–air, oil–air and water–oil interfaces.
- **Absorption:** Beer–Lambert, with water's red, green and blue coefficients (0.45, 0.065, 0.02 m⁻¹) close to the pure-water spectrum [14], plus an optional blue dye and a little single scattering. Each second liquid has its own colour: mineral oil amber, silicone clear, fluorinated oil dyed magenta.
- **Lighting:** soft shadows from the key light through the tank, tinted by the liquid, on a tiled backdrop and bench; ACES tone mapping with Narkowicz's fit [15].
- **Science views** (`science.frag`): vorticity, speed and pressure, with the interface drawn on top; in 3D they show the mid-depth slice.

A 2D bubble renders as a cylindrical air pocket through the tank depth, like a
Hele-Shaw cell; that is the honest 3D reading of a 2D section.

## 8. Validation

Run with `bin\Release\tests.exe [--gpu] <tests>`. h is the cell size.

**2D, one liquid** (`hydro,laplace,wave,dam`):

| test | browser (JS) | C++ CPU | C++ GPU |
|---|---|---|---|
| Hydrostatic pool, 96 × 60, 1 s at rest: error of p(bottom) vs ρgh | 0.003 % | 0.003 % | 0.002 % |
| Static drop R = 5 cm, g = 0, vs Laplace Δp = σ/R (96 × 60 / 192 × 120) | −0.06 / +0.28 % | −0.06 / +0.27 % | −0.06 / +0.24 % |
| Standing wave vs ω² = (gk + σk³/ρ) tanh kd [12], period error (96 × 60 / 192 × 120) | 0.60 / 0.34 % | 0.60 / 0.34 % | 0.60 / 0.34 % |
| Dam break, a × 2a column (a = 15 cm; the app's Dam break scenario uses 12 cm), 192 × 120: front Z = x/a at T = t√(2g/a) = 1, 2, 2.5 | 1.53, 2.62, 3.30 | 1.53, 2.62, 3.30 | 1.53, 2.62, 3.30 |
| Dam break, max divergence | 3e-4 1/s | 2.5e-4 1/s | 3.1e-4 1/s |

The dam break is the set-up of Martin & Moyce [11], so the front positions can
be compared with their measurements.

**3D and three phases** (`--gpu hydro3,laplace3,wave3,dam3,mp,mpbench,rt,mpnew`):

| test | result |
|---|---|
| 3D hydrostatic, 64 × 40 × 16 | p error 0.004 %, max \|u\| 4e-6 m/s |
| 3D static drop vs Δp = 2σ/R (64 × 40 × 16 / 96 × 60 × 24) | +0.34 % / +0.57 %, spurious currents 2.5 / 1.2 mm/s |
| 3D standing wave, 64 × 40 × 16 (with front and back walls) | period 0.66 % above inviscid theory |
| 3D dam break, full-depth column a = 15 cm, 96 × 60 × 24 | Z = 1.52, 2.58, 3.25 at T = 1, 2, 2.5 (2D: 1.53, 2.62, 3.30; the side walls add drag), divergence 5e-4 1/s |
| Three-phase layered hydrostatics (oil floats, oil sinks, 2D section) | p error 0.004 / 0.003 / 0.002 %, max \|u\| ≤ 4e-6 m/s |
| Oil drop in water, g = 0, vs 2σ_wo/R (3D) and σ_wo/R (2D section) | +0.76 % / +0.52 % |
| Volume over 1–2 s of dam, slosh and drop runs | water within 0.07 %; liquid 2 within 0.03 % (layers, droplets) and −0.4 % (a 3-cell-radius sinking drop) |
| Rayleigh–Taylor growth rate, fluorinated oil (8 cm) on water (10 cm), one mode of wavelength 15 cm, 2D section (`rt`, `rt512`) | 128 × 80: −6.4 %; 256 × 160: −3.3 %; 512 × 320: −3.5 % against linear theory (below) |
| Rayleigh–Taylor and rising blob, 3D 48 × 30 × 24, 1.5 s (`mpnew`) | stable; water volume within 0.01 %; liquid 2 within 0.001 % (fingers) and +1.2 % (blob: the spreading layer becomes thinner than a cell) |

**Rayleigh–Taylor test.** The interface starts at rest as y = h₁ + a₀ cos kx
(a₀ = 0.5 mm, k = 2π / 15 cm). Linear theory for two layers between rigid
walls [18] gives a(t) = a₀ cosh γt with

γ² = (gk(ρ₂ − ρ₁) − σk³) / (ρ₁ coth kh₁ + ρ₂ coth kh₂),

11.31 1/s here. The free surface above the heavy layer sees e^(−kh₂) = 3 % of
the motion, and viscosity changes γ by about 0.03 %. The test fits
acosh(a/a₀) = γt while ka < 0.25. The measured rate is low by 6.4 % at 32 cells
per wavelength and 3.3 % at 64, but stays at 3.5 % at 128, and limiting the fit
to ka < 0.08 or starting from a₀ = 0.2 mm changes it by less than 1 %. So the
remaining 3–4 % is not resolution or nonlinearity; the likely cause is the
numerical damping of the first-order semi-Lagrangian advection used next to
interfaces (§ 2), which acts at the interface whatever the grid.

Other tests and benchmarks: `scenes`, `profile`, `bench`, `mgbench`,
`gpubench`, `gpuasync`, `gpuprofile`, `bench3`, `profile3`, `mpdrop`, `mpdam`,
`mpnew` (the two two-liquid-only scenarios), `benchoff` (offline grids) and
`benchgrid` (any grid, from `TP_GRID="nx,ny,nz,liquid2,scene,seconds"`).
Options: `--gpu`, `--mic` (the browser version's MIC(0) preconditioner, on the
CPU), `--threads N`.

## 9. Performance

Measured on a Ryzen 5 PRO 3400G (4 cores / 8 threads, AVX2) with a Radeon RX
550X. Times are wall-clock ms per time step; ×RT is simulated time per
wall-clock time.

**2D dam break, one liquid:**

| grid | JS (browser) | C++ CPU, 4 threads | C++ GPU (async) |
|---|---|---|---|
| 96 × 60 | — | 5.4 ms (0.55× RT) | 7.0 ms (0.34× RT) |
| 128 × 80 | ~25 ms | 7.0 ms (0.27× RT) | 6.2 ms (0.30× RT) |
| 192 × 120 | — | 13.2 ms | 12.7 ms |
| 256 × 160 | — | 25.9 ms | 17.4 ms |
| 384 × 240 | — | 61 ms | 36 ms |
| 512 × 320 | — | 129 ms | 63 ms |

**3D and two liquids (GPU):**

| run | speed |
|---|---|
| 3D deep 48 × 30 × 24 | ~0.1–0.2× RT |
| 3D slim 64 × 40 × 16 | ~0.12–0.3× RT |
| 3D slim 96 × 60 × 24 | ~0.05× RT |
| 3D slim 128 × 80 × 32 | ~0.015× RT |
| 2D section, two liquids, 128 × 80 | ~0.3–0.7× RT |
| Offline 3D 112 × 70 × 56 (439 k cells), two liquids | ~0.015–0.02× RT |
| Offline 3D 128 × 80 × 64 (655 k cells), one or two liquids | 0.4–0.9 s per step, ~0.004–0.008× RT |
| Offline 3D 160 × 100 × 80 (1.28 M cells), one or two liquids | 0.7–1.7 s per step, ~0.002–0.005× RT |

**Offline runs.** Grids this fine are computed without interaction for a set
length of simulated time and then played back. Two details make that work:
- **The UI thread never waits on the GPU.** The simulation keeps several seconds of work queued, and any GL call from the UI thread would wait behind it. The UI asks for a preview every 1.5 s; the simulation then stops queueing, lets its queue drain (each queued chunk ends with a fenced snapshot, so no snapshot pending means no work pending), and the UI draws and releases it. Each chunk is flushed when queued, since commands that are never flushed never run.
- **No frame is lost.** A chunk is sized from the last time step; when the flow speeds up and the time step shrinks, a chunk can stop short of its frame time and that frame is not recorded. Steps issued after the GPU reaches the target exit at once, so offline chunks get twice the estimated steps plus 4.

**GPU memory.** The solver needs about 63 floats per cell with one liquid and
87 with two: 160 / 220 MB at 128 × 80 × 64 and 312 / 429 MB at
160 × 100 × 80. The storage is immutable and GPU-only (`glBufferStorage`), but
the driver still has to find room for each allocation as a whole. On this
4 GB card, with 2.8 GB taken by other programs, it put a single 220 MB buffer
(two liquids at 128 × 80 × 64) in shared system memory every time, and a step
took 18 s instead of 0.9 s. Above 192 MB the fields are therefore split over
up to 8 buffers of 64 MB (2²⁴ floats). Every field access in the shaders goes
through `FR(a)` / `FW(a, v)`, which pick the buffer from the top bits of the
flat address (`a >> FSHIFT`) and index it with the rest; below the threshold
these are plain one-buffer accesses. With the split, two liquids at
128 × 80 × 64 (4 buffers) and 160 × 100 × 80 (7 buffers) run in video memory
on the same machine. The buffer choice costs about 20 % per step on grids that
would have fitted anyway (measured at 96 × 60 × 48 and 128 × 80 × 64), hence
the threshold. Results are identical either way: all the 3D and two-liquid
tests in § 8 give the same digits with every grid forced into split buffers
(`TP_FSPLIT_MB=1`). The app still reports a run that makes no progress for
45 s.

- **The GPU pulls ahead from about 256 × 160 in 2D.** Below that, the fixed costs of round trips and dispatches on this entry-level card dominate, and the fine-level smoothing is bandwidth-bound. A stronger GPU would widen the gap.
- **Real time is out of reach at fine grids on any back end.** The time step shrinks with h (CFL, and the capillary limit ∝ h^1.5), so the work per simulated second grows roughly as n^1.5. The app records frames and replays them at true speed.

## 10. Known limits

- **Thin features:** with about 3 cells across a drop, small features lose a little volume, which the per-liquid correction restores.
- **Iteration budget:** the GPU issues a CG iteration budget from recent counts. Rarely, a step during a sudden topology change does not converge; its divergence shows for one frame and the next projection removes it. In the 2D dam-break benchmark this happened in no steps up to 192 × 120 and in 1–8 of 470–940 steps on the larger grids.
- **Open top:** liquid that splashes over the top of the tank leaves the simulation; the volume targets account for it.
- **2D sections** are planar flows: bubbles and drops are cylinders through the depth.
- **Interface damping:** growth rates at liquid–liquid interfaces come out 3–4 % low in the Rayleigh–Taylor test, independent of the grid (§ 8).
- **GPU memory:** the offline grids need 110–430 MB of free video memory, in pieces of up to 192 MB (§ 9). With less, the driver moves part of it to shared system memory and the run slows to a crawl.

## References

1. F. H. Harlow and J. E. Welch, "Numerical calculation of time-dependent viscous incompressible flow of fluid with free surface," *Physics of Fluids* 8(12), 2182–2189, 1965.
2. S. Osher and J. A. Sethian, "Fronts propagating with curvature-dependent speed: algorithms based on Hamilton–Jacobi formulations," *Journal of Computational Physics* 79(1), 12–49, 1988.
3. M. Sussman, P. Smereka and S. Osher, "A level set approach for computing solutions to incompressible two-phase flow," *Journal of Computational Physics* 114(1), 146–159, 1994.
4. A. Selle, R. Fedkiw, B. Kim, Y. Liu and J. Rossignac, "An unconditionally stable MacCormack method," *Journal of Scientific Computing* 35(2–3), 350–371, 2008.
5. A. du Chéné, C. Min and F. Gibou, "Second-order accurate computation of curvatures in a level set framework using novel high-order reinitialization schemes," *Journal of Scientific Computing* 35(2–3), 114–131, 2008.
6. M. Kang, R. P. Fedkiw and X.-D. Liu, "A boundary condition capturing method for multiphase incompressible flow," *Journal of Scientific Computing* 15(3), 323–360, 2000.
7. F. Gibou, L. Chen, D. Nguyen and S. Banerjee, "A level set based sharp interface method for the multiphase incompressible Navier–Stokes equations with phase change," *Journal of Computational Physics* 222(2), 536–555, 2007.
8. J. U. Brackbill, D. B. Kothe and C. Zemach, "A continuum method for modeling surface tension," *Journal of Computational Physics* 100(2), 335–354, 1992.
9. F. Losasso, T. Shinar, A. Selle and R. Fedkiw, "Multiple interacting liquids," *ACM Transactions on Graphics* 25(3), 812–819, 2006 (SIGGRAPH 2006).
10. O. Tatebe, "The multigrid preconditioned conjugate gradient method," *Proceedings of the Sixth Copper Mountain Conference on Multigrid Methods*, NASA Conference Publication 3224, 621–634, 1993.
11. J. C. Martin and W. J. Moyce, "An experimental study of the collapse of liquid columns on a rigid horizontal plane," *Philosophical Transactions of the Royal Society of London A* 244(882), 312–324, 1952.
12. H. Lamb, *Hydrodynamics*, 6th edition, Cambridge University Press, 1932.
13. M. Born and E. Wolf, *Principles of Optics*, 7th edition, Cambridge University Press, 1999.
14. R. M. Pope and E. S. Fry, "Absorption spectrum (380–700 nm) of pure water. II. Integrating cavity measurements," *Applied Optics* 36(33), 8710–8723, 1997.
15. K. Narkowicz, "ACES filmic tone mapping curve," blog post, 2016.
16. Lord Rayleigh, "Investigation of the character of the equilibrium of an incompressible heavy fluid of variable density," *Proceedings of the London Mathematical Society* 14, 170–177, 1883.
17. G. I. Taylor, "The instability of liquid surfaces when accelerated in a direction perpendicular to their planes. I," *Proceedings of the Royal Society of London A* 201(1065), 192–196, 1950.
18. S. Chandrasekhar, *Hydrodynamic and Hydromagnetic Stability*, Clarendon Press, Oxford, 1961.
