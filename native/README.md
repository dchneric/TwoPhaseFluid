# Two-phase flow tank — native C++ / GLSL version

![Corner dam break in a 3D tank](../docs/media/corner3d.webp)

More clips are in the [top-level README](../README.md).

The same solver as the browser version (`../solver.js`), ported to C++. It has two back ends:

| back end | what runs where |
|---|---|
| **CPU** | double precision, OpenMP threads (4 by default) and AVX2/FMA kernels |
| **GPU** | the whole time step as OpenGL 4.3 compute shaders (`shaders/solver.comp`), single precision with double-precision reductions |

Both back ends use a **multigrid-preconditioned CG** pressure solve in place of the browser version's MIC(0) preconditioner. Rendering is the same ray tracer, ported to desktop GLSL (`shaders/*.frag`).

## Build and run

You need Visual Studio 2022 (MSVC); there are no other dependencies.

```
build.bat                 :: builds build\TwoPhaseTank.exe and build\tests.exe
build\TwoPhaseTank.exe
```

The executable loads its shaders from `shaders\` next to it or one folder up, so leave the folder layout as it is.

**Controls**
- Left-drag stirs the liquid. Right-drag or Shift-drag orbits the camera, the wheel zooms and a double-click resets the view.
- Keys: Space pauses, R restarts and 1–4 switch the view.
- **Solver** chooses the back end. *Auto* uses the CPU for grids up to 128 × 80 and the GPU from 192 × 120 up.
- **Replay** plays the recorded frames at true speed.

**Command line:**
- `--scene dam|double|drop|bubbles|slosh|pool|corner`, `--grid 0..11` (the Grid menu's order: 0–5 are 2D, 6–11 are 3D), `--liquid2 0|1|2` (mineral, silicone, fluorinated), `--backend auto|cpu|gpu`, `--view 0..3`, `--tilt deg`, `--yaw rad`, `--pitch rad`.
- `--screenshot out.png --after seconds` saves the window after that many seconds of wall time and exits.
- `--record DIR --until T [--from T0] [--fps 20] [--orbit rad/s] [--rscale 0.5]` runs the simulation to T, then replays [T0, T] at true speed and writes every rendered frame to `DIR\fNNNN.ppm`, turning the camera by `--orbit` per simulated second; then it exits. The clips in the top-level README were made this way and encoded to animated WebP.

## Multigrid preconditioner (`src/multigrid.h`, `K_PRE/K_POST/K_TAIL` in `solver.comp`)

- **Hierarchy:** cell-centred, with coarse dimensions of ⌈n/2⌉ (odd sizes are allowed), down to at most 64 cells.
- **Prolongation:** bilinear (3/4 and 1/4 per axis). Restriction is its exact transpose, Pᵀ.
- **Coarse operators:** re-discretised. Each coarse face coefficient is the mean of the fine ghost-fluid face coefficients on that face. The top Dirichlet terms are handled the same way.
- **Smoother:** damped Jacobi (ω = 0.8), 4 sweeps on the way down and 4 on the way up. The coarsest level gets 24 sweeps. Pre- and post-smoothing are identical, so the cycle is a fixed, symmetric positive-definite operator, which CG needs.

The number of CG iterations no longer grows with the grid:

| grid | MIC(0)-PCG (browser version) | MG-PCG |
|---|---|---|
| 128 × 80 | 49 | 15.6 |
| 192 × 120 | 66 | 16.6 |
| 256 × 160 | 83 | 17.3 |

Jacobi was chosen over red-black Gauss–Seidel because it vectorises (8 floats per AVX2 instruction) and maps to the GPU. A sweep is weaker, but a V-cycle is about 3.5× cheaper.

**GPU-specific structure:**
- Each fine level is smoothed in 16 × 16 tiles with a 4-cell halo in shared memory. All 4 sweeps and the residual run in one dispatch, and the tile interior is bit-for-bit the result of 4 global sweeps.
- Every level with 1024 cells or fewer runs inside a single 1024-thread work group.
- One CG iteration is about 10 dispatches instead of about 36.

## Validation (`build\tests.exe [--gpu] hydro,laplace,wave,dam`)

The tests are the same as `tests.html`.

| test | browser (JS) | C++ CPU | C++ GPU |
|---|---|---|---|
| Hydrostatic, 96 × 60: error of p(bottom) | 0.003 % | 0.003 % | 0.002 % |
| Static drop, Laplace Δp error (96 × 60 / 192 × 120) | −0.06 / +0.28 % | −0.06 / +0.27 % | −0.06 / +0.24 % |
| Standing wave, period error (96 × 60 / 192 × 120) | 0.60 / 0.34 % | 0.60 / 0.34 % | 0.60 / 0.34 % |
| Dam break, front Z at T = 1, 2, 2.5 | 1.53, 2.62, 3.30 | 1.53, 2.62, 3.30 | 1.53, 2.62, 3.30 |
| Dam break, max divergence | 3e-4 1/s | 2.5e-4 1/s | 3.1e-4 1/s |

When the GPU runs asynchronously (the app and the benchmark), it issues 1.5 × the recent maximum CG iteration count plus 8. Iterations past convergence exit at once. In the dam-break benchmark this left no unconverged steps up to 192 × 120, and 1–8 out of 470–940 steps on the larger grids.

## Performance on this machine

The machine is a Ryzen 5 PRO 3400G (4 cores / 8 threads, AVX2) with a Radeon RX 550X. Times are wall-clock ms per step for the dam break; ×RT is the fraction of real time.

| grid | JS (browser) | C++ CPU, 4 threads | C++ GPU (async) |
|---|---|---|---|
| 96 × 60 | — | 5.4 ms (0.55× RT) | 7.0 ms (0.34× RT) |
| 128 × 80 | ~25 ms | 7.0 ms (0.27× RT) | 6.2 ms (0.30× RT) |
| 192 × 120 | — | 13.2 ms | 12.7 ms |
| 256 × 160 | — | 25.9 ms | 17.4 ms |
| 384 × 240 | — | 61 ms | 36 ms |
| 512 × 320 | — | 129 ms | 63 ms |

Observations:

- **The GPU only pulls ahead from about 256 × 160 up.** Two properties of this card and driver (OpenGL on AMD, Windows) set that crossover:
  - **Round trips are slow.** A GPU→CPU round trip (fence or read-back) takes 3–15 ms. The GPU back end therefore never waits on the GPU while stepping:
    - the time step, tank motion and CG convergence are computed on the GPU;
    - CG iterations issued after convergence exit immediately;
    - frames come back through asynchronous snapshot copies whose fences are polled.
  - **Dispatches cost a fixed amount.** Each dispatch costs about 4–7 µs even when it has almost no work, which is why the V-cycle was fused into as few dispatches as possible.
- **Storage buffers must be created as `GL_DYNAMIC_COPY`.** With `GL_DYNAMIC_DRAW` the driver placed them in system memory and every kernel was 10–75× slower.
- **The fine-level smoothing is bandwidth-bound** on this entry-level card. A stronger GPU would widen the gap.
- **Real time is out of reach on any back end.** At fine grids the time step shrinks with h (CFL, and the capillary limit ∝ h^1.5), so the work per simulated second grows roughly with n^1.5. Use Replay to watch the result at true speed.

## 3D tank and three phases (`shaders/solver3d.comp`, `src/gpu_solver3d.*`)

### 3D solver

**Grid and walls:**
- The solver uses a 3D MAC grid for a tank 0.6 m wide and 0.15 m deep.
- The walls at x, z and the bottom are no-slip; the top is open (p = 0).

**Method:** the same as 2D, extended to three dimensions:
- trilinear RK2 MacCormack advection;
- 3D ENO2 re-initialisation with the sub-cell fix;
- the full 3D viscous stress tensor on cell edges;
- mean curvature (κ₁ + κ₂), shifted to the interface so it is exact for spheres;
- a ghost-fluid pressure jump;
- 7-point multigrid-preconditioned CG.

**Multigrid coarse levels:** each coarse face coefficient is the mean of the fine faces it covers, multiplied by (area / distance) of the coarse cell. That factor is 2 in 3D and 1 in 2D, and it is what keeps the restriction Pᵀ consistent.

**Running it:** 3D runs on the GPU only. The app starts in 3D, on the Corner dam break. The Grid menu has two families of 3D tanks:
- **Deep (0.3 m):** 48 × 30 × 24 (interactive, ~0.1–0.2× real time), 64 × 40 × 32 and 96 × 60 × 48 (replay). Flow across the depth is plainly visible.
- **Slim (0.15 m):** 64 × 40 × 16, 96 × 60 × 24 and 128 × 80 × 32.

Choosing a 3D grid moves the camera higher and further round so the depth shows; choosing **Corner dam break (3D)** on a 2D grid switches to the deep interactive tank.

### Three phases

Pick a **2nd liquid** to put water, a second immiscible liquid and air in the tank:

| second liquid | ρ (kg/m³) | μ (Pa·s) | σ against air | σ against water | behaviour |
|---|---|---|---|---|---|
| light mineral oil | 850 | 0.03 | 0.030 N/m | 0.050 N/m | floats, forms lenses |
| silicone oil 100 cSt | 965 | 0.0965 | 0.0209 N/m | 0.040 N/m | floats, spreads into a film |
| fluorinated oil | 1917 | 0.0051 | 0.0177 N/m | 0.055 N/m | sinks |

**Method** (Losasso et al. 2006):
- **Level sets:** one per phase (water, liquid 2, air), advected with the same characteristic trace and re-initialised separately.
- **Overlap fix:** a projection subtracts the mean of the two smallest values at each point, which removes overlaps and gaps.
- **Interface jumps:** the ghost-fluid jump uses that pair's surface tension. The curvature comes from (φ_a − φ_b)/2, and the density across each pair of phases is sharp.
- **Viscosity:** a smoothed mixture of the three phases.
- **Volume:**
  - Each liquid keeps its own volume target, which also accounts for outflow through the open top.
  - A correction moves the boundary of that liquid and, by the same amount the other way, the competing phase. The projection then keeps the full correction.
- **2D:** on the 2D grids, two-liquid runs use the same GPU solver with one depth cell, without front or back walls.

**Rendering:** the ray tracer reads the three level sets from an RGB volume texture. It tracks which of the three media a ray is in and handles refraction and reflection at every interface type, each liquid with its own absorption.

### Validation (`tests.exe --gpu hydro3,laplace3,wave3,dam3,mp,mpbench`)

| test | result |
|---|---|
| 3D hydrostatic, 64 × 40 × 16 | p error 0.004 %, max \|u\| 3e-6 m/s |
| 3D static drop vs Δp = 2σ/R (64 × 40 × 16 / 96 × 60 × 24) | +0.34 % / +0.57 %, spurious currents 2.5 / 1.2 mm/s |
| 3D standing wave, 64 × 40 × 16 (with front and back walls) | period 0.66 % above inviscid theory |
| 3D dam break, full-depth column, 96 × 60 × 24 | Z = 1.52, 2.58, 3.25 at T = 1, 2, 2.5 (2D: 1.53, 2.62, 3.30; the walls add drag), div 5e-4 1/s |
| Three-phase layered hydrostatics (oil floats, oil sinks, 2D section) | p error 0.004 / 0.003 / 0.002 %, max \|u\| ≤ 4e-6 m/s |
| Oil drop in water, g = 0, vs 2σ_wo/R (3D) and σ_wo/R (2D section) | +0.76 % / +0.52 % |
| Volume over 1–2 s of dam, slosh and drop runs | water within 0.07 %; liquid 2 within 0.03 % (layers, droplets) and −0.4 % (a 3-cell-radius sinking drop) |

### Speed on this machine

| run | speed |
|---|---|
| 3D 64 × 40 × 16 | ~0.12–0.3× real time |
| 3D 96 × 60 × 24 | ~0.05× real time |
| 3D 128 × 80 × 32 | ~0.015× real time |
| 2D section, two liquids, 128 × 80 | ~0.3–0.7× real time |

### Known limits

- **Thin features:** with about 3 cells across a drop, small features lose a little volume, and the per-liquid correction puts it back.
- **Iteration budget:** CG gets an issued iteration budget. Rarely, a step during a sudden topology change does not converge. Its divergence then shows up for one frame and is removed by the next projection.
- **Air cap:** the air-speed cap acts on air-only faces, so the stats report divergence over liquid cells only.

## Files

| file | contents |
|---|---|
| `src/common.h` | constants, scenes, threading helpers |
| `src/solver.h` | back-end interface |
| `src/cpu_solver.*` | CPU back end |
| `src/multigrid.h` | CPU multigrid |
| `src/simd.h` | AVX2 CG kernels |
| `src/gpu_solver.*` | GPU back end (host side) |
| `shaders/solver.comp` | all compute kernels |
| `src/gl_context.*` | GL 4.3 loader and context |
| `src/runner.h` | time-stepping driver and frames |
| `src/app.cpp` | Win32 UI, renderer, simulation thread |
| `src/tests.cpp` | validation and benchmarks |
| `shaders/*.vert, *.frag` | ray tracer, upsampling, science views |
