# Two-Phase Flow Tank (C++ / OpenGL)

An interactive Windows app that simulates liquid and air in a glass tank. It
solves the incompressible Navier–Stokes equations with sharp interfaces and
surface tension, in a 2D vertical section or a full 3D tank, with one liquid or
two immiscible liquids plus air. A physically based ray tracer draws the tank.

The solver runs on the CPU (OpenMP + AVX2) or entirely on the GPU (OpenGL 4.3
compute shaders), with a multigrid-preconditioned pressure solve. It has no
third-party dependencies: plain Win32 for the window and controls, and OpenGL
with a built-in function loader. The shaders are compiled into the executable.

## Gallery

Every clip plays at true speed. The app records a frame every 1/30 s of
simulated time as it runs, then replays the frames.

| | |
|---|---|
| ![Corner dam break in a 3D tank](docs/gallery/corner3d.webp)<br>**Corner dam break** · 3D · a water column collapses diagonally and climbs the far corner | ![Drop impact in a 3D tank](docs/gallery/drop3d.webp)<br>**Drop impact** · 3D · a 64 mm drop sends a ring wave across the tank |
| ![Water, mineral oil and air dam break](docs/gallery/oil_dam3d.webp)<br>**Water + mineral oil + air** · 3D · each pair of phases with its own surface tension | ![Fluorinated oil drop sinking through water](docs/gallery/fluoro_drop3d.webp)<br>**Fluorinated oil drop** · 3D · heavy oil falls into water, rolls up into a vortex ring and sinks |
| ![Rising air bubbles](docs/gallery/bubbles3d.webp)<br>**Rising air bubbles** · 3D | ![Oil layer sloshing on water, 2D section](docs/gallery/oil_slosh2d.webp)<br>**Resonant sloshing, water + oil** · 2D section · shaken at the first sloshing frequency |
| ![Dam break, 2D section](docs/gallery/dam2d.webp)<br>**Dam break** · 2D section, 192 × 120 · drawn as a tank of fixed depth | ![Dam break vorticity](docs/gallery/vort2d.webp)<br>**The same run, vorticity view** · raw solver field with the interface on top |

### Two liquids + air in 3D

| | |
|---|---|
| ![Rayleigh-Taylor fingers in a 3D tank](docs/gallery/fingers3d.webp)<br>**Heavy layer on top (Rayleigh–Taylor)** · 3D, 48 × 30 × 24 · fluorinated oil on water breaks up into sinking fingers | ![Rising oil blob in a 3D tank](docs/gallery/plume3d.webp)<br>**Rising oil blob** · 3D, 48 × 30 × 24 · mineral oil rises through water and spreads under the surface |

### Offline high resolution

Computed without interaction, then played back (see [Offline runs](#controls)).

| | |
|---|---|
| ![Rayleigh-Taylor fingers at 112 x 70 x 56](docs/gallery/fingers_hd.webp)<br>**Rayleigh–Taylor fingers** · 3D, 112 × 70 × 56 (439 k cells), fluorinated oil on water · offline | ![Corner dam break at 128 x 80 x 64](docs/gallery/corner_hd.webp)<br>**Corner dam break** · 3D, 128 × 80 × 64 (655 k cells) · offline |
| ![Rayleigh-Taylor fingers at 160 x 100 x 80](docs/gallery/fingers_xl.webp)<br>**Rayleigh–Taylor fingers, finest grid** · 3D, 160 × 100 × 80 (1.28 M cells), fluorinated oil on water · offline, 14 min for 2 s | |

## Features

- **Physics:** incompressible Navier–Stokes on a staggered grid; level-set interfaces with MacCormack advection and second-order re-initialisation; ghost-fluid pressure jumps for surface tension; variable viscosity; volume correction. Real fluid properties at 20 °C.
- **2D and 3D:** 2D sections from 96 × 60 to 512 × 320 cells, and 3D tanks up to 128 × 80 × 32 (0.15 m or 0.3 m deep).
- **Two liquids + air, in 2D or 3D:** water plus light mineral oil, silicone oil or fluorinated oil, plus air. Every scenario has a two-liquid version, and two scenarios exist only with two liquids: a heavy layer on top of a light one that breaks up into Rayleigh–Taylor fingers, and a large oil blob rising through water and spreading at the surface.
- **Scenarios:** dam break, double dam break, drop impact, rising air bubbles, resonant sloshing, a still pool to stir, a corner dam break in 3D, Rayleigh–Taylor fingers and a rising oil blob. Tilt and shake the tank, or stir it with the mouse.
- **Offline high-resolution runs:** grids too fine to watch live (2D 768 × 480, 3D 112 × 70 × 56 up to 160 × 100 × 80) are computed without interaction for a chosen length of simulated time, with a progress bar and an estimate of the time left, and then play back at true speed.
- **Two back ends:** CPU (OpenMP threads, AVX2 kernels) and GPU (the whole time step in compute shaders, driven asynchronously). Both use a multigrid-preconditioned conjugate gradient whose iteration count does not grow with the grid.
- **Rendering:** ray-traced glass and liquids with Fresnel reflection, refraction and total internal reflection, Beer–Lambert absorption, and soft shadows tinted by the liquid. Science views show vorticity, speed and pressure.
- **Replay and recording:** the run is recorded as it computes and replays at true speed. From the command line the app can save screenshots or write every frame of a replay to disk.
- **Validated:** hydrostatics, the Laplace pressure jump, standing-wave periods and the dam-break front, in 2D and 3D; see [docs/ALGORITHMS.md § 8](docs/ALGORITHMS.md#8-validation).

## Requirements

- Windows 10 or 11 (x64), and a CPU with AVX2.
- A GPU with OpenGL 4.3 for the GPU back end. 3D and two-liquid runs need it; 2D single-liquid runs can also use the CPU.
- For the offline 3D grids, free GPU memory: about 110 / 150 MB at 112 × 70 × 56, 160 / 220 MB at 128 × 80 × 64 and 310 / 430 MB at 160 × 100 × 80 (one / two liquids). Above 192 MB the solver splits it into 64 MB buffers, which the driver can place in video memory more easily than one large block. If other programs still leave too little, part of it goes to shared system memory and the run slows to a crawl; the app says so after 45 s without progress. On the development machine (4 GB card, 2.8 GB used by other programs) every offline grid runs with one or two liquids.

## Build

```
build.cmd           # the app and the test driver
build.cmd app       # the app only
build.cmd tests     # the test driver only
```

Outputs `bin\Release\TwoPhaseTank.exe` and `bin\Release\tests.exe`. Needs
Visual Studio 2022 (or Build Tools) with the C++ desktop workload.

A prebuilt `TwoPhaseTank.exe` is on the
[Releases page](https://github.com/dchneric/TwoPhaseFluid/releases).

## Controls

**Panel:**

| Control | Action |
|---|---|
| Scenario | Dam break, Double dam break, Drop impact, Rising air bubbles, Resonant sloshing, Still pool (stir it), Corner dam break (3D), Heavy layer on top (Rayleigh–Taylor), Rising oil blob. The last two need a second liquid and pick one if none is set (fluorinated oil and mineral oil) |
| Liquid | Water, light oil or glycerol, against air |
| 2nd liquid | None, light mineral oil, silicone oil or fluorinated oil (the first liquid is then water) |
| Grid | 2D sections, 96 × 60 to 512 × 320; 3D "deep" tanks (0.3 m: 48 × 30 × 24, 64 × 40 × 32, 96 × 60 × 48) and "slim" tanks (0.15 m: 64 × 40 × 16, 96 × 60 × 24, 128 × 80 × 32); offline grids (2D 768 × 480, 3D deep 112 × 70 × 56, 128 × 80 × 64 and 160 × 100 × 80) |
| Solver | *Auto* (CPU for 2D grids up to 128 × 80, GPU above), *CPU* or *GPU*. 3D and two-liquid runs always use the GPU |
| Length | Simulated time an offline run computes: 1, 2, 3, 5 or 8 s |
| Tilt, Shake | Rotate gravity in the tank frame; shake the tank sideways, at a frequency relative to its first sloshing mode f₁ |
| View | Realistic (ray traced), Vorticity, Speed or Pressure (in 3D: the mid-depth slice) |
| Dye, Render scale | Blue dye in the water; ray-tracer resolution relative to the window |
| Live / Replay | Replay plays the recorded frames at 0.25×, 0.5× or 1× true speed; the slider scrubs |

**Offline runs.** On an offline grid the run computes without interaction:
stirring is off (left-drag orbits instead), the tilt and shake sliders are
locked, and a progress bar in place of the timeline shows how much of the
chosen length is done and about how long is left. The view shows a preview
every 1.5 s, so the GPU spends its time on the simulation. When the run is
complete it plays back at true speed; replay, scrub, change the view and orbit
the camera as with any recorded run. Space pauses the computation.

Changing the scenario, liquids, grid, solver or length restarts the run. The stats
panel shows the back end, speed relative to real time, time step, CG
iterations, peak speed, divergence, volume correction and kinetic energy.

**Mouse and keys:**

| Input | Action |
|---|---|
| Left-drag in the tank | Stir with a paddle (in 3D, a vertical cylinder through the full depth) |
| Right-drag or Shift-drag, wheel | Orbit, zoom |
| Double-click | Reset the view |
| Space / R | Pause / restart |
| 1 / 2 / 3 / 4 | Realistic / vorticity / speed / pressure view |

**Command line:**

| Option | Effect |
|---|---|
| `--scene dam\|double\|drop\|bubbles\|slosh\|pool\|corner\|fingers\|plume` | Start scenario (default `corner`) |
| `--grid 0..15` | Grid, in the menu's order: 0–5 are 2D, 6–11 are 3D, 12–15 are offline (default 6) |
| `--length s` | Length of an offline run (1, 2, 3, 5 or 8 s; default 3) |
| `--liquid2 0\|1\|2` | Second liquid: mineral, silicone, fluorinated |
| `--backend auto\|cpu\|gpu`, `--view 0..3` | Solver and view |
| `--tilt deg`, `--yaw rad`, `--pitch rad` | Tank tilt and camera angles |
| `--screenshot out.png --after s` | Save the window after s seconds and exit |
| `--record DIR --until T [--from T0] [--fps 20] [--orbit rad/s] [--rscale 0.5]` | Run to T, replay [T0, T] at true speed, write each frame to `DIR\fNNNN.ppm` while turning the camera, and exit. The gallery clips were made this way |

## How it works

The full description, with validation tables, performance measurements and
references, is in [docs/ALGORITHMS.md](docs/ALGORITHMS.md). In short:

- **Flow:** a staggered MAC grid; level-set interfaces advected by a limited MacCormack scheme and re-initialised with ENO2 and a sub-cell fix; a ghost-fluid Poisson equation that keeps density sharp and applies the surface-tension jump σκ; explicit variable viscosity; an adaptive time step limited by CFL, capillary, viscous and gravity conditions.
- **Pressure:** conjugate gradient preconditioned by a multigrid V-cycle (cell-centred, re-discretised coarse operators scaled to match the restriction, damped Jacobi smoothing). It takes about 16–17 iterations per step whatever the 2D grid size, against 49–83 for the MIC(0) preconditioner it replaced.
- **CPU:** OpenMP threads with AVX2 kernels for the vector operations and the smoother.
- **GPU:** every stage of the time step is a compute kernel. The GPU computes its own time step and checks its own convergence, and frames come back through fenced asynchronous copies, so the CPU never waits on a round trip. The V-cycle is fused into about 10 dispatches per iteration.
- **3D:** the same method on a 3D grid, with mean curvature and a 7-point operator.
- **Three phases:** one level set per phase with the projection of Losasso et al., pair-wise surface tensions, and a per-liquid volume correction.
- **Rendering:** a fragment-shader ray tracer that sphere-traces the level sets (upsampled in 2D, a volume texture in 3D), with Fresnel optics, refraction between any pair of media, Beer–Lambert absorption and ACES tone mapping.

**Accuracy at a glance** (from [§ 8](docs/ALGORITHMS.md#8-validation)):

| Test | 2D | 3D |
|---|---|---|
| Hydrostatic pressure at the bottom | 0.002 % | 0.004 % |
| Laplace pressure jump of a static drop | −0.06 % … +0.27 % | +0.34 % … +0.57 % |
| Standing-wave period vs linear theory | 0.34–0.60 % | 0.66 % |
| Dam-break front, T = 1, 2, 2.5 | Z = 1.53, 2.62, 3.30 | Z = 1.52, 2.58, 3.25 |
| Rayleigh–Taylor growth rate (fluorinated oil on water) vs linear theory | −3.3 % (64 cells per wavelength) | — |

**Speed** on a Ryzen 5 3400G with a Radeon RX 550X: 2D 128 × 80 at about 0.3×
real time, the 3D deep tank at 0.1–0.2×, fine grids much slower; Replay shows
every run at true speed. Offline, 2 s of simulated time took 2 minutes at
112 × 70 × 56 (Rayleigh–Taylor, two liquids) and 9 minutes at 128 × 80 × 64
(corner dam break); with two liquids, 128 × 80 × 64 and 160 × 100 × 80 take
about 4 and 13 minutes. See
[§ 9](docs/ALGORITHMS.md#9-performance).

## Credits

The numerical methods come from the published work listed in
[docs/ALGORITHMS.md § References](docs/ALGORITHMS.md#references):

| Topic | References |
|---|---|
| Staggered grid | Harlow & Welch |
| Level sets and re-initialisation | Osher & Sethian; Sussman, Smereka & Osher; du Chéné, Min & Gibou |
| Advection | Selle, Fedkiw, Kim, Liu & Rossignac |
| Sharp-interface pressure jump | Kang, Fedkiw & Liu; Gibou, Chen, Nguyen & Banerjee |
| Surface tension time step | Brackbill, Kothe & Zemach |
| Multiple liquids | Losasso, Shinar, Selle & Fedkiw |
| Rayleigh–Taylor instability | Rayleigh; Taylor; Chandrasekhar |
| Multigrid-preconditioned CG | Tatebe |
| Validation | Martin & Moyce (dam break); Lamb (water waves) |
| Optics and rendering | Born & Wolf; Pope & Fry (water absorption); Narkowicz's ACES fit |

This project shares no code with those works.

## Source layout

| Folder or file | Contents |
|---|---|
| `src/app.cpp` | Win32 window and controls, simulation thread, renderer host, replay, screenshots and recording |
| `src/common.h` | Fluid properties, scenarios, OpenMP helpers, diagnostics |
| `src/solver.h`, `src/runner.h` | 2D back-end interface; time-stepping driver and recorded frames |
| `src/cpu_solver.*`, `src/multigrid.h`, `src/simd.h` | CPU back end, CPU multigrid, AVX2 kernels |
| `src/gpu_solver.*` | GPU 2D back end (host side) |
| `src/gpu_solver3d.*` | GPU 3D and three-phase back end, 3D scenarios |
| `src/gl_context.*` | OpenGL 4.3 loader, contexts, embedded shader loading |
| `src/tests.cpp`, `src/tests3d.inc` | Validation tests and benchmarks (`tests.exe`) |
| `src/app.rc`, `src/shaders.rc`, `src/app.manifest` | Resources: manifest and embedded shaders |
| `shaders/solver.comp`, `shaders/solver3d.comp` | Compute kernels of the 2D and 3D solvers |
| `shaders/raytrace.frag`, `upsample.frag`, `science.frag`, `quad.vert` | Ray tracer, level-set upsampling, science views |
| `docs/` | [ALGORITHMS.md](docs/ALGORITHMS.md) and the gallery clips |
| `web/` | Browser version (below) |

## Browser version

`web/` holds the first version of the project: the 2D single-liquid solver in
plain JavaScript (`solver.js`, run in a Web Worker) with a WebGL2 ray tracer
(`index.html`). It uses the same physics as the 2D C++ solver with a MIC(0)
preconditioner, so it is about 4× slower at 128 × 80, and it has no 3D tank or
second liquid. To run it, serve the folder and open it in a desktop browser
with WebGL2:

```
python -m http.server 8791 --directory web
```

Then open <http://localhost:8791/>. Its validation suite is at
<http://localhost:8791/tests.html>.
