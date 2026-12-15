# Two-phase flow tank

Liquid and air sloshing in a glass tank, simulated from the incompressible
Navier–Stokes equations with sharp interfaces and surface tension, and drawn
with a physically based ray tracer. Every clip below plays at true speed: the
solver records frames as it runs, and the clips replay them.

| | |
|---|---|
| ![Corner dam break in a 3D tank](docs/media/corner3d.webp) | ![Drop impact in a 3D tank](docs/media/drop3d.webp) |
| **Corner dam break (3D).** A water column in one corner collapses, runs diagonally across the floor and climbs the far corner. | **Drop impact (3D).** A 64 mm drop hits the pool and sends a circular ring wave across the tank. |
| ![Water, mineral oil and air dam break](docs/media/oil_dam3d.webp) | ![Fluorinated oil drop sinking through water](docs/media/fluoro_drop3d.webp) |
| **Water + mineral oil + air (3D).** Two immiscible liquids and air, each pair with its own surface tension. | **Fluorinated oil drop (3D).** A drop of heavy oil (ρ = 1917 kg/m³) falls into water and sinks to the bottom. |
| ![Rising air bubbles](docs/media/bubbles3d.webp) | ![Oil layer sloshing on water, 2D section](docs/media/oil_slosh2d.webp) |
| **Rising air bubbles (3D).** | **Resonant sloshing, water + oil (2D section).** The tank is shaken at its first sloshing frequency. |
| ![Dam break, 2D section](docs/media/dam2d.webp) | ![Dam break vorticity](docs/media/vort2d.webp) |
| **Dam break (2D section, 192 × 120),** rendered as a tank of fixed depth. | **The same run, vorticity view:** the raw solver field with the interface drawn on top. |

There are two versions:

* **Browser version** (this folder: `index.html`, `solver.js`): a 2D vertical
  section of the tank, rendered in 3D as that section extruded through a
  fixed depth of 12 cm. Nothing to install.
* **Native version** ([`native/`](native/README.md)): C++ with OpenMP + AVX2,
  and OpenGL 4.3 compute shaders on the GPU, with a multigrid pressure solver.
  It adds a full 3D tank and a second liquid (water + oil + air). All the clips
  above come from it.

The rest of this file documents the browser version.

## Run it

The app is plain HTML and JavaScript with no build step. Serve the folder and
open `index.html` in a desktop browser with WebGL2 (Chrome, Edge or Firefox):

```powershell
python -m http.server 8791
```

Then open <http://localhost:8791/>. Validation tests are at
<http://localhost:8791/tests.html>.

* **Scenario, liquid, grid**: changing any of these restarts the run. 128 × 80
  is interactive. 192 × 120 and 256 × 160 are more accurate but run well below
  real time.
* **Live / Replay**: the solver runs in a Web Worker, usually slower than real
  time, and records a frame every 1/30 s of simulated time. **Replay** plays
  those frames back at true speed, interpolating between frames. The slider
  scrubs through them.
* **Interaction**: left-drag inside the tank stirs the liquid with a paddle.
  Right-drag (or Shift-drag) orbits the camera, the wheel zooms, and a
  double-click resets the camera.
* **Tank motion**: *Tilt* rotates gravity in the tank frame. *Shake* moves the
  tank sideways as X(t) = A sin(ωt) and adds the fictitious force −Ẍ. The
  frequency is set relative to the first sloshing mode f₁ from linear theory.
* **Views**: *Realistic* is the ray-traced tank. *Vorticity*, *Speed* and
  *Pressure* show the raw solver fields with the interface drawn on top.

## Physics and numerics (`solver.js`)

| Part | Method |
|---|---|
| Equations | ρ(φ)(∂u/∂t + u·∇u) = −∇p + ∇·[μ(φ)(∇u+∇uᵀ)] + ρg, ∇·u = 0, with the jump condition [p] = σκ at the interface |
| Grid | Staggered MAC grid. Velocities live on cell faces; pressure and the level set φ live at cell centres |
| Interface | Level set φ (φ < 0 is liquid), advected by MacCormack with the Selle et al. limiter |
| Re-initialisation | Solves φ_τ + sgn(φ₀)(\|∇φ\| − 1) = 0 with ENO2 differences. A second-order sub-cell fix (du Chéné, Min & Gibou 2008) pins the zero level set to its quadratically interpolated position |
| Mass | A global volume correction compensates the small level-set drift, about 10⁻³ % per step. Liquid that leaves through the open top is accounted for |
| Pressure | Variable-coefficient Poisson equation with the ghost-fluid method (Kang, Fedkiw & Liu 2000). Density is sharp at the interface (no smearing), and the surface-tension jump σκ enters the right-hand side |
| Linear solver | Conjugate gradient with a MIC(0) preconditioner and warm start. It converges until each cell's residual net outflow is below 1 µm/s |
| Curvature | κ = ∇·(∇φ/\|∇φ\|) from central differences, shifted from the cell centre to the interface |
| Viscosity | Full stress tensor with variable μ, explicit. No-slip walls and a stress-free open top |
| Momentum transport | The liquid velocity is extrapolated 4 cells into the air (Gibou et al. 2007). The interface moves with it and its momentum is what gets advected. Near the interface, velocity uses first-order semi-Lagrangian advection |
| Time step | Adaptive. Limited by advective CFL 0.8 on liquid velocities, the Brackbill capillary limit, explicit viscosity, gravity, and a hard limit of 3 cells per step for any velocity |
| Boundaries | Closed glass walls and bottom. The top is open to the atmosphere (p = 0) |

Fluid properties are SI values for 20 °C: water ρ = 998.2 kg/m³,
μ = 1.002 mPa·s, σ = 72.8 mN/m; air ρ = 1.204 kg/m³, μ = 18.1 µPa·s.

### Stabilisation you should know about

* Faces with air on both sides have their speed capped at 4 × the peak liquid
  speed. This only acts on one-cell-thin air jets that the grid cannot resolve,
  such as air squeezed out under an impacting front. It has no effect in the
  validation cases.
* The liquid velocity extrapolation slightly changes the inertia of the air
  next to the interface. This is the usual trade-off of sharp-interface
  solvers, and the air carries about 1/800 of the liquid's momentum.

## Validation (`tests.html`)

These results were measured in this build. The tank is 0.6 m wide; h is the
cell size.

| Test | Result |
|---|---|
| Hydrostatic pool, 1 s at rest (96×60) | p at the bottom is within 0.003 % of ρgh. Spurious velocity ≤ 8 × 10⁻⁷ m/s |
| Static drop R = 5 cm, g = 0 (Laplace law Δp = σ/R) | Δp error −0.06 % (96×60) and +0.28 % (192×120). Spurious currents ≈ 6–8 × 10⁻⁴ m/s |
| Standing wave, depth 15 cm, amplitude 4 mm, vs linear theory ω² = (gk + σk³/ρ) tanh kd | Period error 0.60 % at h = 6.25 mm and 0.34 % at h = 3.1 mm. No amplitude growth over 3.3 periods |
| Dam break, a × 2a water column (a = 15 cm), 192×120 | Front positions Z = x/a: 1.53, 2.62 and 3.30 at T = t√(2g/a) = 1, 2 and 2.5. Stable through the wall impact; peak liquid speed ≈ 5 m/s |
| Every scenario, 2.5 s at 128×80 | Stable. Liquid volume conserved to round-off, except water that genuinely spills over the top |

The dam break is the classic Martin & Moyce (1952) set-up, so you can compare
the front positions with their published table.

## Rendering (`index.html`)

The renderer is a WebGL2 fragment-shader ray tracer. Each frame, the level set
is upsampled 4× with Catmull–Rom interpolation (and blended in time during
replay). Rays then sphere-trace the extruded surface. Optics follow physics:

* Fresnel reflection, using exact dielectric equations, at the glass and at the
  liquid surface
* Snell refraction (n = 1.333 for water), including total internal reflection,
  which gives the silvery look of the surface seen from below
* Beer–Lambert absorption from pure-water coefficients, plus an optional blue
  dye (the *Dye* slider), and a little single scattering
* Soft shadows from the key light through the tank, tinted by the water, on a
  tiled backdrop and bench, plus ACES tone mapping

Because the flow is 2D, a bubble renders as a cylindrical air pocket that spans
the tank depth, like a Hele-Shaw cell. This is the honest 3D reading of a 2D
section.

## Files

* `solver.js`: the solver, scenes and a runner that sets the time step and
  records frames. It is plain JavaScript and runs in a Worker or on the main
  thread.
* `index.html`: the UI, worker host, recorder and WebGL2 renderer.
* `tests.html`: the validation suite, run in a Worker. Use `?t=` to pick tests:
  `hydro`, `laplace`, `wave`, `dam`, `scenes` or `profile`.
